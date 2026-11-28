import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import torch, { nn, optim, Tensor } from '../src/index.js';
import { DataLoader, TensorDataset, randomSplit } from '../src/utils/data/index.js';

const BOS = 10;
const SEP = 11;
const EOS = 12;
const VOCAB_SIZE = 13;
const PROMPT_LEN = 4;
const BLOCK_SIZE = 10; // input length: [<BOS>, d0, d1, d2, d3, <SEP>, d3, d2, d1, d0]
const IGNORE_INDEX = -100;

function formatToken(id: number): string {
  if (id === BOS) return '<BOS>';
  if (id === SEP) return '<SEP>';
  if (id === EOS) return '<EOS>';
  return String(id);
}

class CausalTransformerLM extends nn.Module {
  tokEmb: nn.Embedding;
  posEmb: nn.Embedding;
  drop: nn.Dropout;
  encoder: nn.TransformerEncoder;
  normF: nn.RMSNorm;
  lmHead: nn.Linear;

  constructor(
    vocabSize: number,
    blockSize: number,
    dModel = 64,
    nHead = 4,
    nLayers = 2,
    dFF = 128,
    dropout = 0.05
  ) {
    super();
    this.tokEmb = new nn.Embedding(vocabSize, dModel);
    this.posEmb = new nn.Embedding(blockSize, dModel);
    this.drop = new nn.Dropout(dropout);
    this.encoder = new nn.TransformerEncoder(
      () =>
        new nn.TransformerEncoderLayer(dModel, nHead, {
          dimFeedforward: dFF,
          dropout,
          activation: 'gelu',
          batchFirst: true,
          normFirst: true,
        }),
      nLayers
    );
    this.normF = new nn.RMSNorm(dModel);
    this.lmHead = new nn.Linear(dModel, vocabSize, false);
  }

  forward(idx: Tensor): Tensor {
    const [, seqLen] = idx.shape;
    const pos = torch.arange(0, seqLen, 1, { dtype: torch.int64, device: idx.device });
    const h = this.drop(this.tokEmb(idx).add(this.posEmb(pos)));
    const encoded = this.encoder(h, { isCausal: true });
    return this.lmHead(this.normF(encoded));
  }
}

function buildReversalDataset(numSamples: number): TensorDataset {
  const xs: number[][] = [];
  const ys: number[][] = [];

  for (let i = 0; i < numSamples; i++) {
    const digits = Array.from({ length: PROMPT_LEN }, () => Math.floor(Math.random() * 10));
    const reversed = [...digits].reverse();
    const fullSeq = [BOS, ...digits, SEP, ...reversed, EOS]; // length 11

    const xRow = fullSeq.slice(0, BLOCK_SIZE);
    const yRow = fullSeq.slice(1).map((tok, pos) => (pos < PROMPT_LEN + 1 ? IGNORE_INDEX : tok));
    xs.push(xRow);
    ys.push(yRow);
  }

  return new TensorDataset(
    torch.tensor(xs, { dtype: torch.int64 }),
    torch.tensor(ys, { dtype: torch.int64 })
  );
}

function evaluate(
  model: CausalTransformerLM,
  loader: DataLoader<Tensor[]>,
  criterion: nn.CrossEntropyLoss
): { loss: number; ppl: number; tokenAcc: number } {
  model.eval();
  let lossSum = 0;
  let batches = 0;
  let correct = 0;
  let totalTokens = 0;

  torch.noGrad(() => {
    for (const [bx, by] of loader) {
      torch.tidy(() => {
        const logits = model(bx!);
        const loss = criterion(logits.reshape(-1, VOCAB_SIZE), by!.reshape(-1));
        lossSum += Number(loss.item());
        batches += 1;

        const preds = logits.argmax(-1);
        const mask = by!.ne(IGNORE_INDEX);
        const matches = preds.eq(by!).logicalAnd(mask);
        correct += Number(matches.sum().item());
        totalTokens += Number(mask.sum().item());
      });
    }
  });

  const meanLoss = lossSum / Math.max(1, batches);
  return {
    loss: meanLoss,
    ppl: Math.exp(meanLoss),
    tokenAcc: totalTokens > 0 ? (correct / totalTokens) * 100 : 0,
  };
}

function generate(
  model: CausalTransformerLM,
  promptTokens: number[],
  maxNewTokens: number,
  confidenceScript?: ReturnType<typeof torch.jit.script>
): { tokens: number[]; lastConfidence: number } {
  model.eval();
  let seq = torch.tensor([promptTokens], { dtype: torch.int64 });
  let lastConfidence = 0;

  torch.noGrad(() => {
    for (let step = 0; step < maxNewTokens; step++) {
      const logits = model(seq);
      const lastLogits = logits.index(0, -1);
      if (confidenceScript) {
        const probs = confidenceScript(lastLogits.unsqueeze(0)) as Tensor;
        lastConfidence = Number(probs.topk(1).values.item());
      }
      const nextId = Number(lastLogits.argmax().item());
      const nextTok = torch.tensor([[nextId]], { dtype: torch.int64 });
      seq = torch.cat([seq, nextTok], 1);
      if (nextId === EOS) break;
    }
  });

  return {
    tokens: (seq.toArray() as number[][])[0]!,
    lastConfidence,
  };
}

function main() {
  torch.manualSeed(2026);

  const dataset = buildReversalDataset(512);
  const [trainDs, valDs] = randomSplit(dataset, [448, 64]);
  const batchSize = 32;
  const epochs = 40;

  const trainLoader = new DataLoader(trainDs!, { batchSize, shuffle: true });
  const valLoader = new DataLoader(valDs!, { batchSize, shuffle: false });

  const model = new CausalTransformerLM(VOCAB_SIZE, BLOCK_SIZE, 64, 4, 2, 128, 0.05);
  const paramCount = model.parameters().reduce((acc, p) => acc + p.numel, 0);
  const criterion = new nn.CrossEntropyLoss({ ignoreIndex: IGNORE_INDEX });
  const optimizer = new optim.AdamW(model.parameters(), { lr: 1e-3, weightDecay: 1e-2 });
  const totalSteps = epochs * trainLoader.length;
  const scheduler = new optim.lr_scheduler.OneCycleLR(optimizer, 5e-3, totalSteps);

  console.log(`CausalTransformerLM parameters: ${paramCount.toLocaleString()}`);
  console.log(`Training on 448 reversal sequences (${epochs} epochs, ${totalSteps} steps)...`);

  for (let epoch = 1; epoch <= epochs; epoch++) {
    model.train();
    let trainLossSum = 0;
    let gradNormSum = 0;

    for (const [bx, by] of trainLoader) {
      optimizer.zeroGrad();
      const stepLoss = torch.tidy(() => {
        const logits = model(bx!);
        const loss = criterion(logits.reshape(-1, VOCAB_SIZE), by!.reshape(-1));
        loss.backward();
        return Number(loss.item());
      });
      gradNormSum += nn.utils.clipGradNorm_(model.parameters(), 1.0);
      optimizer.step();
      scheduler.step();
      trainLossSum += stepLoss;
    }

    if (epoch === 1 || epoch % 10 === 0 || epoch === epochs) {
      const trainLoss = trainLossSum / trainLoader.length;
      const avgGradNorm = gradNormSum / trainLoader.length;
      const val = evaluate(model, valLoader, criterion);
      const lr = scheduler.getLastLr()[0]!;
      console.log(
        `Epoch ${String(epoch).padStart(2)} | Train Loss: ${trainLoss.toFixed(4)} | ` +
          `Val Loss: ${val.loss.toFixed(4)} (PPL ${val.ppl.toFixed(2)}, Acc ${val.tokenAcc.toFixed(1)}%) | ` +
          `GradNorm: ${avgGradNorm.toFixed(2)} | LR: ${lr.toExponential(2)}`
      );
    }
  }

  // TorchScript confidence scorer helper
  const confidenceScript = torch.jit.script(`
def forward(self, logits):
    return torch.softmax(logits, -1)
`);

  // Test autoregressive generation on held-out prompts
  const testPrompts = [
    [BOS, 3, 7, 1, 9, SEP],
    [BOS, 0, 4, 8, 2, SEP],
  ];

  console.log('\nAutoregressive generation:');
  for (const prompt of testPrompts) {
    const expected = [...prompt.slice(1, 5)].reverse().concat([EOS]);
    const { tokens, lastConfidence } = generate(model, prompt, 5, confidenceScript);
    const completion = tokens.slice(prompt.length);
    console.log(
      `Prompt: ${prompt.map(formatToken).join(' ')} -> Generated: ${completion.map(formatToken).join(' ')} ` +
        `(Expected: ${expected.map(formatToken).join(' ')}, EOS conf: ${(lastConfidence * 100).toFixed(1)}%)`
    );
  }

  // Checkpoint save / load verification
  const tmpDir = mkdtempSync(join(tmpdir(), 'node-torch-transformer-'));
  try {
    const ckptPath = join(tmpDir, 'transformer-lm.pt');
    torch.save(model.stateDict(), ckptPath);

    const restored = new CausalTransformerLM(VOCAB_SIZE, BLOCK_SIZE, 64, 4, 2, 128, 0.05);
    restored.loadStateDict(torch.load(ckptPath) as Record<string, Tensor>);
    const restoredVal = evaluate(restored, valLoader, criterion);
    console.log(
      `\nRestored checkpoint val accuracy: ${restoredVal.tokenAcc.toFixed(1)}% (PPL ${restoredVal.ppl.toFixed(2)})`
    );
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

main();
