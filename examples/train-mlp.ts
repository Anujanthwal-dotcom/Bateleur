import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import torch, { nn, optim, Tensor } from '../src/index.js';

class ClassifierMLP extends nn.Module {
  net: nn.Sequential;

  constructor(inDim: number, hiddenDim: number, numClasses: number) {
    super();
    this.net = new nn.Sequential(
      new nn.Linear(inDim, hiddenDim),
      new nn.ReLU(),
      new nn.Linear(hiddenDim, hiddenDim),
      new nn.ReLU(),
      new nn.Linear(hiddenDim, numClasses)
    );
  }

  forward(x: Tensor): Tensor {
    return this.net(x);
  }
}

function main() {
  torch.manualSeed(42);

  // Generate 3-class synthetic dataset (150 samples x 4 features)
  const samplesPerClass = 50;
  const xs: Tensor[] = [];
  const ys: Tensor[] = [];
  for (let c = 0; c < 3; c++) {
    const center = torch.zeros([1, 4]);
    center.select(1, c).fill_(3.0);
    const points = torch.randn([samplesPerClass, 4]).mul(0.5).add(center);
    const labels = torch.full([samplesPerClass], c, { dtype: torch.int64 });
    xs.push(points);
    ys.push(labels);
  }
  const xTrain = torch.cat(xs, 0);
  const yTrain = torch.cat(ys, 0);

  const model = new ClassifierMLP(4, 32, 3);
  const criterion = new nn.CrossEntropyLoss();
  const optimizer = new optim.AdamW(model.parameters(), { lr: 0.03 });

  console.log('Training ClassifierMLP with node-torch...');
  for (let epoch = 1; epoch <= 80; epoch++) {
    optimizer.zeroGrad();
    const logits = model(xTrain);
    const loss = criterion(logits, yTrain);
    loss.backward();
    optimizer.step();

    if (epoch === 1 || epoch % 20 === 0) {
      const acc = torch.noGrad(() => {
        const preds = logits.argmax(1);
        return Number(preds.eq(yTrain).float().mean().item()) * 100;
      });
      console.log(
        `Epoch ${String(epoch).padStart(2)} | Loss: ${Number(loss.item()).toFixed(4)} | Acc: ${acc.toFixed(1)}%`
      );
    }
  }

  const tmpDir = mkdtempSync(join(tmpdir(), 'node-torch-example-'));
  try {
    const ckpt = join(tmpDir, 'mlp.pt');
    torch.save(model.stateDict(), ckpt);

    const restored = new ClassifierMLP(4, 32, 3);
    restored.loadStateDict(torch.load(ckpt) as Record<string, Tensor>);
    restored.eval();

    const evalAcc = torch.noGrad(() => {
      const preds = restored(xTrain).argmax(1);
      return Number(preds.eq(yTrain).float().mean().item()) * 100;
    });
    console.log(`Restored checkpoint evaluation accuracy: ${evalAcc.toFixed(1)}%`);
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

main();
