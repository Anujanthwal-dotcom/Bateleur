import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import torch, { nn, optim, Tensor } from '../src/index.js';
import { DataLoader, TensorDataset } from '../src/utils/data/index.js';

class Net extends nn.Module {
  fc1: nn.Linear;
  act: nn.ReLU;
  fc2: nn.Linear;

  constructor() {
    super();
    this.fc1 = new nn.Linear(2, 16);
    this.act = new nn.ReLU();
    this.fc2 = new nn.Linear(16, 2);
  }

  forward(x: Tensor): Tensor {
    return this.fc2(this.act(this.fc1(x)));
  }
}

function main() {
  torch.manualSeed(42);

  // 1. Dataset & DataLoader
  const x = torch.tensor(
    [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
    ],
    { dtype: torch.float32 }
  );
  const y = torch.tensor([0, 1, 1, 0], { dtype: torch.int64 });
  const loader = new DataLoader(new TensorDataset(x, y), { batchSize: 4, shuffle: true });

  // 2. Model, Loss, Optimizer, Scheduler
  const model = new Net();
  const criterion = new nn.CrossEntropyLoss();
  const optimizer = new optim.AdamW(model.parameters(), { lr: 0.05 });
  const scheduler = new optim.lr_scheduler.StepLR(optimizer, 50, 0.5);

  // 3. Training loop
  for (let epoch = 1; epoch <= 150; epoch++) {
    for (const [bx, by] of loader) {
      optimizer.zeroGrad();
      const logits = model(bx!);
      const loss = criterion(logits, by!);
      loss.backward();
      optimizer.step();

      if (epoch % 50 === 0) {
        console.log(`Epoch ${epoch} | Loss: ${Number(loss.item()).toFixed(4)}`);
      }
    }
    scheduler.step();
  }

  // 4. Evaluate & Save/Load
  model.eval();
  const preds = torch.noGrad(() => model(x).argmax(1).toArray());
  console.log('Predictions:', preds);

  const dir = mkdtempSync(join(tmpdir(), 'node-torch-my-test-'));
  try {
    const ckptPath = join(dir, 'xor.pt');
    torch.save(model.stateDict(), ckptPath);

    const reloaded = new Net();
    reloaded.loadStateDict(torch.load(ckptPath) as Record<string, Tensor>);
    reloaded.eval();
    console.log(
      'Reloaded:',
      torch.noGrad(() => reloaded(x).argmax(1).toArray())
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

main();
