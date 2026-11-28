import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import torch, { nn, optim, Tensor } from '../src/index.js';

class XORNet extends nn.Module {
  fc1: nn.Linear;
  act: nn.Tanh;
  fc2: nn.Linear;

  constructor() {
    super();
    this.fc1 = new nn.Linear(2, 8);
    this.act = new nn.Tanh();
    this.fc2 = new nn.Linear(8, 1);
  }

  forward(x: Tensor): Tensor {
    return this.fc2(this.act(this.fc1(x)));
  }
}

describe('nn.Module, optim, and serialization', () => {
  it('supports callable module invocation model(x) and stateDict tracking', () => {
    torch.manualSeed(42);
    const model = new XORNet();
    const x = torch.tensor(
      [
        [0, 0],
        [1, 1],
      ],
      { dtype: 'float32' }
    );

    const out1 = model(x);
    const out2 = model.forward(x);
    expect(out1.shape).toEqual([2, 1]);
    expect(out1.toArray()).toEqual(out2.toArray());

    const keys = Object.keys(model.stateDict());
    expect(keys).toEqual(['fc1.weight', 'fc1.bias', 'fc2.weight', 'fc2.bias']);
    expect(model.parameters().length).toBe(4);
  });

  it('trains an MLP to solve XOR using BCEWithLogitsLoss + AdamW', () => {
    torch.manualSeed(123);
    const model = new XORNet();
    const criterion = new nn.BCEWithLogitsLoss();
    const optimizer = new optim.AdamW(model.parameters(), { lr: 0.05 });

    const x = torch.tensor(
      [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
      ],
      { dtype: 'float32' }
    );
    const y = torch.tensor([[0], [1], [1], [0]], { dtype: 'float32' });

    let firstLoss = 0;
    let lastLoss = 0;
    for (let step = 0; step < 250; step++) {
      optimizer.zeroGrad();
      const logits = model(x);
      const loss = criterion(logits, y);
      if (step === 0) firstLoss = Number(loss.item());
      lastLoss = Number(loss.item());
      loss.backward();
      optimizer.step();
    }

    expect(lastLoss).toBeLessThan(firstLoss * 0.1);
    expect(lastLoss).toBeLessThan(0.05);

    const probs = torch.noGrad(() => model(x).sigmoid().toArray() as number[][]);
    expect(probs[0]![0]!).toBeLessThan(0.1);
    expect(probs[1]![0]!).toBeGreaterThan(0.9);
    expect(probs[2]![0]!).toBeGreaterThan(0.9);
    expect(probs[3]![0]!).toBeLessThan(0.1);
  });

  it('trains a linear classifier with CrossEntropyLoss + SGD and saves/loads checkpoints', () => {
    torch.manualSeed(7);
    const model = new nn.Sequential(new nn.Linear(4, 16), new nn.ReLU(), new nn.Linear(16, 3));
    const criterion = new nn.CrossEntropyLoss();
    const optimizer = new optim.SGD(model.parameters(), { lr: 0.1, momentum: 0.9 });

    // 3 separable clusters in R^4
    const x = torch.tensor(
      [
        [2, 0, 0, 0],
        [2.2, 0.1, -0.1, 0],
        [0, 2, 0, 0],
        [-0.1, 2.1, 0.1, 0],
        [0, 0, 2, 0],
        [0.1, -0.1, 2.2, 0],
      ],
      { dtype: 'float32' }
    );
    const targets = torch.tensor([0, 0, 1, 1, 2, 2], { dtype: 'int64' });

    for (let epoch = 0; epoch < 60; epoch++) {
      optimizer.zeroGrad();
      const logits = model(x);
      const loss = criterion(logits, targets);
      loss.backward();
      optimizer.step();
    }

    model.eval();
    const predsBefore = torch.noGrad(() => model(x).argmax(1).toArray());
    expect(predsBefore).toEqual([0, 0, 1, 1, 2, 2]);

    const dir = mkdtempSync(join(tmpdir(), 'node-torch-test-'));
    try {
      const ckptPath = join(dir, 'model.pt');
      torch.save(model.stateDict(), ckptPath);

      const loadedModel = new nn.Sequential(
        new nn.Linear(4, 16),
        new nn.ReLU(),
        new nn.Linear(16, 3)
      );
      const loadedState = torch.load(ckptPath) as Record<string, Tensor>;
      loadedModel.loadStateDict(loadedState);
      loadedModel.eval();

      const predsAfter = torch.noGrad(() => loadedModel(x).argmax(1).toArray());
      expect(predsAfter).toEqual(predsBefore);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('clips gradients via nn.utils.clipGradNorm_ and clipGradValue_', () => {
    const p1 = torch.tensor([3.0, 0.0], { dtype: 'float32', requiresGrad: true });
    const p2 = torch.tensor([0.0, 4.0], { dtype: 'float32', requiresGrad: true });

    // loss = 3*p1[0] + 4*p2[1] -> grads = [3, 0] and [0, 4], total L2 norm = 5
    const loss = p1
      .mul(torch.tensor([3.0, 0.0]))
      .sum()
      .add(p2.mul(torch.tensor([0.0, 4.0])).sum());
    loss.backward();

    const totalNorm = nn.utils.clipGradNorm_([p1, p2], 2.5);
    expect(totalNorm).toBeCloseTo(5.0, 4);

    const g1 = p1.grad!.toArray() as number[];
    const g2 = p2.grad!.toArray() as number[];
    expect(g1[0]).toBeCloseTo(1.5, 4);
    expect(g2[1]).toBeCloseTo(2.0, 4);

    nn.utils.clipGradValue_([p1, p2], 1.75);
    expect((p1.grad!.toArray() as number[])[0]).toBeCloseTo(1.5, 4);
    expect((p2.grad!.toArray() as number[])[1]).toBeCloseTo(1.75, 4);
  });
});
