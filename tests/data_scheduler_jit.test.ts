import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import torch, { optim, Tensor } from '../src/index.js';
import { DataLoader, TensorDataset, randomSplit } from '../src/utils/data/index.js';

describe('DataLoader, LR Schedulers, and TorchScript JIT', () => {
  it('batches and shuffles with TensorDataset, randomSplit, and DataLoader', () => {
    const x = torch.arange(0, 20).float().reshape(10, 2);
    const y = torch.arange(0, 10, 1, { dtype: 'int64' });
    const dataset = new TensorDataset(x, y);
    expect(dataset.length).toBe(10);

    const [trainDs, valDs] = randomSplit(dataset, [8, 2]);
    expect(trainDs!.length).toBe(8);
    expect(valDs!.length).toBe(2);

    const loader = new DataLoader(trainDs!, { batchSize: 3, shuffle: true });
    expect(loader.length).toBe(3);

    let totalSeen = 0;
    for (const [bx, by] of loader) {
      totalSeen += bx!.shape[0]!;
      expect(bx!.shape[1]).toBe(2);
      expect(by!.shape[0]).toBe(bx!.shape[0]);
    }
    expect(totalSeen).toBe(8);
  });

  it('updates optimizer learning rates with StepLR, CosineAnnealingLR, OneCycleLR, and ReduceLROnPlateau', () => {
    const w = torch.ones([2, 2], { requiresGrad: true });
    const opt = new optim.SGD([w], { lr: 0.1 });

    const stepSch = new optim.lr_scheduler.StepLR(opt, 2, 0.5);
    expect(stepSch.getLastLr()[0]).toBeCloseTo(0.1, 6);
    stepSch.step(); // epoch 1
    expect(opt.paramGroups[0]!.lr).toBeCloseTo(0.1, 6);
    stepSch.step(); // epoch 2
    expect(opt.paramGroups[0]!.lr).toBeCloseTo(0.05, 6);

    const opt2 = new optim.AdamW([w], { lr: 0.1 });
    const cosSch = new optim.lr_scheduler.CosineAnnealingLR(opt2, 10, 0.0);
    for (let i = 0; i < 10; i++) cosSch.step();
    expect(opt2.paramGroups[0]!.lr).toBeCloseTo(0.0, 6);

    const opt3 = new optim.Adam([w], { lr: 0.01 });
    const oneCycle = new optim.lr_scheduler.OneCycleLR(opt3, 0.1, 10);
    oneCycle.step();
    oneCycle.step();
    oneCycle.step();
    expect(opt3.paramGroups[0]!.lr).toBeCloseTo(0.1, 3);

    const opt4 = new optim.SGD([w], { lr: 0.1 });
    const plateau = new optim.lr_scheduler.ReduceLROnPlateau(opt4, { patience: 1, factor: 0.5 });
    plateau.step(1.0);
    plateau.step(1.1);
    plateau.step(1.1);
    expect(opt4.paramGroups[0]!.lr).toBeCloseTo(0.05, 6);
  });

  it('scripts, saves, loads, and executes TorchScript modules via torch.jit', () => {
    const mod = torch.jit.script(`
def forward(self, x):
    return x * 2.0 + 1.0
`);
    const x = torch.tensor([1.0, 2.0, 3.0], { dtype: 'float32' });
    const y = mod(x) as Tensor;
    expect(y.toArray()).toEqual([3, 5, 7]);

    const dir = mkdtempSync(join(tmpdir(), 'node-torch-jit-'));
    try {
      const jitPath = join(dir, 'script.pt');
      mod.save(jitPath);

      const loaded = torch.jit.load(jitPath);
      loaded.eval();
      const y2 = loaded(x) as Tensor;
      expect(y2.toArray()).toEqual([3, 5, 7]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
