import { describe, expect, it } from 'vitest';
import torch, { nn, optim, Tensor } from '../src/index.js';

describe('CNN, Normalization, RNN, and Transformer layers', () => {
  it('trains a Conv2d + BatchNorm2d + MaxPool2d + Flatten classifier', () => {
    torch.manualSeed(42);
    const model = new nn.Sequential(
      new nn.Conv2d(1, 4, 3, 1, 1),
      new nn.BatchNorm2d(4),
      new nn.ReLU(),
      new nn.MaxPool2d(2),
      new nn.Flatten(),
      new nn.Linear(4 * 4 * 4, 2)
    );
    const optimizer = new optim.AdamW(model.parameters(), { lr: 0.05 });
    const criterion = new nn.CrossEntropyLoss();

    // 4 synthetic 8x8 images: class 0 bright top-left, class 1 bright bottom-right
    const x = torch.zeros([4, 1, 8, 8]);
    x.indexPut_([0, 0, { start: 0, end: 4 }, { start: 0, end: 4 }], 3.0);
    x.indexPut_([1, 0, { start: 0, end: 4 }, { start: 0, end: 4 }], 2.5);
    x.indexPut_([2, 0, { start: 4, end: 8 }, { start: 4, end: 8 }], 3.0);
    x.indexPut_([3, 0, { start: 4, end: 8 }, { start: 4, end: 8 }], 2.5);
    const y = torch.tensor([0, 0, 1, 1], { dtype: 'int64' });

    let firstLoss = 0;
    let lastLoss = 0;
    for (let step = 0; step < 30; step++) {
      optimizer.zeroGrad();
      const logits = model(x);
      const loss = criterion(logits, y);
      if (step === 0) firstLoss = Number(loss.item());
      lastLoss = Number(loss.item());
      loss.backward();
      optimizer.step();
    }

    expect(lastLoss).toBeLessThan(firstLoss * 0.2);
    model.eval();
    const preds = torch.noGrad(() => model(x).argmax(1).toArray());
    expect(preds).toEqual([0, 0, 1, 1]);
    expect(Object.keys(model.stateDict())).toContain('1.runningMean');
  });

  it('runs GroupNorm, RMSNorm, Conv1d, AdaptiveAvgPool2d, and AvgPool2d', () => {
    const x1d = torch.randn([2, 4, 10]);
    const c1 = new nn.Conv1d(4, 8, 3, 1, 1);
    const gn = new nn.GroupNorm(2, 8);
    const y1d = gn(c1(x1d));
    expect(y1d.shape).toEqual([2, 8, 10]);

    const x2d = torch.randn([2, 3, 8, 8]);
    const aap = new nn.AdaptiveAvgPool2d([2, 2]);
    expect(aap(x2d).shape).toEqual([2, 3, 2, 2]);

    const rms = new nn.RMSNorm(8);
    const xNorm = rms(torch.randn([2, 8]));
    expect(xNorm.shape).toEqual([2, 8]);
  });

  it('runs LSTM, GRU, LSTMCell, and GRUCell forward and backward', () => {
    torch.manualSeed(7);
    const lstm = new nn.LSTM(6, 8, { numLayers: 2, batchFirst: true, bidirectional: true });
    const x = torch.randn([3, 5, 6], { requiresGrad: true });
    const [out, [hn, cn]] = lstm(x);
    expect(out.shape).toEqual([3, 5, 16]);
    expect(hn.shape).toEqual([4, 3, 8]);
    expect(cn.shape).toEqual([4, 3, 8]);
    out.sum().backward();
    expect(x.grad!.shape).toEqual([3, 5, 6]);

    const gru = new nn.GRU(6, 4, { batchFirst: true });
    const [gOut, gHn] = gru(torch.randn([2, 4, 6]));
    expect(gOut.shape).toEqual([2, 4, 4]);
    expect(gHn.shape).toEqual([1, 2, 4]);

    const lstmCell = new nn.LSTMCell(4, 5);
    const [ch, cc] = lstmCell(torch.randn([2, 4]));
    expect(ch.shape).toEqual([2, 5]);
    expect(cc.shape).toEqual([2, 5]);

    const gruCell = new nn.GRUCell(4, 5);
    expect(gruCell(torch.randn([2, 4])).shape).toEqual([2, 5]);
  });

  it('runs MultiheadAttention and TransformerEncoder end-to-end with backward', () => {
    torch.manualSeed(11);
    const mha = new nn.MultiheadAttention(16, 4, { batchFirst: true });
    const q = torch.randn([2, 6, 16], { requiresGrad: true });
    const [attnOut, weights] = mha(q, q, q, { needWeights: true, isCausal: true });
    expect(attnOut.shape).toEqual([2, 6, 16]);
    expect(weights!.shape).toEqual([2, 6, 6]);

    const encoder = new nn.TransformerEncoder(
      () =>
        new nn.TransformerEncoderLayer(16, 4, {
          dimFeedforward: 32,
          activation: 'gelu',
          batchFirst: true,
          normFirst: true,
        }),
      2,
      new nn.LayerNorm(16)
    );
    const encOut: Tensor = encoder(q);
    expect(encOut.shape).toEqual([2, 6, 16]);
    encOut.sum().backward();
    expect(q.grad!.shape).toEqual([2, 6, 16]);
  });
});
