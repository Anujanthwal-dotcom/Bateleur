import { describe, expect, it } from 'vitest';
import torch from '../src/index.js';

describe('Advanced indexing, math, linalg, and fft', () => {
  it('supports multi-axis tensor.index() and indexPut_()', () => {
    const x = torch.arange(0, 12).float().reshape(3, 4);
    const sub = x.index({ start: 1, end: 3 }, { start: 1, end: 3 });
    expect(sub.toArray()).toEqual([
      [5, 6],
      [9, 10],
    ]);

    const mask = x.gt(9);
    expect(x.maskedSelect(mask).toArray()).toEqual([10, 11]);
    expect(x.nonzero().shape).toEqual([11, 2]);

    x.indexPut_([mask], -1);
    expect(x.index(2, { start: 2, end: 4 }).toArray()).toEqual([-1, -1]);
  });

  it('supports topk, sort, argsort, tril, triu, and trig/math ops', () => {
    const v = torch.tensor([3.0, 1.0, 4.0, 2.0]);
    const top = v.topk(2);
    expect(top.values.toArray()).toEqual([4, 3]);
    expect(top.indices.toArray()).toEqual([2, 0]);

    const sorted = v.sort();
    expect(sorted.values.toArray()).toEqual([1, 2, 3, 4]);
    expect(v.argsort().toArray()).toEqual([1, 3, 0, 2]);

    const m = torch.ones([3, 3]);
    expect(m.tril().toArray()).toEqual([
      [1, 0, 0],
      [1, 1, 0],
      [1, 1, 1],
    ]);
    expect(m.triu(1).toArray()).toEqual([
      [0, 1, 1],
      [0, 0, 1],
      [0, 0, 0],
    ]);
  });

  it('supports torch.linalg decompositions and linear solvers', () => {
    const a = torch.tensor(
      [
        [4.0, 2.0],
        [2.0, 3.0],
      ],
      { dtype: 'float32' }
    );
    const b = torch.tensor([[6.0], [5.0]], { dtype: 'float32' });

    const sol = torch.linalg.solve(a, b);
    const reconstructed = a.matmul(sol);
    const recArr = reconstructed.toArray() as number[][];
    expect(recArr[0]![0]).toBeCloseTo(6.0, 4);
    expect(recArr[1]![0]).toBeCloseTo(5.0, 4);

    const chol = torch.linalg.cholesky(a);
    const prod = chol.matmul(chol.t()).toArray() as number[][];
    expect(prod[0]![0]).toBeCloseTo(4.0, 4);
    expect(prod[1]![1]).toBeCloseTo(3.0, 4);

    const { U, S, Vh } = torch.linalg.svd(a);
    expect(U.shape).toEqual([2, 2]);
    expect(S.shape).toEqual([2]);
    expect(Vh.shape).toEqual([2, 2]);

    const { Q, R } = torch.linalg.qr(a);
    expect(Q.shape).toEqual([2, 2]);
    expect(R.shape).toEqual([2, 2]);

    expect(Number(torch.linalg.det(a).item())).toBeCloseTo(8.0, 4);
    expect(Number(torch.linalg.matrixRank(a).item())).toBe(2);
    expect(
      Number(torch.linalg.norm(torch.tensor([3.0, 4.0], { dtype: 'float32' })).item())
    ).toBeCloseTo(5.0, 4);
  });

  it('supports torch.fft roundtrips (fft/ifft and rfft/irfft)', () => {
    const signal = torch.tensor([1.0, 2.0, 3.0, 4.0], { dtype: 'float32' });
    const freq = torch.fft.fft(signal);
    expect(freq.dtype).toBe('complex64');
    expect(freq.shape).toEqual([4]);

    const recon = torch.fft.ifft(freq).real().toArray() as number[];
    recon.forEach((val, idx) => expect(val).toBeCloseTo(idx + 1, 4));

    const rfreq = torch.fft.rfft(signal);
    expect(rfreq.shape).toEqual([3]);
    const rrecon = torch.fft.irfft(rfreq, 4).toArray() as number[];
    rrecon.forEach((val, idx) => expect(val).toBeCloseTo(idx + 1, 4));
  });
});
