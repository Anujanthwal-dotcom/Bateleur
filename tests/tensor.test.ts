import { describe, expect, it } from 'vitest';
import torch from '../src/index.js';

describe('Tensor operations', () => {
  it('creates tensors from nested arrays, TypedArrays, and factories', () => {
    const a = torch.tensor([
      [1, 2, 3],
      [4, 5, 6],
    ]);
    expect(a.shape).toEqual([2, 3]);
    expect(a.ndim).toBe(2);
    expect(a.numel).toBe(6);
    expect(a.dtype).toBe('int64');
    expect(a.toArray()).toEqual([
      [1, 2, 3],
      [4, 5, 6],
    ]);

    const f = torch.tensor(new Float32Array([1.5, 2.5, 3.5, 4.5])).reshape(2, 2);
    expect(f.shape).toEqual([2, 2]);
    expect(f.dtype).toBe('float32');
    expect(Array.from(f.toTypedArray() as Float32Array)).toEqual([1.5, 2.5, 3.5, 4.5]);

    const z = torch.zeros([2, 3]);
    expect(z.sum().item()).toBe(0);

    const o = torch.ones([2, 3]);
    expect(o.sum().item()).toBe(6);

    const r = torch.arange(0, 5, 1);
    expect(r.toArray()).toEqual([0, 1, 2, 3, 4]);

    const e = torch.eye(3);
    expect(e.toArray()).toEqual([
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]);
  });

  it('performs elementwise arithmetic, broadcasting, and matmul', () => {
    const a = torch.tensor(
      [
        [1, 2],
        [3, 4],
      ],
      { dtype: 'float32' }
    );
    const b = torch.tensor([10, 20], { dtype: 'float32' });

    const added = a.add(b);
    expect(added.toArray()).toEqual([
      [11, 22],
      [13, 24],
    ]);

    const prod = a.matmul(a.t());
    expect(prod.toArray()).toEqual([
      [5, 11],
      [11, 25],
    ]);

    expect(a.mul(2).sub(1).toArray()).toEqual([
      [1, 3],
      [5, 7],
    ]);
  });

  it('supports shape manipulation, slicing, cat, stack, and reductions', () => {
    const x = torch.arange(0, 12).float().reshape(3, 4);
    expect(x.transpose(0, 1).shape).toEqual([4, 3]);
    expect(x.slice(0, 1, 3).shape).toEqual([2, 4]);
    expect(x.unsqueeze(0).shape).toEqual([1, 3, 4]);
    expect(x.unsqueeze(0).squeeze(0).shape).toEqual([3, 4]);

    const c = torch.cat([x, x], 0);
    expect(c.shape).toEqual([6, 4]);

    const s = torch.stack([x, x], 0);
    expect(s.shape).toEqual([2, 3, 4]);

    const rowMeans = x.mean(1);
    expect(rowMeans.toArray()).toEqual([1.5, 5.5, 9.5]);

    const m = x.max(1);
    expect(m.values.toArray()).toEqual([3, 7, 11]);
    expect(m.indices.toArray()).toEqual([3, 3, 3]);
  });

  it('manages disposal and tidy scopes safely', () => {
    let temp!: ReturnType<typeof torch.ones>;
    const kept = torch.tidy(() => {
      temp = torch.ones([4, 4]);
      const doubled = temp.mul(2);
      return doubled.sum();
    });

    expect(temp.isDisposed).toBe(true);
    expect(kept.isDisposed).toBe(false);
    expect(kept.item()).toBe(32);

    kept.dispose();
    expect(kept.isDisposed).toBe(true);
    expect(() => kept.item()).toThrow();
  });
});
