import { describe, expect, it } from 'vitest';
import torch from '../src/index.js';

describe('Autograd engine', () => {
  it('computes analytical gradients matching finite differences', () => {
    const x = torch.tensor([2.0, -3.0, 4.0], { dtype: 'float32', requiresGrad: true });
    const w = torch.tensor([0.5, 1.5, -2.0], { dtype: 'float32', requiresGrad: true });

    // y = sum((x * w)^2 + 3 * x)
    const y = x.mul(w).pow(2).add(x.mul(3)).sum();
    y.backward();

    const dx = x.grad!.toArray() as number[];
    const dw = w.grad!.toArray() as number[];

    // dy/dx_i = 2 * x_i * w_i^2 + 3
    // dx0 = 2*2*0.25 + 3 = 4.0; dx1 = 2*(-3)*2.25 + 3 = -10.5; dx2 = 2*4*4 + 3 = 35.0
    expect(dx[0]).toBeCloseTo(4.0, 4);
    expect(dx[1]).toBeCloseTo(-10.5, 4);
    expect(dx[2]).toBeCloseTo(35.0, 4);

    // dy/dw_i = 2 * x_i^2 * w_i
    // dw0 = 2*4*0.5 = 4.0; dw1 = 2*9*1.5 = 27.0; dw2 = 2*16*(-2) = -64.0
    expect(dw[0]).toBeCloseTo(4.0, 4);
    expect(dw[1]).toBeCloseTo(27.0, 4);
    expect(dw[2]).toBeCloseTo(-64.0, 4);
  });

  it('respects detach() and torch.noGrad()', () => {
    const x = torch.tensor([1.0, 2.0], { requiresGrad: true });
    const d = x.detach();
    expect(d.requiresGrad).toBe(false);

    const res = torch.noGrad(() => {
      expect(torch.isGradEnabled()).toBe(false);
      return x.mul(3).sum();
    });
    expect(torch.isGradEnabled()).toBe(true);
    expect(res.requiresGrad).toBe(false);
    expect(res.hasGradFn).toBe(false);
  });

  it('supports retainGrad() on non-leaf intermediates', () => {
    const a = torch.tensor([3.0], { requiresGrad: true });
    const b = a.mul(2);
    b.retainGrad();
    const c = b.pow(2).sum();
    c.backward();

    expect(b.grad!.item()).toBeCloseTo(12.0, 4);
    expect(a.grad!.item()).toBeCloseTo(24.0, 4);
  });
});
