import { noGrad, tidy } from '../autograd.js';
import { getNative } from '../native.js';
import { Tensor } from '../tensor.js';

function normalizeParams(parameters: Tensor | Iterable<Tensor>): Tensor[] {
  if (parameters instanceof Tensor) {
    return [parameters];
  }
  return Array.from(parameters);
}

/**
 * Clips gradient norm of an iterable of parameters in-place (mirrors `torch.nn.utils.clip_grad_norm_`).
 * Returns the total norm of the parameter gradients prior to clipping.
 */
export function clipGradNorm_(
  parameters: Tensor | Iterable<Tensor>,
  maxNorm: number,
  normType = 2.0,
  errorIfNonfinite = false
): number {
  const params = normalizeParams(parameters);

  return noGrad(() =>
    tidy(() => {
      const grads: Tensor[] = [];
      for (const p of params) {
        const g = p.grad;
        if (g !== null) {
          grads.push(g);
        }
      }
      if (grads.length === 0) {
        return 0.0;
      }

      let totalNorm: number;
      if (normType === Infinity) {
        totalNorm = 0;
        for (const g of grads) {
          const m = Number(g.abs().max().item());
          if (m > totalNorm || Number.isNaN(m)) {
            totalNorm = m;
          }
        }
      } else {
        let accum = 0;
        for (const g of grads) {
          const normT = new Tensor(getNative().linalgNorm(g._raw, normType, null, false));
          const val = Number(normT.item());
          accum += Math.pow(val, normType);
        }
        totalNorm = Math.pow(accum, 1.0 / normType);
      }

      if (errorIfNonfinite && !Number.isFinite(totalNorm)) {
        throw new RangeError(
          `The total norm of order ${normType} for gradients from \`parameters\` is non-finite (${totalNorm}), so it cannot be clipped.`
        );
      }

      const clipCoef = maxNorm / (totalNorm + 1e-6);
      if (clipCoef < 1) {
        for (const g of grads) {
          g.mul_(clipCoef);
        }
      }
      return totalNorm;
    })
  );
}

/**
 * Clips gradient of an iterable of parameters at specified value in-place
 * (mirrors `torch.nn.utils.clip_grad_value_`).
 */
export function clipGradValue_(parameters: Tensor | Iterable<Tensor>, clipValue: number): void {
  const params = normalizeParams(parameters);
  const clipVal = Math.abs(clipValue);

  noGrad(() =>
    tidy(() => {
      for (const p of params) {
        const g = p.grad;
        if (g !== null) {
          g.clamp_(-clipVal, clipVal);
        }
      }
    })
  );
}
