import { enableGrad, noGrad } from '../autograd.js';
import { getNative } from '../native.js';
import { Tensor } from '../tensor.js';
import { Optimizer, type ParamsInput } from './optimizer.js';

export interface AdamOptions extends Record<string, unknown> {
  lr?: number;
  betas?: [number, number];
  eps?: number;
  weightDecay?: number;
  amsgrad?: boolean;
  maximize?: boolean;
  decoupledWeightDecay?: boolean;
}

type ResolvedAdamOptions = Required<AdamOptions>;

export class Adam extends Optimizer<ResolvedAdamOptions> {
  constructor(params: ParamsInput<ResolvedAdamOptions>, options: AdamOptions = {}) {
    const lr = options.lr ?? 1e-3;
    const betas = options.betas ?? [0.9, 0.999];
    const eps = options.eps ?? 1e-8;
    const weightDecay = options.weightDecay ?? 0;

    if (lr < 0) throw new RangeError(`Invalid learning rate: ${lr}`);
    if (eps < 0) throw new RangeError(`Invalid epsilon value: ${eps}`);
    if (betas[0] < 0 || betas[0] >= 1) throw new RangeError(`Invalid beta[0]: ${betas[0]}`);
    if (betas[1] < 0 || betas[1] >= 1) throw new RangeError(`Invalid beta[1]: ${betas[1]}`);
    if (weightDecay < 0) throw new RangeError(`Invalid weightDecay: ${weightDecay}`);

    super(params, {
      lr,
      betas,
      eps,
      weightDecay,
      amsgrad: options.amsgrad ?? false,
      maximize: options.maximize ?? false,
      decoupledWeightDecay: options.decoupledWeightDecay ?? false,
    });
  }

  step(closure?: () => Tensor): Tensor | undefined {
    let loss: Tensor | undefined;
    if (closure) {
      loss = enableGrad(closure);
    }

    noGrad(() => {
      for (const group of this.paramGroups) {
        const { lr, betas, eps, weightDecay, amsgrad, maximize, decoupledWeightDecay } = group;
        const [beta1, beta2] = betas;

        for (const p of group.params) {
          const rawGrad = p.grad;
          if (!rawGrad) continue;

          const grad = maximize ? rawGrad.neg() : rawGrad.clone();
          if (!decoupledWeightDecay && weightDecay !== 0) {
            grad.add_(p, weightDecay);
          }

          let pState = this.state.get(p);
          if (!pState) {
            pState = {
              step: 0,
              expAvg: new Tensor(getNative().zerosLike(p._raw)),
              expAvgSq: new Tensor(getNative().zerosLike(p._raw)),
              ...(amsgrad ? { maxExpAvgSq: new Tensor(getNative().zerosLike(p._raw)) } : {}),
            };
            this.state.set(p, pState);
          }

          const step = (pState.step as number) + 1;
          pState.step = step;
          const expAvg = pState.expAvg as Tensor;
          const expAvgSq = pState.expAvgSq as Tensor;

          if (decoupledWeightDecay && weightDecay !== 0) {
            p.mul_(1 - lr * weightDecay);
          }

          // m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
          expAvg.mul_(beta1).add_(grad, 1 - beta1);
          // v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
          expAvgSq.mul_(beta2).addcmul_(grad, grad, 1 - beta2);

          const biasCorrection1 = 1 - Math.pow(beta1, step);
          const biasCorrection2 = 1 - Math.pow(beta2, step);

          let denom: Tensor;
          if (amsgrad) {
            const maxExpAvgSq = pState.maxExpAvgSq as Tensor;
            const updatedMax = maxExpAvgSq.clone();
            const mask = expAvgSq.gt(maxExpAvgSq);
            // elementwise max: maxExpAvgSq = where(expAvgSq > maxExpAvgSq, expAvgSq, maxExpAvgSq)
            const nextMax = new Tensor(
              getNative().where(mask._raw, expAvgSq._raw, updatedMax._raw)
            );
            maxExpAvgSq.copy_(nextMax);
            denom = maxExpAvgSq.div(biasCorrection2).sqrt().add(eps);
            updatedMax.dispose();
            mask.dispose();
            nextMax.dispose();
          } else {
            denom = expAvgSq.div(biasCorrection2).sqrt().add(eps);
          }

          const stepSize = lr / biasCorrection1;
          p.addcdiv_(expAvg, denom, -stepSize);

          grad.dispose();
          denom.dispose();
        }
      }
    });

    return loss;
  }
}

export class AdamW extends Adam {
  constructor(
    params: ParamsInput<ResolvedAdamOptions>,
    options: Omit<AdamOptions, 'decoupledWeightDecay'> = {}
  ) {
    super(params, {
      weightDecay: 1e-2,
      ...options,
      decoupledWeightDecay: true,
    });
  }
}
