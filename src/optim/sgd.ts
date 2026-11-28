import { enableGrad, noGrad } from '../autograd.js';
import type { Tensor } from '../tensor.js';
import { Optimizer, type ParamsInput } from './optimizer.js';

export interface SGDOptions extends Record<string, unknown> {
  lr: number;
  momentum?: number;
  dampening?: number;
  weightDecay?: number;
  nesterov?: boolean;
  maximize?: boolean;
}

type ResolvedSGDOptions = Required<SGDOptions>;

export class SGD extends Optimizer<ResolvedSGDOptions> {
  constructor(params: ParamsInput<ResolvedSGDOptions>, options: SGDOptions) {
    if (options.lr < 0) throw new RangeError(`Invalid learning rate: ${options.lr}`);
    if ((options.momentum ?? 0) < 0)
      throw new RangeError(`Invalid momentum value: ${options.momentum}`);
    if ((options.weightDecay ?? 0) < 0) {
      throw new RangeError(`Invalid weightDecay value: ${options.weightDecay}`);
    }
    if (options.nesterov && ((options.momentum ?? 0) <= 0 || (options.dampening ?? 0) !== 0)) {
      throw new Error('Nesterov momentum requires a momentum and zero dampening');
    }
    super(params, {
      lr: options.lr,
      momentum: options.momentum ?? 0,
      dampening: options.dampening ?? 0,
      weightDecay: options.weightDecay ?? 0,
      nesterov: options.nesterov ?? false,
      maximize: options.maximize ?? false,
    });
  }

  step(closure?: () => Tensor): Tensor | undefined {
    let loss: Tensor | undefined;
    if (closure) {
      loss = enableGrad(closure);
    }

    noGrad(() => {
      for (const group of this.paramGroups) {
        const { lr, momentum, dampening, weightDecay, nesterov, maximize } = group;

        for (const p of group.params) {
          const rawGrad = p.grad;
          if (!rawGrad) continue;

          let dP = maximize ? rawGrad.neg() : rawGrad.clone();
          if (weightDecay !== 0) {
            dP.add_(p, weightDecay);
          }

          if (momentum !== 0) {
            let pState = this.state.get(p);
            if (!pState) {
              pState = {};
              this.state.set(p, pState);
            }
            let buf = pState.momentumBuffer as Tensor | undefined;
            if (!buf) {
              buf = dP.clone();
              pState.momentumBuffer = buf;
            } else {
              buf.mul_(momentum).add_(dP, 1 - dampening);
            }

            if (nesterov) {
              dP = dP.add(buf, momentum);
            } else {
              dP = buf;
            }
          }

          p.add_(dP, -lr);
        }
      }
    });

    return loss;
  }
}
