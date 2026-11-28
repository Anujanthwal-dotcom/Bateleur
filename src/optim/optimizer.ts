import type { Tensor } from '../tensor.js';

export type ParamGroup<TOptions extends Record<string, unknown> = Record<string, unknown>> = {
  params: Tensor[];
} & TOptions;

export type ParamsInput<TOptions extends Record<string, unknown>> =
  Iterable<Tensor> | Array<{ params: Iterable<Tensor> } & Partial<TOptions>>;

export interface OptimizerStateDict {
  state: Array<Record<string, unknown>>;
  paramGroups: Array<Record<string, unknown>>;
}

export abstract class Optimizer<
  TOptions extends Record<string, unknown> = Record<string, unknown>,
> {
  readonly defaults: TOptions;
  readonly paramGroups: Array<ParamGroup<TOptions>> = [];
  readonly state = new Map<Tensor, Record<string, unknown>>();

  constructor(params: ParamsInput<TOptions>, defaults: TOptions) {
    this.defaults = { ...defaults };

    const items = Array.isArray(params) ? params : Array.from(params);
    if (items.length === 0) {
      throw new Error('optimizer got an empty parameter list');
    }

    const first = items[0];
    if (first && typeof first === 'object' && 'params' in first && !('shape' in first)) {
      for (const group of items as Array<{ params: Iterable<Tensor> } & Partial<TOptions>>) {
        this.addParamGroup(group);
      }
    } else {
      this.addParamGroup({ params: items as Tensor[] } as unknown as {
        params: Iterable<Tensor>;
      } & Partial<TOptions>);
    }
  }

  addParamGroup(group: { params: Iterable<Tensor> } & Partial<TOptions>): void {
    const paramList = Array.from(group.params);
    for (const p of paramList) {
      if (!p.isLeaf) {
        throw new Error("can't optimize a non-leaf Tensor");
      }
    }
    const merged = { ...this.defaults, ...group, params: paramList } as {
      params: Tensor[];
    } & TOptions;
    this.paramGroups.push(merged);
  }

  zeroGrad(setToNone = true): void {
    for (const group of this.paramGroups) {
      for (const p of group.params) {
        if (setToNone) {
          p.zeroGrad();
        } else if (p.grad) {
          p.grad.zero_();
        }
      }
    }
  }

  abstract step(closure?: () => Tensor): Tensor | undefined;

  stateDict(): OptimizerStateDict {
    const paramOrder: Tensor[] = [];
    for (const group of this.paramGroups) {
      for (const p of group.params) {
        paramOrder.push(p);
      }
    }
    const state = paramOrder.map((p) => ({ ...(this.state.get(p) ?? {}) }));
    const paramGroups = this.paramGroups.map((g) => {
      const { params: _omit, ...rest } = g;
      return { ...rest, paramCount: g.params.length };
    });
    return { state, paramGroups };
  }

  loadStateDict(stateDict: OptimizerStateDict): void {
    const paramOrder: Tensor[] = [];
    for (const group of this.paramGroups) {
      for (const p of group.params) {
        paramOrder.push(p);
      }
    }
    if (stateDict.state.length !== paramOrder.length) {
      throw new Error(
        `Optimizer stateDict parameter count mismatch: expected ${paramOrder.length}, got ${stateDict.state.length}`
      );
    }
    this.state.clear();
    paramOrder.forEach((p, idx) => {
      const entry = stateDict.state[idx];
      if (entry && Object.keys(entry).length > 0) {
        this.state.set(p, { ...entry });
      }
    });
  }
}
