import type { Optimizer } from './optimizer.js';

export abstract class LRScheduler {
  readonly optimizer: Optimizer<any>;
  lastEpoch: number;
  readonly baseLrs: number[];
  protected _lastLr: number[];

  constructor(optimizer: Optimizer<any>, lastEpoch = -1) {
    this.optimizer = optimizer;
    this.lastEpoch = lastEpoch;
    this.baseLrs = optimizer.paramGroups.map((g) => {
      const lr = g.lr;
      if (typeof lr !== 'number') {
        throw new Error('ParamGroup must have numeric lr for LRScheduler');
      }
      return lr;
    });
    this._lastLr = [...this.baseLrs];

    if (lastEpoch === -1) {
      this.lastEpoch = 0;
    } else {
      this.step();
    }
  }

  abstract getLr(): number[];

  getLastLr(): number[] {
    return [...this._lastLr];
  }

  step(epoch?: number): void {
    if (epoch === undefined) {
      this.lastEpoch += 1;
    } else {
      this.lastEpoch = epoch;
    }
    const values = this.getLr();
    this.optimizer.paramGroups.forEach((group, idx) => {
      group.lr = values[idx]!;
    });
    this._lastLr = [...values];
  }

  stateDict(): { lastEpoch: number; baseLrs: number[]; _lastLr: number[] } {
    return {
      lastEpoch: this.lastEpoch,
      baseLrs: [...this.baseLrs],
      _lastLr: [...this._lastLr],
    };
  }

  loadStateDict(state: { lastEpoch: number; baseLrs: number[]; _lastLr: number[] }): void {
    this.lastEpoch = state.lastEpoch;
    this._lastLr = [...state._lastLr];
  }
}

export class StepLR extends LRScheduler {
  readonly stepSize: number;
  readonly gamma: number;

  constructor(optimizer: Optimizer<any>, stepSize: number, gamma = 0.1, lastEpoch = -1) {
    super(optimizer, lastEpoch);
    this.stepSize = stepSize;
    this.gamma = gamma;
  }

  getLr(): number[] {
    if (this.lastEpoch === 0 || this.lastEpoch % this.stepSize !== 0) {
      return this.optimizer.paramGroups.map((g) => g.lr as number);
    }
    return this.optimizer.paramGroups.map((g) => (g.lr as number) * this.gamma);
  }
}

export class MultiStepLR extends LRScheduler {
  readonly milestones: Set<number>;
  readonly gamma: number;

  constructor(optimizer: Optimizer<any>, milestones: number[], gamma = 0.1, lastEpoch = -1) {
    super(optimizer, lastEpoch);
    this.milestones = new Set(milestones);
    this.gamma = gamma;
  }

  getLr(): number[] {
    if (!this.milestones.has(this.lastEpoch)) {
      return this.optimizer.paramGroups.map((g) => g.lr as number);
    }
    return this.optimizer.paramGroups.map((g) => (g.lr as number) * this.gamma);
  }
}

export class ExponentialLR extends LRScheduler {
  readonly gamma: number;

  constructor(optimizer: Optimizer<any>, gamma: number, lastEpoch = -1) {
    super(optimizer, lastEpoch);
    this.gamma = gamma;
  }

  getLr(): number[] {
    if (this.lastEpoch === 0) return [...this.baseLrs];
    return this.optimizer.paramGroups.map((g) => (g.lr as number) * this.gamma);
  }
}

export class CosineAnnealingLR extends LRScheduler {
  readonly tMax: number;
  readonly etaMin: number;

  constructor(optimizer: Optimizer<any>, tMax: number, etaMin = 0, lastEpoch = -1) {
    super(optimizer, lastEpoch);
    this.tMax = tMax;
    this.etaMin = etaMin;
  }

  getLr(): number[] {
    if (this.lastEpoch === 0) return [...this.baseLrs];
    return this.baseLrs.map(
      (baseLr) =>
        this.etaMin +
        ((baseLr - this.etaMin) * (1 + Math.cos((Math.PI * this.lastEpoch) / this.tMax))) / 2
    );
  }
}

export class LinearLR extends LRScheduler {
  readonly startFactor: number;
  readonly endFactor: number;
  readonly totalIters: number;

  constructor(
    optimizer: Optimizer<any>,
    startFactor = 1 / 3,
    endFactor = 1.0,
    totalIters = 5,
    lastEpoch = -1
  ) {
    super(optimizer, lastEpoch);
    this.startFactor = startFactor;
    this.endFactor = endFactor;
    this.totalIters = totalIters;
    if (lastEpoch === -1) {
      this.optimizer.paramGroups.forEach((g, idx) => {
        g.lr = this.baseLrs[idx]! * startFactor;
      });
      this._lastLr = this.baseLrs.map((lr) => lr * startFactor);
    }
  }

  getLr(): number[] {
    if (this.lastEpoch === 0) {
      return this.baseLrs.map((lr) => lr * this.startFactor);
    }
    if (this.lastEpoch >= this.totalIters) {
      return this.baseLrs.map((lr) => lr * this.endFactor);
    }
    const factor =
      this.startFactor + ((this.endFactor - this.startFactor) * this.lastEpoch) / this.totalIters;
    return this.baseLrs.map((lr) => lr * factor);
  }
}

export class OneCycleLR extends LRScheduler {
  readonly maxLrs: number[];
  readonly totalSteps: number;
  readonly pctStart: number;
  readonly divFactor: number;
  readonly finalDivFactor: number;

  constructor(
    optimizer: Optimizer<any>,
    maxLr: number | number[],
    totalSteps: number,
    options: {
      pctStart?: number;
      divFactor?: number;
      finalDivFactor?: number;
      lastEpoch?: number;
    } = {}
  ) {
    super(optimizer, options.lastEpoch ?? -1);
    this.totalSteps = totalSteps;
    this.pctStart = options.pctStart ?? 0.3;
    this.divFactor = options.divFactor ?? 25.0;
    this.finalDivFactor = options.finalDivFactor ?? 1e4;
    this.maxLrs = Array.isArray(maxLr) ? maxLr : optimizer.paramGroups.map(() => maxLr);
    this.optimizer.paramGroups.forEach((g, i) => {
      g.lr = this.maxLrs[i]! / this.divFactor;
    });
    this._lastLr = this.maxLrs.map((m) => m / this.divFactor);
  }

  getLr(): number[] {
    const step = Math.min(this.lastEpoch, this.totalSteps);
    const upSteps = Math.max(1, Math.floor(this.totalSteps * this.pctStart));
    const downSteps = Math.max(1, this.totalSteps - upSteps);

    return this.maxLrs.map((maxLr) => {
      const initLr = maxLr / this.divFactor;
      const minLr = initLr / this.finalDivFactor;
      if (step <= upSteps) {
        const pct = step / upSteps;
        return initLr + ((maxLr - initLr) * (1 - Math.cos(Math.PI * pct))) / 2;
      }
      const pct = (step - upSteps) / downSteps;
      return minLr + ((maxLr - minLr) * (1 + Math.cos(Math.PI * pct))) / 2;
    });
  }
}

export class ReduceLROnPlateau {
  readonly optimizer: Optimizer<any>;
  readonly mode: 'min' | 'max';
  readonly factor: number;
  readonly patience: number;
  readonly threshold: number;
  readonly minLr: number;
  best: number;
  numBadEpochs = 0;

  constructor(
    optimizer: Optimizer<any>,
    options: {
      mode?: 'min' | 'max';
      factor?: number;
      patience?: number;
      threshold?: number;
      minLr?: number;
    } = {}
  ) {
    this.optimizer = optimizer;
    this.mode = options.mode ?? 'min';
    this.factor = options.factor ?? 0.1;
    this.patience = options.patience ?? 10;
    this.threshold = options.threshold ?? 1e-4;
    this.minLr = options.minLr ?? 0;
    this.best = this.mode === 'min' ? Infinity : -Infinity;
  }

  step(metric: number): void {
    const isBetter =
      this.mode === 'min'
        ? metric < this.best * (1 - this.threshold)
        : metric > this.best * (1 + this.threshold);

    if (isBetter) {
      this.best = metric;
      this.numBadEpochs = 0;
    } else {
      this.numBadEpochs += 1;
      if (this.numBadEpochs > this.patience) {
        for (const g of this.optimizer.paramGroups) {
          const oldLr = g.lr as number;
          g.lr = Math.max(oldLr * this.factor, this.minLr);
        }
        this.numBadEpochs = 0;
      }
    }
  }
}
