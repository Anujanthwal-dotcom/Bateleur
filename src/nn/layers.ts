import { getNative } from '../native.js';
import { Tensor } from '../tensor.js';
import type { TensorOptions } from '../types.js';
import * as F from './functional.js';
import {
  calculateFanInAndFanOut,
  kaimingUniform_,
  normal_,
  ones_,
  uniform_,
  xavierUniform_,
  zeros_,
} from './init.js';
import { Module } from './module.js';
import { Parameter } from './parameter.js';

function toTuple(val: number | number[], dims: number): number[] {
  if (typeof val === 'number') {
    return Array.from({ length: dims }, () => val);
  }
  if (val.length !== dims) {
    throw new RangeError(`Expected ${dims}-element array, got ${val.length}`);
  }
  return [...val];
}

export interface Linear {
  (input: Tensor): Tensor;
}

export class Linear extends Module {
  readonly inFeatures: number;
  readonly outFeatures: number;
  declare weight: Parameter;
  declare bias: Parameter | null;

  constructor(inFeatures: number, outFeatures: number, bias = true, options?: TensorOptions) {
    super();
    this.inFeatures = inFeatures;
    this.outFeatures = outFeatures;

    const opts: TensorOptions = { dtype: 'float32', ...options };
    const w = new Tensor(getNative().empty([outFeatures, inFeatures], opts));
    this.registerParameter('weight', new Parameter(w, true));

    if (bias) {
      const b = new Tensor(getNative().empty([outFeatures], opts));
      this.registerParameter('bias', new Parameter(b, true));
    } else {
      this.registerParameter('bias', null);
    }

    this.resetParameters();
  }

  resetParameters(): void {
    kaimingUniform_(this.weight, Math.sqrt(5));
    if (this.bias) {
      const [fanIn] = calculateFanInAndFanOut(this.weight);
      const bound = fanIn > 0 ? 1 / Math.sqrt(fanIn) : 0;
      uniform_(this.bias, -bound, bound);
    }
  }

  forward(input: Tensor): Tensor {
    return F.linear(input, this.weight, this.bias);
  }
}

abstract class ConvNd extends Module {
  readonly inChannels: number;
  readonly outChannels: number;
  readonly kernelSize: number[];
  readonly stride: number[];
  readonly padding: number[];
  readonly dilation: number[];
  readonly groups: number;
  declare weight: Parameter;
  declare bias: Parameter | null;

  constructor(
    dims: number,
    inChannels: number,
    outChannels: number,
    kernelSize: number | number[],
    stride: number | number[],
    padding: number | number[],
    dilation: number | number[],
    groups: number,
    bias: boolean,
    options?: TensorOptions
  ) {
    super();
    if (inChannels % groups !== 0 || outChannels % groups !== 0) {
      throw new RangeError('inChannels and outChannels must be divisible by groups');
    }
    this.inChannels = inChannels;
    this.outChannels = outChannels;
    this.kernelSize = toTuple(kernelSize, dims);
    this.stride = toTuple(stride, dims);
    this.padding = toTuple(padding, dims);
    this.dilation = toTuple(dilation, dims);
    this.groups = groups;

    const opts: TensorOptions = { dtype: 'float32', ...options };
    const w = new Tensor(
      getNative().empty([outChannels, inChannels / groups, ...this.kernelSize], opts)
    );
    this.registerParameter('weight', new Parameter(w, true));

    if (bias) {
      const b = new Tensor(getNative().empty([outChannels], opts));
      this.registerParameter('bias', new Parameter(b, true));
    } else {
      this.registerParameter('bias', null);
    }

    this.resetParameters();
  }

  resetParameters(): void {
    kaimingUniform_(this.weight, Math.sqrt(5));
    if (this.bias) {
      const [fanIn] = calculateFanInAndFanOut(this.weight);
      if (fanIn > 0) {
        const bound = 1 / Math.sqrt(fanIn);
        uniform_(this.bias, -bound, bound);
      }
    }
  }
}

export interface Conv1d {
  (input: Tensor): Tensor;
}

export class Conv1d extends ConvNd {
  constructor(
    inChannels: number,
    outChannels: number,
    kernelSize: number | [number],
    stride: number | [number] = 1,
    padding: number | [number] = 0,
    dilation: number | [number] = 1,
    groups = 1,
    bias = true,
    options?: TensorOptions
  ) {
    super(1, inChannels, outChannels, kernelSize, stride, padding, dilation, groups, bias, options);
  }

  forward(input: Tensor): Tensor {
    return F.conv1d(
      input,
      this.weight,
      this.bias,
      this.stride,
      this.padding,
      this.dilation,
      this.groups
    );
  }
}

export interface Conv2d {
  (input: Tensor): Tensor;
}

export class Conv2d extends ConvNd {
  constructor(
    inChannels: number,
    outChannels: number,
    kernelSize: number | [number, number],
    stride: number | [number, number] = 1,
    padding: number | [number, number] = 0,
    dilation: number | [number, number] = 1,
    groups = 1,
    bias = true,
    options?: TensorOptions
  ) {
    super(2, inChannels, outChannels, kernelSize, stride, padding, dilation, groups, bias, options);
  }

  forward(input: Tensor): Tensor {
    return F.conv2d(
      input,
      this.weight,
      this.bias,
      this.stride,
      this.padding,
      this.dilation,
      this.groups
    );
  }
}

export interface Conv3d {
  (input: Tensor): Tensor;
}

export class Conv3d extends ConvNd {
  constructor(
    inChannels: number,
    outChannels: number,
    kernelSize: number | [number, number, number],
    stride: number | [number, number, number] = 1,
    padding: number | [number, number, number] = 0,
    dilation: number | [number, number, number] = 1,
    groups = 1,
    bias = true,
    options?: TensorOptions
  ) {
    super(3, inChannels, outChannels, kernelSize, stride, padding, dilation, groups, bias, options);
  }

  forward(input: Tensor): Tensor {
    return F.conv3d(
      input,
      this.weight,
      this.bias,
      this.stride,
      this.padding,
      this.dilation,
      this.groups
    );
  }
}

export interface MaxPool1d {
  (input: Tensor): Tensor;
}

export class MaxPool1d extends Module {
  readonly kernelSize: number | number[];
  readonly stride: number | number[] | null;
  readonly padding: number | number[];
  readonly dilation: number | number[];
  readonly ceilMode: boolean;

  constructor(
    kernelSize: number | number[],
    stride: number | number[] | null = null,
    padding: number | number[] = 0,
    dilation: number | number[] = 1,
    ceilMode = false
  ) {
    super();
    this.kernelSize = kernelSize;
    this.stride = stride;
    this.padding = padding;
    this.dilation = dilation;
    this.ceilMode = ceilMode;
  }

  forward(input: Tensor): Tensor {
    return F.maxPool1d(
      input,
      this.kernelSize,
      this.stride,
      this.padding,
      this.dilation,
      this.ceilMode
    );
  }
}

export interface MaxPool2d {
  (input: Tensor): Tensor;
}

export class MaxPool2d extends Module {
  readonly kernelSize: number | number[];
  readonly stride: number | number[] | null;
  readonly padding: number | number[];
  readonly dilation: number | number[];
  readonly ceilMode: boolean;

  constructor(
    kernelSize: number | number[],
    stride: number | number[] | null = null,
    padding: number | number[] = 0,
    dilation: number | number[] = 1,
    ceilMode = false
  ) {
    super();
    this.kernelSize = kernelSize;
    this.stride = stride;
    this.padding = padding;
    this.dilation = dilation;
    this.ceilMode = ceilMode;
  }

  forward(input: Tensor): Tensor {
    return F.maxPool2d(
      input,
      this.kernelSize,
      this.stride,
      this.padding,
      this.dilation,
      this.ceilMode
    );
  }
}

export interface AvgPool1d {
  (input: Tensor): Tensor;
}

export class AvgPool1d extends Module {
  readonly kernelSize: number | number[];
  readonly stride: number | number[] | null;
  readonly padding: number | number[];
  readonly ceilMode: boolean;
  readonly countIncludePad: boolean;

  constructor(
    kernelSize: number | number[],
    stride: number | number[] | null = null,
    padding: number | number[] = 0,
    ceilMode = false,
    countIncludePad = true
  ) {
    super();
    this.kernelSize = kernelSize;
    this.stride = stride;
    this.padding = padding;
    this.ceilMode = ceilMode;
    this.countIncludePad = countIncludePad;
  }

  forward(input: Tensor): Tensor {
    return F.avgPool1d(
      input,
      this.kernelSize,
      this.stride,
      this.padding,
      this.ceilMode,
      this.countIncludePad
    );
  }
}

export interface AvgPool2d {
  (input: Tensor): Tensor;
}

export class AvgPool2d extends Module {
  readonly kernelSize: number | number[];
  readonly stride: number | number[] | null;
  readonly padding: number | number[];
  readonly ceilMode: boolean;
  readonly countIncludePad: boolean;

  constructor(
    kernelSize: number | number[],
    stride: number | number[] | null = null,
    padding: number | number[] = 0,
    ceilMode = false,
    countIncludePad = true
  ) {
    super();
    this.kernelSize = kernelSize;
    this.stride = stride;
    this.padding = padding;
    this.ceilMode = ceilMode;
    this.countIncludePad = countIncludePad;
  }

  forward(input: Tensor): Tensor {
    return F.avgPool2d(
      input,
      this.kernelSize,
      this.stride,
      this.padding,
      this.ceilMode,
      this.countIncludePad
    );
  }
}

export interface AdaptiveAvgPool2d {
  (input: Tensor): Tensor;
}

export class AdaptiveAvgPool2d extends Module {
  readonly outputSize: number | number[];
  constructor(outputSize: number | number[]) {
    super();
    this.outputSize = outputSize;
  }
  forward(input: Tensor): Tensor {
    return F.adaptiveAvgPool2d(input, this.outputSize);
  }
}

export interface AdaptiveMaxPool2d {
  (input: Tensor): Tensor;
}

export class AdaptiveMaxPool2d extends Module {
  readonly outputSize: number | number[];
  constructor(outputSize: number | number[]) {
    super();
    this.outputSize = outputSize;
  }
  forward(input: Tensor): Tensor {
    return F.adaptiveMaxPool2d(input, this.outputSize).values;
  }
}

export interface Flatten {
  (input: Tensor): Tensor;
}

export class Flatten extends Module {
  readonly startDim: number;
  readonly endDim: number;
  constructor(startDim = 1, endDim = -1) {
    super();
    this.startDim = startDim;
    this.endDim = endDim;
  }
  forward(input: Tensor): Tensor {
    return input.flatten(this.startDim, this.endDim);
  }
}

class BatchNormBase extends Module {
  readonly numFeatures: number;
  readonly eps: number;
  readonly momentum: number;
  readonly affine: boolean;
  readonly trackRunningStats: boolean;
  declare weight: Parameter | null;
  declare bias: Parameter | null;
  declare runningMean: Tensor | null;
  declare runningVar: Tensor | null;
  declare numBatchesTracked: Tensor | null;

  constructor(
    numFeatures: number,
    eps = 1e-5,
    momentum = 0.1,
    affine = true,
    trackRunningStats = true,
    options?: TensorOptions
  ) {
    super();
    this.numFeatures = numFeatures;
    this.eps = eps;
    this.momentum = momentum;
    this.affine = affine;
    this.trackRunningStats = trackRunningStats;

    const opts: TensorOptions = { dtype: 'float32', ...options };
    if (affine) {
      this.registerParameter(
        'weight',
        new Parameter(new Tensor(getNative().empty([numFeatures], opts)), true)
      );
      this.registerParameter(
        'bias',
        new Parameter(new Tensor(getNative().empty([numFeatures], opts)), true)
      );
    } else {
      this.registerParameter('weight', null);
      this.registerParameter('bias', null);
    }

    if (trackRunningStats) {
      this.registerBuffer('runningMean', new Tensor(getNative().zeros([numFeatures], opts)));
      this.registerBuffer('runningVar', new Tensor(getNative().ones([numFeatures], opts)));
      this.registerBuffer(
        'numBatchesTracked',
        new Tensor(getNative().zeros([1], { ...opts, dtype: 'int64' }))
      );
    } else {
      this.registerBuffer('runningMean', null);
      this.registerBuffer('runningVar', null);
      this.registerBuffer('numBatchesTracked', null);
    }

    this.resetParameters();
  }

  resetParameters(): void {
    if (this.trackRunningStats) {
      zeros_(this.runningMean!);
      ones_(this.runningVar!);
      zeros_(this.numBatchesTracked!);
    }
    if (this.affine) {
      ones_(this.weight!);
      zeros_(this.bias!);
    }
  }

  forward(input: Tensor): Tensor {
    const expAvgFactor = this.momentum;
    if (this.training && this.trackRunningStats && this.numBatchesTracked) {
      this.numBatchesTracked.add_(1);
    }
    const useTraining = this.training || !this.trackRunningStats;
    return F.batchNorm(
      input,
      this.runningMean,
      this.runningVar,
      this.weight,
      this.bias,
      useTraining,
      expAvgFactor,
      this.eps
    );
  }
}

export interface BatchNorm1d {
  (input: Tensor): Tensor;
}
export class BatchNorm1d extends BatchNormBase {}

export interface BatchNorm2d {
  (input: Tensor): Tensor;
}
export class BatchNorm2d extends BatchNormBase {}

export interface GroupNorm {
  (input: Tensor): Tensor;
}

export class GroupNorm extends Module {
  readonly numGroups: number;
  readonly numChannels: number;
  readonly eps: number;
  readonly affine: boolean;
  declare weight: Parameter | null;
  declare bias: Parameter | null;

  constructor(
    numGroups: number,
    numChannels: number,
    eps = 1e-5,
    affine = true,
    options?: TensorOptions
  ) {
    super();
    if (numChannels % numGroups !== 0) {
      throw new RangeError('numChannels must be divisible by numGroups');
    }
    this.numGroups = numGroups;
    this.numChannels = numChannels;
    this.eps = eps;
    this.affine = affine;

    if (affine) {
      const opts: TensorOptions = { dtype: 'float32', ...options };
      this.registerParameter(
        'weight',
        new Parameter(new Tensor(getNative().ones([numChannels], opts)), true)
      );
      this.registerParameter(
        'bias',
        new Parameter(new Tensor(getNative().zeros([numChannels], opts)), true)
      );
    } else {
      this.registerParameter('weight', null);
      this.registerParameter('bias', null);
    }
  }

  forward(input: Tensor): Tensor {
    return F.groupNorm(input, this.numGroups, this.weight, this.bias, this.eps);
  }
}

export interface RMSNorm {
  (input: Tensor): Tensor;
}

export class RMSNorm extends Module {
  readonly normalizedShape: number[];
  readonly eps: number;
  readonly elementwiseAffine: boolean;
  declare weight: Parameter | null;

  constructor(
    normalizedShape: number | number[],
    eps = 1e-6,
    elementwiseAffine = true,
    options?: TensorOptions
  ) {
    super();
    this.normalizedShape = Array.isArray(normalizedShape) ? normalizedShape : [normalizedShape];
    this.eps = eps;
    this.elementwiseAffine = elementwiseAffine;

    if (elementwiseAffine) {
      const opts: TensorOptions = { dtype: 'float32', ...options };
      this.registerParameter(
        'weight',
        new Parameter(new Tensor(getNative().ones(this.normalizedShape, opts)), true)
      );
    } else {
      this.registerParameter('weight', null);
    }
  }

  forward(input: Tensor): Tensor {
    return F.rmsNorm(input, this.normalizedShape, this.weight, this.eps);
  }
}

export interface LSTMCell {
  (input: Tensor, hx?: [Tensor, Tensor]): [Tensor, Tensor];
}

export class LSTMCell extends Module {
  readonly inputSize: number;
  readonly hiddenSize: number;
  readonly hasBias: boolean;
  declare weightIh: Parameter;
  declare weightHh: Parameter;
  declare biasIh: Parameter | null;
  declare biasHh: Parameter | null;

  constructor(inputSize: number, hiddenSize: number, bias = true, options?: TensorOptions) {
    super();
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    this.hasBias = bias;
    const opts: TensorOptions = { dtype: 'float32', ...options };

    this.registerParameter(
      'weightIh',
      new Parameter(new Tensor(getNative().empty([4 * hiddenSize, inputSize], opts)), true)
    );
    this.registerParameter(
      'weightHh',
      new Parameter(new Tensor(getNative().empty([4 * hiddenSize, hiddenSize], opts)), true)
    );
    if (bias) {
      this.registerParameter(
        'biasIh',
        new Parameter(new Tensor(getNative().empty([4 * hiddenSize], opts)), true)
      );
      this.registerParameter(
        'biasHh',
        new Parameter(new Tensor(getNative().empty([4 * hiddenSize], opts)), true)
      );
    } else {
      this.registerParameter('biasIh', null);
      this.registerParameter('biasHh', null);
    }
    this.resetParameters();
  }

  resetParameters(): void {
    const stdv = 1 / Math.sqrt(this.hiddenSize);
    for (const p of this.parameters()) {
      uniform_(p, -stdv, stdv);
    }
  }

  forward(input: Tensor, hx?: [Tensor, Tensor]): [Tensor, Tensor] {
    const batch = input.shape[0]!;
    const h0 = hx
      ? hx[0]
      : new Tensor(
          getNative().zeros([batch, this.hiddenSize], { dtype: input.dtype, device: input.device })
        );
    const c0 = hx
      ? hx[1]
      : new Tensor(
          getNative().zeros([batch, this.hiddenSize], { dtype: input.dtype, device: input.device })
        );
    const [hn, cn] = getNative().lstmCell(
      input._raw,
      [h0._raw, c0._raw],
      this.weightIh._raw,
      this.weightHh._raw,
      this.biasIh?._raw ?? null,
      this.biasHh?._raw ?? null
    );
    return [new Tensor(hn), new Tensor(cn)];
  }
}

export interface GRUCell {
  (input: Tensor, hx?: Tensor): Tensor;
}

export class GRUCell extends Module {
  readonly inputSize: number;
  readonly hiddenSize: number;
  readonly hasBias: boolean;
  declare weightIh: Parameter;
  declare weightHh: Parameter;
  declare biasIh: Parameter | null;
  declare biasHh: Parameter | null;

  constructor(inputSize: number, hiddenSize: number, bias = true, options?: TensorOptions) {
    super();
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    this.hasBias = bias;
    const opts: TensorOptions = { dtype: 'float32', ...options };

    this.registerParameter(
      'weightIh',
      new Parameter(new Tensor(getNative().empty([3 * hiddenSize, inputSize], opts)), true)
    );
    this.registerParameter(
      'weightHh',
      new Parameter(new Tensor(getNative().empty([3 * hiddenSize, hiddenSize], opts)), true)
    );
    if (bias) {
      this.registerParameter(
        'biasIh',
        new Parameter(new Tensor(getNative().empty([3 * hiddenSize], opts)), true)
      );
      this.registerParameter(
        'biasHh',
        new Parameter(new Tensor(getNative().empty([3 * hiddenSize], opts)), true)
      );
    } else {
      this.registerParameter('biasIh', null);
      this.registerParameter('biasHh', null);
    }
    this.resetParameters();
  }

  resetParameters(): void {
    const stdv = 1 / Math.sqrt(this.hiddenSize);
    for (const p of this.parameters()) {
      uniform_(p, -stdv, stdv);
    }
  }

  forward(input: Tensor, hx?: Tensor): Tensor {
    const batch = input.shape[0]!;
    const h0 =
      hx ??
      new Tensor(
        getNative().zeros([batch, this.hiddenSize], { dtype: input.dtype, device: input.device })
      );
    return new Tensor(
      getNative().gruCell(
        input._raw,
        h0._raw,
        this.weightIh._raw,
        this.weightHh._raw,
        this.biasIh?._raw ?? null,
        this.biasHh?._raw ?? null
      )
    );
  }
}

export interface RNNOptions extends TensorOptions {
  numLayers?: number;
  bias?: boolean;
  batchFirst?: boolean;
  dropout?: number;
  bidirectional?: boolean;
}

class RNNBase extends Module {
  readonly inputSize: number;
  readonly hiddenSize: number;
  readonly numLayers: number;
  readonly hasBias: boolean;
  readonly batchFirst: boolean;
  readonly dropout: number;
  readonly bidirectional: boolean;
  protected readonly _flatWeightsNames: string[] = [];

  constructor(
    mode: 'LSTM' | 'GRU',
    inputSize: number,
    hiddenSize: number,
    options: RNNOptions = {}
  ) {
    super();
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    this.numLayers = options.numLayers ?? 1;
    this.hasBias = options.bias ?? true;
    this.batchFirst = options.batchFirst ?? false;
    this.dropout = options.dropout ?? 0;
    this.bidirectional = options.bidirectional ?? false;

    const gateSize = mode === 'LSTM' ? 4 * hiddenSize : 3 * hiddenSize;
    const numDirections = this.bidirectional ? 2 : 1;
    const tensorOpts: TensorOptions = {
      dtype: options.dtype ?? 'float32',
      device: options.device,
    };

    for (let layer = 0; layer < this.numLayers; layer++) {
      for (let dir = 0; dir < numDirections; dir++) {
        const layerInputSize = layer === 0 ? inputSize : hiddenSize * numDirections;
        const suffix = dir === 1 ? '_reverse' : '';
        const wIhName = `weight_ih_l${layer}${suffix}`;
        const wHhName = `weight_hh_l${layer}${suffix}`;

        this.registerParameter(
          wIhName,
          new Parameter(new Tensor(getNative().empty([gateSize, layerInputSize], tensorOpts)), true)
        );
        this.registerParameter(
          wHhName,
          new Parameter(new Tensor(getNative().empty([gateSize, hiddenSize], tensorOpts)), true)
        );
        this._flatWeightsNames.push(wIhName, wHhName);

        if (this.hasBias) {
          const bIhName = `bias_ih_l${layer}${suffix}`;
          const bHhName = `bias_hh_l${layer}${suffix}`;
          this.registerParameter(
            bIhName,
            new Parameter(new Tensor(getNative().empty([gateSize], tensorOpts)), true)
          );
          this.registerParameter(
            bHhName,
            new Parameter(new Tensor(getNative().empty([gateSize], tensorOpts)), true)
          );
          this._flatWeightsNames.push(bIhName, bHhName);
        }
      }
    }

    this.resetParameters();
  }

  resetParameters(): void {
    const stdv = 1 / Math.sqrt(this.hiddenSize);
    for (const p of this.parameters()) {
      uniform_(p, -stdv, stdv);
    }
  }

  protected getFlatWeights(): Tensor[] {
    return this._flatWeightsNames.map((n) => this._parameters.get(n)!);
  }

  forward(..._args: any[]): any {
    throw new Error('RNNBase subclass must implement forward()');
  }
}

export interface LSTM {
  (input: Tensor, hx?: [Tensor, Tensor]): [Tensor, [Tensor, Tensor]];
}

export class LSTM extends RNNBase {
  constructor(inputSize: number, hiddenSize: number, options: RNNOptions = {}) {
    super('LSTM', inputSize, hiddenSize, options);
  }

  forward(input: Tensor, hx?: [Tensor, Tensor]): [Tensor, [Tensor, Tensor]] {
    const isBatched = input.ndim === 3;
    const batchSize = isBatched ? (this.batchFirst ? input.shape[0]! : input.shape[1]!) : 1;
    const numDirections = this.bidirectional ? 2 : 1;
    const hxShape = [this.numLayers * numDirections, batchSize, this.hiddenSize];

    const h0 =
      hx?.[0] ??
      new Tensor(getNative().zeros(hxShape, { dtype: input.dtype, device: input.device }));
    const c0 =
      hx?.[1] ??
      new Tensor(getNative().zeros(hxShape, { dtype: input.dtype, device: input.device }));

    const res = getNative().lstm(
      input._raw,
      [h0._raw, c0._raw],
      this.getFlatWeights().map((w) => w._raw),
      this.hasBias,
      this.numLayers,
      this.dropout,
      this.training,
      this.bidirectional,
      this.batchFirst
    );
    return [new Tensor(res.output), [new Tensor(res.hn), new Tensor(res.cn)]];
  }
}

export interface GRU {
  (input: Tensor, hx?: Tensor): [Tensor, Tensor];
}

export class GRU extends RNNBase {
  constructor(inputSize: number, hiddenSize: number, options: RNNOptions = {}) {
    super('GRU', inputSize, hiddenSize, options);
  }

  forward(input: Tensor, hx?: Tensor): [Tensor, Tensor] {
    const isBatched = input.ndim === 3;
    const batchSize = isBatched ? (this.batchFirst ? input.shape[0]! : input.shape[1]!) : 1;
    const numDirections = this.bidirectional ? 2 : 1;
    const hxShape = [this.numLayers * numDirections, batchSize, this.hiddenSize];

    const h0 =
      hx ?? new Tensor(getNative().zeros(hxShape, { dtype: input.dtype, device: input.device }));

    const res = getNative().gru(
      input._raw,
      h0._raw,
      this.getFlatWeights().map((w) => w._raw),
      this.hasBias,
      this.numLayers,
      this.dropout,
      this.training,
      this.bidirectional,
      this.batchFirst
    );
    return [new Tensor(res.output), new Tensor(res.hn)];
  }
}

export interface MultiheadAttentionOptions extends TensorOptions {
  dropout?: number;
  bias?: boolean;
  batchFirst?: boolean;
}

export interface MultiheadAttention {
  (
    query: Tensor,
    key: Tensor,
    value: Tensor,
    options?: {
      attnMask?: Tensor | null;
      needWeights?: boolean;
      isCausal?: boolean;
    }
  ): [Tensor, Tensor | null];
}

export class MultiheadAttention extends Module {
  readonly embedDim: number;
  readonly numHeads: number;
  readonly headDim: number;
  readonly dropout: number;
  readonly batchFirst: boolean;
  declare inProjWeight: Parameter;
  declare inProjBias: Parameter | null;
  declare outProj: Linear;

  constructor(embedDim: number, numHeads: number, options: MultiheadAttentionOptions = {}) {
    super();
    if (embedDim % numHeads !== 0) {
      throw new RangeError(`embedDim (${embedDim}) must be divisible by numHeads (${numHeads})`);
    }
    this.embedDim = embedDim;
    this.numHeads = numHeads;
    this.headDim = embedDim / numHeads;
    this.dropout = options.dropout ?? 0.0;
    this.batchFirst = options.batchFirst ?? false;

    const useBias = options.bias ?? true;
    const tensorOpts: TensorOptions = {
      dtype: options.dtype ?? 'float32',
      device: options.device,
    };

    this.registerParameter(
      'inProjWeight',
      new Parameter(new Tensor(getNative().empty([3 * embedDim, embedDim], tensorOpts)), true)
    );
    if (useBias) {
      this.registerParameter(
        'inProjBias',
        new Parameter(new Tensor(getNative().zeros([3 * embedDim], tensorOpts)), true)
      );
    } else {
      this.registerParameter('inProjBias', null);
    }

    this.outProj = new Linear(embedDim, embedDim, useBias, tensorOpts);
    this.resetParameters();
  }

  resetParameters(): void {
    xavierUniform_(this.inProjWeight);
    if (this.inProjBias) zeros_(this.inProjBias);
    if (this.outProj.bias) zeros_(this.outProj.bias);
  }

  forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    options: {
      attnMask?: Tensor | null;
      needWeights?: boolean;
      isCausal?: boolean;
    } = {}
  ): [Tensor, Tensor | null] {
    const isBatched = query.ndim === 3;
    const qIn = isBatched ? (this.batchFirst ? query : query.transpose(0, 1)) : query.unsqueeze(0);
    const kIn = isBatched ? (this.batchFirst ? key : key.transpose(0, 1)) : key.unsqueeze(0);
    const vIn = isBatched ? (this.batchFirst ? value : value.transpose(0, 1)) : value.unsqueeze(0);

    const [bsz, tgtLen] = [qIn.shape[0]!, qIn.shape[1]!];
    const srcLen = kIn.shape[1]!;

    const [wQ, wK, wV] = this.inProjWeight.chunk(3, 0);
    const [bQ, bK, bV] = this.inProjBias ? this.inProjBias.chunk(3, 0) : [null, null, null];

    const q = F.linear(qIn, wQ!, bQ)
      .reshape(bsz, tgtLen, this.numHeads, this.headDim)
      .transpose(1, 2);
    const k = F.linear(kIn, wK!, bK)
      .reshape(bsz, srcLen, this.numHeads, this.headDim)
      .transpose(1, 2);
    const v = F.linear(vIn, wV!, bV)
      .reshape(bsz, srcLen, this.numHeads, this.headDim)
      .transpose(1, 2);

    const dropP = this.training ? this.dropout : 0.0;
    const needWeights = options.needWeights ?? false;

    let attnOut: Tensor;
    let attnWeights: Tensor | null = null;

    if (!needWeights) {
      attnOut = F.scaledDotProductAttention(
        q,
        k,
        v,
        options.attnMask ?? null,
        dropP,
        options.isCausal ?? false
      );
    } else {
      const scale = 1 / Math.sqrt(this.headDim);
      let scores = q.matmul(k.transpose(-2, -1)).mul(scale);
      if (options.isCausal) {
        const causal = new Tensor(
          getNative().ones([tgtLen, srcLen], { dtype: 'bool', device: q.device })
        );
        const mask = causal.tril().logicalNot();
        scores = scores.maskedFill(mask, -Infinity);
      }
      if (options.attnMask) {
        scores = scores.add(options.attnMask);
      }
      const weights = F.softmax(scores, -1);
      const dropped = dropP > 0 ? F.dropout(weights, dropP, this.training) : weights;
      attnOut = dropped.matmul(v);
      attnWeights = weights.mean(1);
    }

    const merged = attnOut.transpose(1, 2).contiguous().reshape(bsz, tgtLen, this.embedDim);
    let output = this.outProj(merged);
    if (!isBatched) {
      output = output.squeeze(0);
    } else if (!this.batchFirst) {
      output = output.transpose(0, 1);
    }
    return [output, attnWeights];
  }
}

export interface TransformerEncoderLayerOptions extends TensorOptions {
  dimFeedforward?: number;
  dropout?: number;
  activation?: 'relu' | 'gelu';
  layerNormEps?: number;
  batchFirst?: boolean;
  normFirst?: boolean;
}

export interface TransformerEncoderLayer {
  (src: Tensor, options?: { srcMask?: Tensor | null; isCausal?: boolean }): Tensor;
}

export class TransformerEncoderLayer extends Module {
  readonly activation: 'relu' | 'gelu';
  readonly normFirst: boolean;
  declare selfAttn: MultiheadAttention;
  declare linear1: Linear;
  declare linear2: Linear;
  declare norm1: LayerNorm;
  declare norm2: LayerNorm;
  declare dropout: Dropout;
  declare dropout1: Dropout;
  declare dropout2: Dropout;

  constructor(dModel: number, nhead: number, options: TransformerEncoderLayerOptions = {}) {
    super();
    const dimFF = options.dimFeedforward ?? 2048;
    const drop = options.dropout ?? 0.1;
    const eps = options.layerNormEps ?? 1e-5;
    const batchFirst = options.batchFirst ?? false;
    this.activation = options.activation ?? 'relu';
    this.normFirst = options.normFirst ?? false;

    const tensorOpts: TensorOptions = {
      dtype: options.dtype ?? 'float32',
      device: options.device,
    };

    this.selfAttn = new MultiheadAttention(dModel, nhead, {
      dropout: drop,
      batchFirst,
      ...tensorOpts,
    });
    this.linear1 = new Linear(dModel, dimFF, true, tensorOpts);
    this.dropout = new Dropout(drop);
    this.linear2 = new Linear(dimFF, dModel, true, tensorOpts);
    this.norm1 = new LayerNorm(dModel, eps, true, tensorOpts);
    this.norm2 = new LayerNorm(dModel, eps, true, tensorOpts);
    this.dropout1 = new Dropout(drop);
    this.dropout2 = new Dropout(drop);
  }

  private _saBlock(x: Tensor, srcMask?: Tensor | null, isCausal = false): Tensor {
    const [out] = this.selfAttn(x, x, x, { attnMask: srcMask ?? null, isCausal });
    return this.dropout1(out);
  }

  private _ffBlock(x: Tensor): Tensor {
    const h = this.linear1(x);
    const act = this.activation === 'gelu' ? F.gelu(h) : F.relu(h);
    return this.dropout2(this.linear2(this.dropout(act)));
  }

  forward(src: Tensor, options: { srcMask?: Tensor | null; isCausal?: boolean } = {}): Tensor {
    let x = src;
    if (this.normFirst) {
      x = x.add(this._saBlock(this.norm1(x), options.srcMask, options.isCausal));
      x = x.add(this._ffBlock(this.norm2(x)));
    } else {
      x = this.norm1(x.add(this._saBlock(x, options.srcMask, options.isCausal)));
      x = this.norm2(x.add(this._ffBlock(x)));
    }
    return x;
  }
}

export interface TransformerEncoder {
  (src: Tensor, options?: { mask?: Tensor | null; isCausal?: boolean }): Tensor;
}

export class TransformerEncoder extends Module {
  readonly numLayers: number;
  declare layers: ModuleList;
  declare norm: LayerNorm | null;

  constructor(
    encoderLayerFactory: () => TransformerEncoderLayer,
    numLayers: number,
    norm: LayerNorm | null = null
  ) {
    super();
    this.numLayers = numLayers;
    const mods: TransformerEncoderLayer[] = [];
    for (let i = 0; i < numLayers; i++) {
      mods.push(encoderLayerFactory());
    }
    this.layers = new ModuleList(mods);
    if (norm) {
      this.addModule('norm', norm);
    } else {
      this.norm = null;
    }
  }

  forward(src: Tensor, options: { mask?: Tensor | null; isCausal?: boolean } = {}): Tensor {
    let out = src;
    for (const layer of this.layers) {
      out = (layer as TransformerEncoderLayer)(out, {
        srcMask: options.mask,
        isCausal: options.isCausal,
      });
    }
    if (this.norm) {
      out = this.norm(out);
    }
    return out;
  }
}

export interface Sequential {
  (input: Tensor): Tensor;
}

export class Sequential extends Module {
  private readonly _ordered: Module[] = [];

  constructor(...modules: Module[]) {
    super();
    modules.forEach((mod, idx) => {
      this._ordered.push(mod);
      this.addModule(String(idx), mod);
    });
  }

  append(module: Module): this {
    const idx = this._ordered.length;
    this._ordered.push(module);
    this.addModule(String(idx), module);
    return this;
  }

  get length(): number {
    return this._ordered.length;
  }

  at(index: number): Module | undefined {
    return this._ordered.at(index);
  }

  forward(input: Tensor): Tensor {
    let x = input;
    for (const mod of this._ordered) {
      x = mod(x) as Tensor;
    }
    return x;
  }
}

export class ModuleList extends Module implements Iterable<Module> {
  private readonly _list: Module[] = [];

  constructor(modules: Module[] = []) {
    super();
    for (const m of modules) {
      this.append(m);
    }
  }

  append(module: Module): this {
    const idx = this._list.length;
    this._list.push(module);
    this.addModule(String(idx), module);
    return this;
  }

  extend(modules: Iterable<Module>): this {
    for (const m of modules) {
      this.append(m);
    }
    return this;
  }

  get length(): number {
    return this._list.length;
  }

  at(index: number): Module | undefined {
    return this._list.at(index);
  }

  [Symbol.iterator](): Iterator<Module> {
    return this._list[Symbol.iterator]();
  }

  forward(): never {
    throw new Error('ModuleList has no forward() method; iterate over it inside your Module');
  }
}

export interface Embedding {
  (input: Tensor): Tensor;
}

export class Embedding extends Module {
  readonly numEmbeddings: number;
  readonly embeddingDim: number;
  readonly paddingIdx: number;
  declare weight: Parameter;

  constructor(
    numEmbeddings: number,
    embeddingDim: number,
    paddingIdx = -1,
    options?: TensorOptions
  ) {
    super();
    this.numEmbeddings = numEmbeddings;
    this.embeddingDim = embeddingDim;
    this.paddingIdx = paddingIdx;
    const w = new Tensor(
      getNative().empty([numEmbeddings, embeddingDim], { dtype: 'float32', ...options })
    );
    this.registerParameter('weight', new Parameter(w, true));
    this.resetParameters();
  }

  resetParameters(): void {
    normal_(this.weight, 0, 1);
    if (this.paddingIdx >= 0 && this.paddingIdx < this.numEmbeddings) {
      zeros_(this.weight.select(0, this.paddingIdx));
    }
  }

  forward(input: Tensor): Tensor {
    return F.embedding(input, this.weight, this.paddingIdx);
  }
}

export interface LayerNorm {
  (input: Tensor): Tensor;
}

export class LayerNorm extends Module {
  readonly normalizedShape: number[];
  readonly eps: number;
  readonly elementwiseAffine: boolean;
  declare weight: Parameter | null;
  declare bias: Parameter | null;

  constructor(
    normalizedShape: number | number[],
    eps = 1e-5,
    elementwiseAffine = true,
    options?: TensorOptions
  ) {
    super();
    this.normalizedShape = Array.isArray(normalizedShape) ? normalizedShape : [normalizedShape];
    this.eps = eps;
    this.elementwiseAffine = elementwiseAffine;

    if (elementwiseAffine) {
      const opts: TensorOptions = { dtype: 'float32', ...options };
      const w = new Tensor(getNative().empty(this.normalizedShape, opts));
      const b = new Tensor(getNative().empty(this.normalizedShape, opts));
      this.registerParameter('weight', new Parameter(w, true));
      this.registerParameter('bias', new Parameter(b, true));
      this.resetParameters();
    } else {
      this.registerParameter('weight', null);
      this.registerParameter('bias', null);
    }
  }

  resetParameters(): void {
    if (this.weight) ones_(this.weight);
    if (this.bias) zeros_(this.bias);
  }

  forward(input: Tensor): Tensor {
    return F.layerNorm(input, this.normalizedShape, this.weight, this.bias, this.eps);
  }
}

export interface Dropout {
  (input: Tensor): Tensor;
}

export class Dropout extends Module {
  readonly p: number;

  constructor(p = 0.5) {
    super();
    if (p < 0 || p > 1) {
      throw new RangeError(`Dropout probability must be in [0, 1], got ${p}`);
    }
    this.p = p;
  }

  forward(input: Tensor): Tensor {
    return F.dropout(input, this.p, this.training);
  }
}

export interface ReLU {
  (input: Tensor): Tensor;
}
export class ReLU extends Module {
  forward(input: Tensor): Tensor {
    return F.relu(input);
  }
}

export interface LeakyReLU {
  (input: Tensor): Tensor;
}
export class LeakyReLU extends Module {
  readonly negativeSlope: number;
  constructor(negativeSlope = 0.01) {
    super();
    this.negativeSlope = negativeSlope;
  }
  forward(input: Tensor): Tensor {
    return F.leakyRelu(input, this.negativeSlope);
  }
}

export interface GELU {
  (input: Tensor): Tensor;
}
export class GELU extends Module {
  readonly approximate: 'none' | 'tanh';
  constructor(approximate: 'none' | 'tanh' = 'none') {
    super();
    this.approximate = approximate;
  }
  forward(input: Tensor): Tensor {
    return F.gelu(input, this.approximate);
  }
}

export interface SiLU {
  (input: Tensor): Tensor;
}
export class SiLU extends Module {
  forward(input: Tensor): Tensor {
    return F.silu(input);
  }
}

export interface Sigmoid {
  (input: Tensor): Tensor;
}
export class Sigmoid extends Module {
  forward(input: Tensor): Tensor {
    return F.sigmoid(input);
  }
}

export interface Tanh {
  (input: Tensor): Tensor;
}
export class Tanh extends Module {
  forward(input: Tensor): Tensor {
    return F.tanh(input);
  }
}

export interface Softmax {
  (input: Tensor): Tensor;
}
export class Softmax extends Module {
  readonly dim: number;
  constructor(dim: number) {
    super();
    this.dim = dim;
  }
  forward(input: Tensor): Tensor {
    return F.softmax(input, this.dim);
  }
}

export interface LogSoftmax {
  (input: Tensor): Tensor;
}
export class LogSoftmax extends Module {
  readonly dim: number;
  constructor(dim: number) {
    super();
    this.dim = dim;
  }
  forward(input: Tensor): Tensor {
    return F.logSoftmax(input, this.dim);
  }
}
