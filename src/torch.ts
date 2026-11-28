import { enableGrad, isGradEnabled, noGrad, setGradEnabled, tidy } from './autograd.js';
import * as fft from './fft.js';
import * as jit from './jit.js';
import * as linalg from './linalg.js';
import { getNative } from './native.js';
import * as nn from './nn/index.js';
import * as optim from './optim/index.js';
import { Tensor, type ScalarOrTensor } from './tensor.js';
import type { DType, NativeTensor, TensorData, TensorOptions } from './types.js';
import * as data from './utils/data/index.js';

function unwrapScalarOrTensor(v: ScalarOrTensor): NativeTensor | number {
  return v instanceof Tensor ? v._raw : v;
}

export function tensor(dataInput: TensorData, options?: TensorOptions): Tensor {
  return new Tensor(getNative().tensor(dataInput, options));
}

export function zeros(shape: number[], options?: TensorOptions): Tensor {
  return new Tensor(getNative().zeros(shape, options));
}

export function ones(shape: number[], options?: TensorOptions): Tensor {
  return new Tensor(getNative().ones(shape, options));
}

export function empty(shape: number[], options?: TensorOptions): Tensor {
  return new Tensor(getNative().empty(shape, options));
}

export function full(shape: number[], fillValue: number, options?: TensorOptions): Tensor {
  return new Tensor(getNative().full(shape, fillValue, options));
}

export function arange(start: number, end?: number, step = 1, options?: TensorOptions): Tensor {
  if (end === undefined) {
    return new Tensor(getNative().arange(0, start, step, options));
  }
  return new Tensor(getNative().arange(start, end, step, options));
}

export function linspace(
  start: number,
  end: number,
  steps: number,
  options?: TensorOptions
): Tensor {
  return new Tensor(getNative().linspace(start, end, steps, options));
}

export function eye(n: number, m?: number, options?: TensorOptions): Tensor {
  return new Tensor(getNative().eye(n, m, options));
}

export function rand(shape: number[], options?: TensorOptions): Tensor {
  return new Tensor(getNative().rand(shape, options));
}

export function randn(shape: number[], options?: TensorOptions): Tensor {
  return new Tensor(getNative().randn(shape, options));
}

export function randint(
  low: number,
  high: number,
  shape: number[],
  options?: TensorOptions
): Tensor {
  return new Tensor(getNative().randint(low, high, shape, options));
}

export function zerosLike(t: Tensor): Tensor {
  return new Tensor(getNative().zerosLike(t._raw));
}

export function onesLike(t: Tensor): Tensor {
  return new Tensor(getNative().onesLike(t._raw));
}

export function randnLike(t: Tensor): Tensor {
  return new Tensor(getNative().randnLike(t._raw));
}

export function cat(tensors: Tensor[], dim = 0): Tensor {
  return new Tensor(
    getNative().cat(
      tensors.map((t) => t._raw),
      dim
    )
  );
}

export function stack(tensors: Tensor[], dim = 0): Tensor {
  return new Tensor(
    getNative().stack(
      tensors.map((t) => t._raw),
      dim
    )
  );
}

export function where(condition: Tensor, x: Tensor, y: Tensor): Tensor {
  return new Tensor(getNative().where(condition._raw, x._raw, y._raw));
}

export function complex(real: Tensor, imag: Tensor): Tensor {
  return new Tensor(getNative().complex(real._raw, imag._raw));
}

export function add(a: Tensor, b: ScalarOrTensor, alpha = 1): Tensor {
  return new Tensor(getNative().add(a._raw, unwrapScalarOrTensor(b), alpha));
}

export function sub(a: Tensor, b: ScalarOrTensor, alpha = 1): Tensor {
  return new Tensor(getNative().sub(a._raw, unwrapScalarOrTensor(b), alpha));
}

export function mul(a: Tensor, b: ScalarOrTensor): Tensor {
  return new Tensor(getNative().mul(a._raw, unwrapScalarOrTensor(b)));
}

export function div(a: Tensor, b: ScalarOrTensor): Tensor {
  return new Tensor(getNative().div(a._raw, unwrapScalarOrTensor(b)));
}

export function sin(t: Tensor): Tensor {
  return new Tensor(getNative().sin(t._raw));
}

export function cos(t: Tensor): Tensor {
  return new Tensor(getNative().cos(t._raw));
}

export function tan(t: Tensor): Tensor {
  return new Tensor(getNative().tan(t._raw));
}

export function tril(t: Tensor, diagonal = 0): Tensor {
  return new Tensor(getNative().tril(t._raw, diagonal));
}

export function triu(t: Tensor, diagonal = 0): Tensor {
  return new Tensor(getNative().triu(t._raw, diagonal));
}

export function diag(t: Tensor, diagonal = 0): Tensor {
  return new Tensor(getNative().diag(t._raw, diagonal));
}

export function topk(
  t: Tensor,
  k: number,
  dim = -1,
  largest = true,
  sorted = true
): { values: Tensor; indices: Tensor } {
  return t.topk(k, dim, largest, sorted);
}

export function sort(t: Tensor, dim = -1, descending = false): { values: Tensor; indices: Tensor } {
  return t.sort(dim, descending);
}

export function nonzero(t: Tensor): Tensor {
  return t.nonzero();
}

export function matmul(a: Tensor, b: Tensor): Tensor {
  return new Tensor(getNative().matmul(a._raw, b._raw));
}

export function mm(a: Tensor, b: Tensor): Tensor {
  return new Tensor(getNative().mm(a._raw, b._raw));
}

export function bmm(a: Tensor, b: Tensor): Tensor {
  return new Tensor(getNative().bmm(a._raw, b._raw));
}

export function dot(a: Tensor, b: Tensor): Tensor {
  return new Tensor(getNative().dot(a._raw, b._raw));
}

export function sum(t: Tensor, dim?: number | number[] | null, keepdim = false): Tensor {
  return new Tensor(getNative().sum(t._raw, dim, keepdim));
}

export function mean(t: Tensor, dim?: number | number[] | null, keepdim = false): Tensor {
  return new Tensor(getNative().mean(t._raw, dim, keepdim));
}

export function argmax(t: Tensor, dim?: number | null, keepdim = false): Tensor {
  return new Tensor(getNative().argmax(t._raw, dim, keepdim));
}

export function argmin(t: Tensor, dim?: number | null, keepdim = false): Tensor {
  return new Tensor(getNative().argmin(t._raw, dim, keepdim));
}

export function manualSeed(seed: number): void {
  getNative().manualSeed(seed);
}

export function save(obj: Tensor | Record<string, Tensor>, filePath: string): void {
  if (obj instanceof Tensor) {
    getNative().save(obj._raw, filePath);
    return;
  }
  const rawDict: Record<string, NativeTensor> = {};
  for (const [k, v] of Object.entries(obj)) {
    rawDict[k] = v._raw;
  }
  getNative().save(rawDict, filePath);
}

export function load(filePath: string): Tensor | Record<string, Tensor> {
  const res = getNative().load(filePath);
  if (res && typeof (res as NativeTensor).shape === 'function') {
    return new Tensor(res as NativeTensor);
  }
  const out: Record<string, Tensor> = {};
  for (const [k, v] of Object.entries(res as Record<string, NativeTensor>)) {
    out[k] = new Tensor(v);
  }
  return out;
}

export const cuda = {
  isAvailable(): boolean {
    return getNative().cudaIsAvailable();
  },
  deviceCount(): number {
    return getNative().cudaDeviceCount();
  },
};

export const utils = {
  data,
};

// DType constants matching PyTorch
export const float32: DType = 'float32';
export const float: DType = 'float32';
export const float64: DType = 'float64';
export const double: DType = 'float64';
export const float16: DType = 'float16';
export const half: DType = 'float16';
export const bfloat16: DType = 'bfloat16';
export const int32: DType = 'int32';
export const int: DType = 'int32';
export const int64: DType = 'int64';
export const long: DType = 'int64';
export const int16: DType = 'int16';
export const int8: DType = 'int8';
export const uint8: DType = 'uint8';
export const bool: DType = 'bool';
export const complex64: DType = 'complex64';
export const complex128: DType = 'complex128';

export const torch = {
  Tensor,
  nn,
  optim,
  linalg,
  fft,
  jit,
  utils,
  tensor,
  zeros,
  ones,
  empty,
  full,
  arange,
  linspace,
  eye,
  rand,
  randn,
  randint,
  zerosLike,
  onesLike,
  randnLike,
  cat,
  stack,
  where,
  complex,
  add,
  sub,
  mul,
  div,
  sin,
  cos,
  tan,
  tril,
  triu,
  diag,
  topk,
  sort,
  nonzero,
  matmul,
  mm,
  bmm,
  dot,
  sum,
  mean,
  argmax,
  argmin,
  manualSeed,
  save,
  load,
  cuda,
  noGrad,
  enableGrad,
  isGradEnabled,
  setGradEnabled,
  tidy,
  float32,
  float,
  float64,
  double,
  float16,
  half,
  bfloat16,
  int32,
  int,
  int64,
  long,
  int16,
  int8,
  uint8,
  bool,
  complex64,
  complex128,
};
