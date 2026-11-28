import { inspect } from 'node:util';
import { trackTensorInTidy } from './autograd.js';
import { getNative } from './native.js';
import type { DType, DeviceType, NativeIndexSpec, NativeTensor, TypedArray } from './types.js';

export type ScalarOrTensor = Tensor | number;

export type TensorIndex =
  | number
  | boolean
  | null
  | undefined
  | '...'
  | 'ellipsis'
  | 'none'
  | 'None'
  | ':'
  | { start?: number | null; end?: number | null; step?: number | null }
  | Tensor;

function unwrapArg(x: ScalarOrTensor): NativeTensor | number {
  return x instanceof Tensor ? x._raw : x;
}

function unwrapIndexSpecs(indices: TensorIndex[]): NativeIndexSpec[] {
  return indices.map((idx) => (idx instanceof Tensor ? idx._raw : idx));
}

function formatTensorData(data: unknown, depth = 0): string {
  if (!Array.isArray(data)) {
    if (typeof data === 'number') {
      return Number.isInteger(data) ? String(data) : data.toFixed(4);
    }
    if (data !== null && typeof data === 'object' && 're' in data && 'im' in data) {
      const c = data as { re: number; im: number };
      const sign = c.im >= 0 ? '+' : '-';
      return `${c.re.toFixed(4)}${sign}${Math.abs(c.im).toFixed(4)}j`;
    }
    return String(data);
  }
  const indent = ' '.repeat(depth + 1);
  const maxItems = 6;
  if (data.length > maxItems * 2) {
    const head = data.slice(0, maxItems).map((v) => formatTensorData(v, depth + 1));
    const tail = data.slice(-maxItems).map((v) => formatTensorData(v, depth + 1));
    const sep = Array.isArray(data[0]) ? `,\n${indent}` : ', ';
    return `[${[...head, '...', ...tail].join(sep)}]`;
  }
  const items = data.map((v) => formatTensorData(v, depth + 1));
  const sep = Array.isArray(data[0]) ? `,\n${indent}` : ', ';
  return `[${items.join(sep)}]`;
}

export class Tensor {
  /** @internal */
  readonly _raw: NativeTensor;

  constructor(raw: NativeTensor) {
    this._raw = raw;
    trackTensorInTidy(this);
  }

  static fromNative(raw: NativeTensor): Tensor {
    return new Tensor(raw);
  }

  get shape(): number[] {
    return this._raw.shape();
  }

  get ndim(): number {
    return this._raw.ndim();
  }

  get numel(): number {
    return this._raw.numel();
  }

  get dtype(): DType {
    return this._raw.dtype();
  }

  get device(): DeviceType {
    return this._raw.device();
  }

  get requiresGrad(): boolean {
    return this._raw.requiresGrad();
  }

  set requiresGrad(value: boolean) {
    this._raw.setRequiresGrad(value);
  }

  requiresGrad_(requiresGrad = true): this {
    this._raw.setRequiresGrad(requiresGrad);
    return this;
  }

  get isLeaf(): boolean {
    return this._raw.isLeaf();
  }

  get hasGradFn(): boolean {
    return this._raw.hasGradFn();
  }

  get grad(): Tensor | null {
    const g = this._raw.grad();
    return g ? new Tensor(g) : null;
  }

  get isDisposed(): boolean {
    return this._raw.isDisposed();
  }

  dispose(): void {
    this._raw.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }

  // --- Autograd & Lifecycle ---

  backward(gradient?: Tensor, retainGraph?: boolean, createGraph?: boolean): void {
    this._raw.backward(gradient?._raw, retainGraph, createGraph);
  }

  retainGrad(): void {
    this._raw.retainGrad();
  }

  zeroGrad(): void {
    this._raw.zeroGrad();
  }

  detach(): Tensor {
    return new Tensor(this._raw.detach());
  }

  clone(): Tensor {
    return new Tensor(this._raw.clone());
  }

  contiguous(): Tensor {
    return new Tensor(this._raw.contiguous());
  }

  to(target: DType | DeviceType | { dtype?: DType; device?: DeviceType }): Tensor {
    return new Tensor(this._raw.to(target));
  }

  cpu(): Tensor {
    return this.to('cpu');
  }

  cuda(index = 0): Tensor {
    return this.to(index === 0 ? 'cuda' : `cuda:${index}`);
  }

  float(): Tensor {
    return this.to('float32');
  }

  double(): Tensor {
    return this.to('float64');
  }

  int(): Tensor {
    return this.to('int32');
  }

  long(): Tensor {
    return this.to('int64');
  }

  bool(): Tensor {
    return this.to('bool');
  }

  // --- Data Extraction ---

  item(): number | boolean {
    return this._raw.item();
  }

  toTypedArray(): TypedArray {
    return this._raw.toTypedArray();
  }

  toArray(): unknown {
    return this._raw.toArray();
  }

  tolist(): unknown {
    return this.toArray();
  }

  // --- In-place Operations ---

  add_(other: ScalarOrTensor, alpha = 1): this {
    this._raw.add_(unwrapArg(other), alpha);
    return this;
  }

  sub_(other: ScalarOrTensor, alpha = 1): this {
    this._raw.sub_(unwrapArg(other), alpha);
    return this;
  }

  mul_(other: ScalarOrTensor): this {
    this._raw.mul_(unwrapArg(other));
    return this;
  }

  div_(other: ScalarOrTensor): this {
    this._raw.div_(unwrapArg(other));
    return this;
  }

  addcmul_(tensor1: Tensor, tensor2: Tensor, value = 1): this {
    this._raw.addcmul_(tensor1._raw, tensor2._raw, value);
    return this;
  }

  addcdiv_(tensor1: Tensor, tensor2: Tensor, value = 1): this {
    this._raw.addcdiv_(tensor1._raw, tensor2._raw, value);
    return this;
  }

  zero_(): this {
    this._raw.zero_();
    return this;
  }

  fill_(value: number | boolean): this {
    this._raw.fill_(value);
    return this;
  }

  copy_(src: Tensor, nonBlocking = false): this {
    this._raw.copy_(src._raw, nonBlocking);
    return this;
  }

  uniform_(low = 0, high = 1): this {
    this._raw.uniform_(low, high);
    return this;
  }

  normal_(mean = 0, std = 1): this {
    this._raw.normal_(mean, std);
    return this;
  }

  clamp_(min?: number | null, max?: number | null): this {
    this._raw.clamp_(min, max);
    return this;
  }

  // --- Math & Linalg ---

  add(other: ScalarOrTensor, alpha = 1): Tensor {
    return new Tensor(getNative().add(this._raw, unwrapArg(other), alpha));
  }

  sub(other: ScalarOrTensor, alpha = 1): Tensor {
    return new Tensor(getNative().sub(this._raw, unwrapArg(other), alpha));
  }

  mul(other: ScalarOrTensor): Tensor {
    return new Tensor(getNative().mul(this._raw, unwrapArg(other)));
  }

  div(other: ScalarOrTensor): Tensor {
    return new Tensor(getNative().div(this._raw, unwrapArg(other)));
  }

  pow(exponent: ScalarOrTensor): Tensor {
    return new Tensor(getNative().pow(this._raw, unwrapArg(exponent)));
  }

  neg(): Tensor {
    return new Tensor(getNative().neg(this._raw));
  }

  abs(): Tensor {
    return new Tensor(getNative().abs(this._raw));
  }

  exp(): Tensor {
    return new Tensor(getNative().exp(this._raw));
  }

  log(): Tensor {
    return new Tensor(getNative().log(this._raw));
  }

  sqrt(): Tensor {
    return new Tensor(getNative().sqrt(this._raw));
  }

  rsqrt(): Tensor {
    return new Tensor(getNative().rsqrt(this._raw));
  }

  sin(): Tensor {
    return new Tensor(getNative().sin(this._raw));
  }

  cos(): Tensor {
    return new Tensor(getNative().cos(this._raw));
  }

  tan(): Tensor {
    return new Tensor(getNative().tan(this._raw));
  }

  erf(): Tensor {
    return new Tensor(getNative().erf(this._raw));
  }

  floor(): Tensor {
    return new Tensor(getNative().floor(this._raw));
  }

  ceil(): Tensor {
    return new Tensor(getNative().ceil(this._raw));
  }

  round(): Tensor {
    return new Tensor(getNative().round(this._raw));
  }

  sign(): Tensor {
    return new Tensor(getNative().sign(this._raw));
  }

  isnan(): Tensor {
    return new Tensor(getNative().isnan(this._raw));
  }

  isinf(): Tensor {
    return new Tensor(getNative().isinf(this._raw));
  }

  isfinite(): Tensor {
    return new Tensor(getNative().isfinite(this._raw));
  }

  logicalAnd(other: Tensor): Tensor {
    return new Tensor(getNative().logicalAnd(this._raw, other._raw));
  }

  logicalOr(other: Tensor): Tensor {
    return new Tensor(getNative().logicalOr(this._raw, other._raw));
  }

  logicalNot(): Tensor {
    return new Tensor(getNative().logicalNot(this._raw));
  }

  cumsum(dim: number): Tensor {
    return new Tensor(getNative().cumsum(this._raw, dim));
  }

  cumprod(dim: number): Tensor {
    return new Tensor(getNative().cumprod(this._raw, dim));
  }

  all(dim?: number, keepdim = false): Tensor {
    return new Tensor(getNative().all(this._raw, dim, keepdim));
  }

  any(dim?: number, keepdim = false): Tensor {
    return new Tensor(getNative().any(this._raw, dim, keepdim));
  }

  tril(diagonal = 0): Tensor {
    return new Tensor(getNative().tril(this._raw, diagonal));
  }

  triu(diagonal = 0): Tensor {
    return new Tensor(getNative().triu(this._raw, diagonal));
  }

  diag(diagonal = 0): Tensor {
    return new Tensor(getNative().diag(this._raw, diagonal));
  }

  real(): Tensor {
    return new Tensor(getNative().real(this._raw));
  }

  imag(): Tensor {
    return new Tensor(getNative().imag(this._raw));
  }

  clamp(min?: number | null, max?: number | null): Tensor {
    return new Tensor(getNative().clamp(this._raw, min, max));
  }

  eq(other: ScalarOrTensor): Tensor {
    return new Tensor(getNative().eq(this._raw, unwrapArg(other)));
  }

  ne(other: ScalarOrTensor): Tensor {
    return new Tensor(getNative().ne(this._raw, unwrapArg(other)));
  }

  lt(other: ScalarOrTensor): Tensor {
    return new Tensor(getNative().lt(this._raw, unwrapArg(other)));
  }

  le(other: ScalarOrTensor): Tensor {
    return new Tensor(getNative().le(this._raw, unwrapArg(other)));
  }

  gt(other: ScalarOrTensor): Tensor {
    return new Tensor(getNative().gt(this._raw, unwrapArg(other)));
  }

  ge(other: ScalarOrTensor): Tensor {
    return new Tensor(getNative().ge(this._raw, unwrapArg(other)));
  }

  matmul(other: Tensor): Tensor {
    return new Tensor(getNative().matmul(this._raw, other._raw));
  }

  mm(other: Tensor): Tensor {
    return new Tensor(getNative().mm(this._raw, other._raw));
  }

  bmm(other: Tensor): Tensor {
    return new Tensor(getNative().bmm(this._raw, other._raw));
  }

  dot(other: Tensor): Tensor {
    return new Tensor(getNative().dot(this._raw, other._raw));
  }

  t(): Tensor {
    return new Tensor(getNative().t(this._raw));
  }

  // --- Shape & Indexing ---

  reshape(...shape: number[] | [number[]]): Tensor {
    const s = Array.isArray(shape[0]) ? shape[0] : (shape as number[]);
    return new Tensor(getNative().reshape(this._raw, s));
  }

  view(...shape: number[] | [number[]]): Tensor {
    const s = Array.isArray(shape[0]) ? shape[0] : (shape as number[]);
    return new Tensor(getNative().view(this._raw, s));
  }

  transpose(dim0: number, dim1: number): Tensor {
    return new Tensor(getNative().transpose(this._raw, dim0, dim1));
  }

  permute(...dims: number[] | [number[]]): Tensor {
    const d = Array.isArray(dims[0]) ? dims[0] : (dims as number[]);
    return new Tensor(getNative().permute(this._raw, d));
  }

  squeeze(dim?: number): Tensor {
    return new Tensor(getNative().squeeze(this._raw, dim));
  }

  unsqueeze(dim: number): Tensor {
    return new Tensor(getNative().unsqueeze(this._raw, dim));
  }

  flatten(startDim = 0, endDim = -1): Tensor {
    return new Tensor(getNative().flatten(this._raw, startDim, endDim));
  }

  split(splitSizeOrSections: number | number[], dim = 0): Tensor[] {
    return getNative()
      .split(this._raw, splitSizeOrSections, dim)
      .map((r) => new Tensor(r));
  }

  chunk(chunks: number, dim = 0): Tensor[] {
    return getNative()
      .chunk(this._raw, chunks, dim)
      .map((r) => new Tensor(r));
  }

  slice(dim: number, start?: number | null, end?: number | null, step = 1): Tensor {
    return new Tensor(getNative().slice(this._raw, dim, start, end, step));
  }

  select(dim: number, index: number): Tensor {
    return new Tensor(getNative().select(this._raw, dim, index));
  }

  indexSelect(dim: number, index: Tensor): Tensor {
    return new Tensor(getNative().indexSelect(this._raw, dim, index._raw));
  }

  gather(dim: number, index: Tensor): Tensor {
    return new Tensor(getNative().gather(this._raw, dim, index._raw));
  }

  narrow(dim: number, start: number, length: number): Tensor {
    return new Tensor(getNative().narrow(this._raw, dim, start, length));
  }

  expand(...sizes: number[] | [number[]]): Tensor {
    const s = Array.isArray(sizes[0]) ? sizes[0] : (sizes as number[]);
    return new Tensor(getNative().expand(this._raw, s));
  }

  repeat(...repeats: number[] | [number[]]): Tensor {
    const r = Array.isArray(repeats[0]) ? repeats[0] : (repeats as number[]);
    return new Tensor(getNative().repeat(this._raw, r));
  }

  maskedFill(mask: Tensor, value: number): Tensor {
    return new Tensor(getNative().maskedFill(this._raw, mask._raw, value));
  }

  maskedSelect(mask: Tensor): Tensor {
    return new Tensor(getNative().maskedSelect(this._raw, mask._raw));
  }

  nonzero(): Tensor {
    return new Tensor(getNative().nonzero(this._raw));
  }

  topk(k: number, dim = -1, largest = true, sorted = true): { values: Tensor; indices: Tensor } {
    const res = getNative().topk(this._raw, k, dim, largest, sorted);
    return { values: new Tensor(res.values), indices: new Tensor(res.indices) };
  }

  sort(dim = -1, descending = false): { values: Tensor; indices: Tensor } {
    const res = getNative().sort(this._raw, dim, descending);
    return { values: new Tensor(res.values), indices: new Tensor(res.indices) };
  }

  argsort(dim = -1, descending = false): Tensor {
    return new Tensor(getNative().argsort(this._raw, dim, descending));
  }

  /**
   * PyTorch-style multi-axis indexing (`t.index(0, null, { start: 1, end: 4 })`,
   * `t.index(mask)`, `t.index('...', 0)`).
   */
  index(...indices: TensorIndex[]): Tensor {
    return new Tensor(getNative().indexGet(this._raw, unwrapIndexSpecs(indices)));
  }

  /**
   * In-place PyTorch-style indexed assignment (`t.indexPut_([mask], 0)`).
   */
  indexPut_(indices: TensorIndex | TensorIndex[], value: Tensor | number | boolean): this {
    const specList = Array.isArray(indices) ? indices : [indices];
    const v = value instanceof Tensor ? value._raw : value;
    getNative().indexPut_(this._raw, unwrapIndexSpecs(specList), v);
    return this;
  }

  // --- Reductions ---

  sum(dim?: number | number[] | null, keepdim = false): Tensor {
    return new Tensor(getNative().sum(this._raw, dim, keepdim));
  }

  mean(dim?: number | number[] | null, keepdim = false): Tensor {
    return new Tensor(getNative().mean(this._raw, dim, keepdim));
  }

  prod(dim?: number | null, keepdim = false): Tensor {
    return new Tensor(getNative().prod(this._raw, dim, keepdim));
  }

  max(): Tensor;
  max(dim: number, keepdim?: boolean): { values: Tensor; indices: Tensor };
  max(dim?: number, keepdim = false): Tensor | { values: Tensor; indices: Tensor } {
    if (dim === undefined) {
      return new Tensor(getNative().max(this._raw));
    }
    const res = getNative().max(this._raw, dim, keepdim);
    return { values: new Tensor(res.values), indices: new Tensor(res.indices) };
  }

  min(): Tensor;
  min(dim: number, keepdim?: boolean): { values: Tensor; indices: Tensor };
  min(dim?: number, keepdim = false): Tensor | { values: Tensor; indices: Tensor } {
    if (dim === undefined) {
      return new Tensor(getNative().min(this._raw));
    }
    const res = getNative().min(this._raw, dim, keepdim);
    return { values: new Tensor(res.values), indices: new Tensor(res.indices) };
  }

  argmax(dim?: number | null, keepdim = false): Tensor {
    return new Tensor(getNative().argmax(this._raw, dim, keepdim));
  }

  argmin(dim?: number | null, keepdim = false): Tensor {
    return new Tensor(getNative().argmin(this._raw, dim, keepdim));
  }

  std(dim?: number | number[] | null, unbiased = true, keepdim = false): Tensor {
    return new Tensor(getNative().std(this._raw, dim, unbiased, keepdim));
  }

  var(dim?: number | number[] | null, unbiased = true, keepdim = false): Tensor {
    return new Tensor(getNative().var(this._raw, dim, unbiased, keepdim));
  }

  // --- Activations convenience ---

  relu(): Tensor {
    return new Tensor(getNative().relu(this._raw));
  }

  sigmoid(): Tensor {
    return new Tensor(getNative().sigmoid(this._raw));
  }

  tanh(): Tensor {
    return new Tensor(getNative().tanh(this._raw));
  }

  softmax(dim: number): Tensor {
    return new Tensor(getNative().softmax(this._raw, dim));
  }

  logSoftmax(dim: number): Tensor {
    return new Tensor(getNative().logSoftmax(this._raw, dim));
  }

  toString(): string {
    if (this.isDisposed) {
      return 'tensor(<disposed>)';
    }
    const arr = this.toArray();
    const parts = [formatTensorData(arr)];
    if (this.dtype !== 'float32') {
      parts.push(`dtype='${this.dtype}'`);
    }
    if (this.device !== 'cpu') {
      parts.push(`device='${this.device}'`);
    }
    if (this.requiresGrad) {
      parts.push('requiresGrad=true');
    }
    return `tensor(${parts.join(', ')})`;
  }

  [inspect.custom](): string {
    return this.toString();
  }
}
