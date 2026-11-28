export type DType =
  | 'float32'
  | 'float64'
  | 'float16'
  | 'bfloat16'
  | 'int32'
  | 'int64'
  | 'int16'
  | 'int8'
  | 'uint8'
  | 'bool'
  | 'complex64'
  | 'complex128';

export type DeviceType = 'cpu' | 'cuda' | `cuda:${number}` | 'mps';

export type Reduction = 'none' | 'mean' | 'sum';

export interface TensorOptions {
  dtype?: DType;
  device?: DeviceType;
  requiresGrad?: boolean;
}

export type TypedArray =
  | Float32Array
  | Float64Array
  | Int32Array
  | BigInt64Array
  | Int16Array
  | Int8Array
  | Uint8Array
  | Uint8ClampedArray;

export type NestedNumberArray = number | boolean | bigint | NestedNumberArray[];

export type TensorData = TypedArray | NestedNumberArray;

export type NativeIndexSpec =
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
  | NativeTensor;

export interface NativeScriptModule {
  define(src: string): this;
  forward(...inputs: Array<NativeTensor | number | boolean | string>): unknown;
  save(filePath: string): void;
  eval(): this;
  train(mode?: boolean): this;
  to(target: DType | DeviceType): this;
}

export interface NativeTensor {
  shape(): number[];
  ndim(): number;
  numel(): number;
  dtype(): DType;
  device(): DeviceType;
  requiresGrad(): boolean;
  setRequiresGrad(req: boolean): this;
  isLeaf(): boolean;
  hasGradFn(): boolean;
  grad(): NativeTensor | null;
  isDisposed(): boolean;
  dispose(): void;

  backward(gradient?: NativeTensor, retainGraph?: boolean, createGraph?: boolean): void;
  retainGrad(): void;
  zeroGrad(): void;
  detach(): NativeTensor;
  clone(): NativeTensor;
  contiguous(): NativeTensor;
  to(target: DType | DeviceType | { dtype?: DType; device?: DeviceType }): NativeTensor;

  item(): number | boolean;
  toTypedArray(): TypedArray;
  toArray(): unknown;

  add_(other: NativeTensor | number, alpha?: number): this;
  sub_(other: NativeTensor | number, alpha?: number): this;
  mul_(other: NativeTensor | number): this;
  div_(other: NativeTensor | number): this;
  addcmul_(tensor1: NativeTensor, tensor2: NativeTensor, value?: number): this;
  addcdiv_(tensor1: NativeTensor, tensor2: NativeTensor, value?: number): this;
  zero_(): this;
  fill_(value: number | boolean): this;
  copy_(src: NativeTensor, nonBlocking?: boolean): this;
  uniform_(low?: number, high?: number): this;
  normal_(mean?: number, std?: number): this;
  clamp_(min?: number | null, max?: number | null): this;
}

export interface NativeAddon {
  NativeTensor: new () => NativeTensor;
  NativeScriptModule: new () => NativeScriptModule;

  // Factories
  tensor(data: TensorData, options?: TensorOptions): NativeTensor;
  zeros(shape: number[], options?: TensorOptions): NativeTensor;
  ones(shape: number[], options?: TensorOptions): NativeTensor;
  empty(shape: number[], options?: TensorOptions): NativeTensor;
  full(shape: number[], fillValue: number, options?: TensorOptions): NativeTensor;
  arange(start: number, end: number, step?: number, options?: TensorOptions): NativeTensor;
  linspace(start: number, end: number, steps: number, options?: TensorOptions): NativeTensor;
  eye(n: number, m?: number, options?: TensorOptions): NativeTensor;
  rand(shape: number[], options?: TensorOptions): NativeTensor;
  randn(shape: number[], options?: TensorOptions): NativeTensor;
  randint(low: number, high: number, shape: number[], options?: TensorOptions): NativeTensor;
  zerosLike(t: NativeTensor): NativeTensor;
  onesLike(t: NativeTensor): NativeTensor;
  randnLike(t: NativeTensor): NativeTensor;

  // Shape & Indexing
  reshape(t: NativeTensor, shape: number[]): NativeTensor;
  view(t: NativeTensor, shape: number[]): NativeTensor;
  transpose(t: NativeTensor, dim0: number, dim1: number): NativeTensor;
  permute(t: NativeTensor, dims: number[]): NativeTensor;
  squeeze(t: NativeTensor, dim?: number): NativeTensor;
  unsqueeze(t: NativeTensor, dim: number): NativeTensor;
  flatten(t: NativeTensor, startDim?: number, endDim?: number): NativeTensor;
  cat(tensors: NativeTensor[], dim?: number): NativeTensor;
  stack(tensors: NativeTensor[], dim?: number): NativeTensor;
  split(t: NativeTensor, splitSizeOrSections: number | number[], dim?: number): NativeTensor[];
  chunk(t: NativeTensor, chunks: number, dim?: number): NativeTensor[];
  slice(
    t: NativeTensor,
    dim: number,
    start?: number | null,
    end?: number | null,
    step?: number
  ): NativeTensor;
  select(t: NativeTensor, dim: number, index: number): NativeTensor;
  indexSelect(t: NativeTensor, dim: number, index: NativeTensor): NativeTensor;
  gather(t: NativeTensor, dim: number, index: NativeTensor): NativeTensor;
  narrow(t: NativeTensor, dim: number, start: number, length: number): NativeTensor;
  expand(t: NativeTensor, sizes: number[]): NativeTensor;
  repeat(t: NativeTensor, repeats: number[]): NativeTensor;
  where(condition: NativeTensor, x: NativeTensor, y: NativeTensor): NativeTensor;
  maskedFill(t: NativeTensor, mask: NativeTensor, value: number): NativeTensor;
  maskedSelect(t: NativeTensor, mask: NativeTensor): NativeTensor;
  nonzero(t: NativeTensor): NativeTensor;
  topk(
    t: NativeTensor,
    k: number,
    dim?: number,
    largest?: boolean,
    sorted?: boolean
  ): { values: NativeTensor; indices: NativeTensor };
  sort(
    t: NativeTensor,
    dim?: number,
    descending?: boolean
  ): { values: NativeTensor; indices: NativeTensor };
  argsort(t: NativeTensor, dim?: number, descending?: boolean): NativeTensor;
  indexGet(t: NativeTensor, indices: NativeIndexSpec[]): NativeTensor;
  indexPut_(
    t: NativeTensor,
    indices: NativeIndexSpec[],
    value: NativeTensor | number | boolean
  ): NativeTensor;
  t(t: NativeTensor): NativeTensor;

  // Math & Linalg
  add(a: NativeTensor, b: NativeTensor | number, alpha?: number): NativeTensor;
  sub(a: NativeTensor, b: NativeTensor | number, alpha?: number): NativeTensor;
  mul(a: NativeTensor, b: NativeTensor | number): NativeTensor;
  div(a: NativeTensor, b: NativeTensor | number): NativeTensor;
  pow(a: NativeTensor, b: NativeTensor | number): NativeTensor;
  neg(a: NativeTensor): NativeTensor;
  abs(a: NativeTensor): NativeTensor;
  exp(a: NativeTensor): NativeTensor;
  log(a: NativeTensor): NativeTensor;
  sqrt(a: NativeTensor): NativeTensor;
  rsqrt(a: NativeTensor): NativeTensor;
  sin(a: NativeTensor): NativeTensor;
  cos(a: NativeTensor): NativeTensor;
  tan(a: NativeTensor): NativeTensor;
  erf(a: NativeTensor): NativeTensor;
  floor(a: NativeTensor): NativeTensor;
  ceil(a: NativeTensor): NativeTensor;
  round(a: NativeTensor): NativeTensor;
  sign(a: NativeTensor): NativeTensor;
  isnan(a: NativeTensor): NativeTensor;
  isinf(a: NativeTensor): NativeTensor;
  isfinite(a: NativeTensor): NativeTensor;
  logicalAnd(a: NativeTensor, b: NativeTensor): NativeTensor;
  logicalOr(a: NativeTensor, b: NativeTensor): NativeTensor;
  logicalNot(a: NativeTensor): NativeTensor;
  cumsum(a: NativeTensor, dim: number): NativeTensor;
  cumprod(a: NativeTensor, dim: number): NativeTensor;
  all(a: NativeTensor, dim?: number, keepdim?: boolean): NativeTensor;
  any(a: NativeTensor, dim?: number, keepdim?: boolean): NativeTensor;
  tril(a: NativeTensor, diagonal?: number): NativeTensor;
  triu(a: NativeTensor, diagonal?: number): NativeTensor;
  diag(a: NativeTensor, diagonal?: number): NativeTensor;
  real(a: NativeTensor): NativeTensor;
  imag(a: NativeTensor): NativeTensor;
  complex(real: NativeTensor, imag: NativeTensor): NativeTensor;
  clamp(a: NativeTensor, min?: number | null, max?: number | null): NativeTensor;
  eq(a: NativeTensor, b: NativeTensor | number): NativeTensor;
  ne(a: NativeTensor, b: NativeTensor | number): NativeTensor;
  lt(a: NativeTensor, b: NativeTensor | number): NativeTensor;
  le(a: NativeTensor, b: NativeTensor | number): NativeTensor;
  gt(a: NativeTensor, b: NativeTensor | number): NativeTensor;
  ge(a: NativeTensor, b: NativeTensor | number): NativeTensor;
  matmul(a: NativeTensor, b: NativeTensor): NativeTensor;
  mm(a: NativeTensor, b: NativeTensor): NativeTensor;
  bmm(a: NativeTensor, b: NativeTensor): NativeTensor;
  dot(a: NativeTensor, b: NativeTensor): NativeTensor;

  // torch.linalg
  linalgSvd(
    a: NativeTensor,
    fullMatrices?: boolean
  ): { U: NativeTensor; S: NativeTensor; Vh: NativeTensor };
  linalgQr(a: NativeTensor, mode?: string): { Q: NativeTensor; R: NativeTensor };
  linalgEigh(
    a: NativeTensor,
    UPLO?: string
  ): { eigenvalues: NativeTensor; eigenvectors: NativeTensor };
  linalgCholesky(a: NativeTensor, upper?: boolean): NativeTensor;
  linalgInv(a: NativeTensor): NativeTensor;
  linalgPinv(a: NativeTensor, rcond?: number, hermitian?: boolean): NativeTensor;
  linalgSolve(a: NativeTensor, b: NativeTensor, left?: boolean): NativeTensor;
  linalgDet(a: NativeTensor): NativeTensor;
  linalgSlogdet(a: NativeTensor): { sign: NativeTensor; logabsdet: NativeTensor };
  linalgNorm(
    a: NativeTensor,
    ord?: number | string | null,
    dim?: number | number[] | null,
    keepdim?: boolean
  ): NativeTensor;
  linalgMatrixRank(a: NativeTensor, hermitian?: boolean): NativeTensor;

  // torch.fft
  fftFft(t: NativeTensor, n?: number | null, dim?: number, norm?: string | null): NativeTensor;
  fftIfft(t: NativeTensor, n?: number | null, dim?: number, norm?: string | null): NativeTensor;
  fftRfft(t: NativeTensor, n?: number | null, dim?: number, norm?: string | null): NativeTensor;
  fftIrfft(t: NativeTensor, n?: number | null, dim?: number, norm?: string | null): NativeTensor;
  fftFft2(t: NativeTensor, s?: number[] | null, dim?: number[], norm?: string | null): NativeTensor;
  fftIfft2(
    t: NativeTensor,
    s?: number[] | null,
    dim?: number[],
    norm?: string | null
  ): NativeTensor;
  fftRfft2(
    t: NativeTensor,
    s?: number[] | null,
    dim?: number[],
    norm?: string | null
  ): NativeTensor;
  fftIrfft2(
    t: NativeTensor,
    s?: number[] | null,
    dim?: number[],
    norm?: string | null
  ): NativeTensor;

  // Reductions
  sum(t: NativeTensor, dim?: number | number[] | null, keepdim?: boolean): NativeTensor;
  mean(t: NativeTensor, dim?: number | number[] | null, keepdim?: boolean): NativeTensor;
  prod(t: NativeTensor, dim?: number | null, keepdim?: boolean): NativeTensor;
  max(t: NativeTensor): NativeTensor;
  max(
    t: NativeTensor,
    dim: number,
    keepdim?: boolean
  ): { values: NativeTensor; indices: NativeTensor };
  min(t: NativeTensor): NativeTensor;
  min(
    t: NativeTensor,
    dim: number,
    keepdim?: boolean
  ): { values: NativeTensor; indices: NativeTensor };
  argmax(t: NativeTensor, dim?: number | null, keepdim?: boolean): NativeTensor;
  argmin(t: NativeTensor, dim?: number | null, keepdim?: boolean): NativeTensor;
  std(
    t: NativeTensor,
    dim?: number | number[] | null,
    unbiased?: boolean,
    keepdim?: boolean
  ): NativeTensor;
  var(
    t: NativeTensor,
    dim?: number | number[] | null,
    unbiased?: boolean,
    keepdim?: boolean
  ): NativeTensor;

  // NN Functional
  linear(input: NativeTensor, weight: NativeTensor, bias?: NativeTensor | null): NativeTensor;
  conv1d(
    input: NativeTensor,
    weight: NativeTensor,
    bias?: NativeTensor | null,
    stride?: number | number[],
    padding?: number | number[],
    dilation?: number | number[],
    groups?: number
  ): NativeTensor;
  conv2d(
    input: NativeTensor,
    weight: NativeTensor,
    bias?: NativeTensor | null,
    stride?: number | number[],
    padding?: number | number[],
    dilation?: number | number[],
    groups?: number
  ): NativeTensor;
  conv3d(
    input: NativeTensor,
    weight: NativeTensor,
    bias?: NativeTensor | null,
    stride?: number | number[],
    padding?: number | number[],
    dilation?: number | number[],
    groups?: number
  ): NativeTensor;
  maxPool1d(
    input: NativeTensor,
    kernelSize: number | number[],
    stride?: number | number[] | null,
    padding?: number | number[],
    dilation?: number | number[],
    ceilMode?: boolean
  ): NativeTensor;
  maxPool2d(
    input: NativeTensor,
    kernelSize: number | number[],
    stride?: number | number[] | null,
    padding?: number | number[],
    dilation?: number | number[],
    ceilMode?: boolean
  ): NativeTensor;
  avgPool1d(
    input: NativeTensor,
    kernelSize: number | number[],
    stride?: number | number[] | null,
    padding?: number | number[],
    ceilMode?: boolean,
    countIncludePad?: boolean
  ): NativeTensor;
  avgPool2d(
    input: NativeTensor,
    kernelSize: number | number[],
    stride?: number | number[] | null,
    padding?: number | number[],
    ceilMode?: boolean,
    countIncludePad?: boolean
  ): NativeTensor;
  adaptiveAvgPool2d(input: NativeTensor, outputSize: number | number[]): NativeTensor;
  adaptiveMaxPool2d(
    input: NativeTensor,
    outputSize: number | number[]
  ): { values: NativeTensor; indices: NativeTensor };
  batchNorm(
    input: NativeTensor,
    runningMean: NativeTensor | null,
    runningVar: NativeTensor | null,
    weight: NativeTensor | null,
    bias: NativeTensor | null,
    training: boolean,
    momentum?: number,
    eps?: number
  ): NativeTensor;
  groupNorm(
    input: NativeTensor,
    numGroups: number,
    weight?: NativeTensor | null,
    bias?: NativeTensor | null,
    eps?: number
  ): NativeTensor;
  scaledDotProductAttention(
    query: NativeTensor,
    key: NativeTensor,
    value: NativeTensor,
    attnMask?: NativeTensor | null,
    dropoutP?: number,
    isCausal?: boolean,
    scale?: number | null
  ): NativeTensor;
  lstm(
    input: NativeTensor,
    hx: NativeTensor[],
    params: NativeTensor[],
    hasBiases: boolean,
    numLayers: number,
    dropout: number,
    train: boolean,
    bidirectional: boolean,
    batchFirst: boolean
  ): { output: NativeTensor; hn: NativeTensor; cn: NativeTensor };
  gru(
    input: NativeTensor,
    hx: NativeTensor,
    params: NativeTensor[],
    hasBiases: boolean,
    numLayers: number,
    dropout: number,
    train: boolean,
    bidirectional: boolean,
    batchFirst: boolean
  ): { output: NativeTensor; hn: NativeTensor };
  lstmCell(
    input: NativeTensor,
    hx: NativeTensor[],
    wIh: NativeTensor,
    wHh: NativeTensor,
    bIh?: NativeTensor | null,
    bHh?: NativeTensor | null
  ): [NativeTensor, NativeTensor];
  gruCell(
    input: NativeTensor,
    hx: NativeTensor,
    wIh: NativeTensor,
    wHh: NativeTensor,
    bIh?: NativeTensor | null,
    bHh?: NativeTensor | null
  ): NativeTensor;

  embedding(input: NativeTensor, weight: NativeTensor, paddingIdx?: number): NativeTensor;
  layerNorm(
    input: NativeTensor,
    normalizedShape: number[],
    weight?: NativeTensor | null,
    bias?: NativeTensor | null,
    eps?: number
  ): NativeTensor;
  dropout(input: NativeTensor, p?: number, training?: boolean): NativeTensor;
  relu(input: NativeTensor): NativeTensor;
  leakyRelu(input: NativeTensor, negativeSlope?: number): NativeTensor;
  gelu(input: NativeTensor, approximate?: string): NativeTensor;
  silu(input: NativeTensor): NativeTensor;
  sigmoid(input: NativeTensor): NativeTensor;
  tanh(input: NativeTensor): NativeTensor;
  softmax(input: NativeTensor, dim: number): NativeTensor;
  logSoftmax(input: NativeTensor, dim: number): NativeTensor;
  mseLoss(input: NativeTensor, target: NativeTensor, reduction?: Reduction): NativeTensor;
  crossEntropyLoss(
    input: NativeTensor,
    target: NativeTensor,
    options?: {
      weight?: NativeTensor | null;
      ignoreIndex?: number;
      reduction?: Reduction;
      labelSmoothing?: number;
    }
  ): NativeTensor;
  nllLoss(
    input: NativeTensor,
    target: NativeTensor,
    options?: {
      weight?: NativeTensor | null;
      ignoreIndex?: number;
      reduction?: Reduction;
    }
  ): NativeTensor;
  bceWithLogitsLoss(
    input: NativeTensor,
    target: NativeTensor,
    options?: {
      weight?: NativeTensor | null;
      posWeight?: NativeTensor | null;
      reduction?: Reduction;
    }
  ): NativeTensor;

  // Autograd & Global
  isGradEnabled(): boolean;
  setGradEnabled(mode: boolean): boolean;
  manualSeed(seed: number): void;
  cudaIsAvailable(): boolean;
  cudaDeviceCount(): number;

  // Serialization
  save(obj: NativeTensor | Record<string, NativeTensor>, filePath: string): void;
  load(filePath: string): NativeTensor | Record<string, NativeTensor>;

  // TorchScript JIT
  jitLoad(filePath: string, device?: DeviceType): NativeScriptModule;
  jitCreate(name?: string): NativeScriptModule;
}
