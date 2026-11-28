import { getNative } from '../native.js';
import { Tensor } from '../tensor.js';
import type { Reduction } from '../types.js';

export function linear(input: Tensor, weight: Tensor, bias?: Tensor | null): Tensor {
  return new Tensor(getNative().linear(input._raw, weight._raw, bias?._raw ?? null));
}

export function conv1d(
  input: Tensor,
  weight: Tensor,
  bias?: Tensor | null,
  stride: number | number[] = 1,
  padding: number | number[] = 0,
  dilation: number | number[] = 1,
  groups = 1
): Tensor {
  return new Tensor(
    getNative().conv1d(
      input._raw,
      weight._raw,
      bias?._raw ?? null,
      stride,
      padding,
      dilation,
      groups
    )
  );
}

export function conv2d(
  input: Tensor,
  weight: Tensor,
  bias?: Tensor | null,
  stride: number | number[] = 1,
  padding: number | number[] = 0,
  dilation: number | number[] = 1,
  groups = 1
): Tensor {
  return new Tensor(
    getNative().conv2d(
      input._raw,
      weight._raw,
      bias?._raw ?? null,
      stride,
      padding,
      dilation,
      groups
    )
  );
}

export function conv3d(
  input: Tensor,
  weight: Tensor,
  bias?: Tensor | null,
  stride: number | number[] = 1,
  padding: number | number[] = 0,
  dilation: number | number[] = 1,
  groups = 1
): Tensor {
  return new Tensor(
    getNative().conv3d(
      input._raw,
      weight._raw,
      bias?._raw ?? null,
      stride,
      padding,
      dilation,
      groups
    )
  );
}

export function maxPool1d(
  input: Tensor,
  kernelSize: number | number[],
  stride?: number | number[] | null,
  padding: number | number[] = 0,
  dilation: number | number[] = 1,
  ceilMode = false
): Tensor {
  return new Tensor(
    getNative().maxPool1d(input._raw, kernelSize, stride ?? null, padding, dilation, ceilMode)
  );
}

export function maxPool2d(
  input: Tensor,
  kernelSize: number | number[],
  stride?: number | number[] | null,
  padding: number | number[] = 0,
  dilation: number | number[] = 1,
  ceilMode = false
): Tensor {
  return new Tensor(
    getNative().maxPool2d(input._raw, kernelSize, stride ?? null, padding, dilation, ceilMode)
  );
}

export function avgPool1d(
  input: Tensor,
  kernelSize: number | number[],
  stride?: number | number[] | null,
  padding: number | number[] = 0,
  ceilMode = false,
  countIncludePad = true
): Tensor {
  return new Tensor(
    getNative().avgPool1d(
      input._raw,
      kernelSize,
      stride ?? null,
      padding,
      ceilMode,
      countIncludePad
    )
  );
}

export function avgPool2d(
  input: Tensor,
  kernelSize: number | number[],
  stride?: number | number[] | null,
  padding: number | number[] = 0,
  ceilMode = false,
  countIncludePad = true
): Tensor {
  return new Tensor(
    getNative().avgPool2d(
      input._raw,
      kernelSize,
      stride ?? null,
      padding,
      ceilMode,
      countIncludePad
    )
  );
}

export function adaptiveAvgPool2d(input: Tensor, outputSize: number | number[]): Tensor {
  return new Tensor(getNative().adaptiveAvgPool2d(input._raw, outputSize));
}

export function adaptiveMaxPool2d(
  input: Tensor,
  outputSize: number | number[]
): { values: Tensor; indices: Tensor } {
  const res = getNative().adaptiveMaxPool2d(input._raw, outputSize);
  return { values: new Tensor(res.values), indices: new Tensor(res.indices) };
}

export function batchNorm(
  input: Tensor,
  runningMean: Tensor | null,
  runningVar: Tensor | null,
  weight: Tensor | null = null,
  bias: Tensor | null = null,
  training = false,
  momentum = 0.1,
  eps = 1e-5
): Tensor {
  return new Tensor(
    getNative().batchNorm(
      input._raw,
      runningMean?._raw ?? null,
      runningVar?._raw ?? null,
      weight?._raw ?? null,
      bias?._raw ?? null,
      training,
      momentum,
      eps
    )
  );
}

export function groupNorm(
  input: Tensor,
  numGroups: number,
  weight?: Tensor | null,
  bias?: Tensor | null,
  eps = 1e-5
): Tensor {
  return new Tensor(
    getNative().groupNorm(input._raw, numGroups, weight?._raw ?? null, bias?._raw ?? null, eps)
  );
}

export function rmsNorm(
  input: Tensor,
  normalizedShape: number[],
  weight?: Tensor | null,
  eps = 1e-6
): Tensor {
  const dims: number[] = [];
  for (let i = 0; i < normalizedShape.length; i++) {
    dims.push(input.ndim - normalizedShape.length + i);
  }
  const invRms = input.pow(2).mean(dims, true).add(eps).rsqrt();
  const norm = input.mul(invRms);
  return weight ? norm.mul(weight) : norm;
}

export function scaledDotProductAttention(
  query: Tensor,
  key: Tensor,
  value: Tensor,
  attnMask?: Tensor | null,
  dropoutP = 0.0,
  isCausal = false,
  scale?: number | null
): Tensor {
  return new Tensor(
    getNative().scaledDotProductAttention(
      query._raw,
      key._raw,
      value._raw,
      attnMask?._raw ?? null,
      dropoutP,
      isCausal,
      scale ?? null
    )
  );
}

export function embedding(input: Tensor, weight: Tensor, paddingIdx = -1): Tensor {
  return new Tensor(getNative().embedding(input._raw, weight._raw, paddingIdx));
}

export function layerNorm(
  input: Tensor,
  normalizedShape: number[],
  weight?: Tensor | null,
  bias?: Tensor | null,
  eps = 1e-5
): Tensor {
  return new Tensor(
    getNative().layerNorm(
      input._raw,
      normalizedShape,
      weight?._raw ?? null,
      bias?._raw ?? null,
      eps
    )
  );
}

export function dropout(input: Tensor, p = 0.5, training = true): Tensor {
  return new Tensor(getNative().dropout(input._raw, p, training));
}

export function relu(input: Tensor): Tensor {
  return new Tensor(getNative().relu(input._raw));
}

export function leakyRelu(input: Tensor, negativeSlope = 0.01): Tensor {
  return new Tensor(getNative().leakyRelu(input._raw, negativeSlope));
}

export function gelu(input: Tensor, approximate: 'none' | 'tanh' = 'none'): Tensor {
  return new Tensor(getNative().gelu(input._raw, approximate));
}

export function silu(input: Tensor): Tensor {
  return new Tensor(getNative().silu(input._raw));
}

export function sigmoid(input: Tensor): Tensor {
  return new Tensor(getNative().sigmoid(input._raw));
}

export function tanh(input: Tensor): Tensor {
  return new Tensor(getNative().tanh(input._raw));
}

export function softmax(input: Tensor, dim: number): Tensor {
  return new Tensor(getNative().softmax(input._raw, dim));
}

export function logSoftmax(input: Tensor, dim: number): Tensor {
  return new Tensor(getNative().logSoftmax(input._raw, dim));
}

export function mseLoss(input: Tensor, target: Tensor, reduction: Reduction = 'mean'): Tensor {
  return new Tensor(getNative().mseLoss(input._raw, target._raw, reduction));
}

export function crossEntropy(
  input: Tensor,
  target: Tensor,
  options?: {
    weight?: Tensor | null;
    ignoreIndex?: number;
    reduction?: Reduction;
    labelSmoothing?: number;
  }
): Tensor {
  return new Tensor(
    getNative().crossEntropyLoss(input._raw, target._raw, {
      weight: options?.weight?._raw ?? null,
      ignoreIndex: options?.ignoreIndex,
      reduction: options?.reduction,
      labelSmoothing: options?.labelSmoothing,
    })
  );
}

export function nllLoss(
  input: Tensor,
  target: Tensor,
  options?: {
    weight?: Tensor | null;
    ignoreIndex?: number;
    reduction?: Reduction;
  }
): Tensor {
  return new Tensor(
    getNative().nllLoss(input._raw, target._raw, {
      weight: options?.weight?._raw ?? null,
      ignoreIndex: options?.ignoreIndex,
      reduction: options?.reduction,
    })
  );
}

export function binaryCrossEntropyWithLogits(
  input: Tensor,
  target: Tensor,
  options?: {
    weight?: Tensor | null;
    posWeight?: Tensor | null;
    reduction?: Reduction;
  }
): Tensor {
  return new Tensor(
    getNative().bceWithLogitsLoss(input._raw, target._raw, {
      weight: options?.weight?._raw ?? null,
      posWeight: options?.posWeight?._raw ?? null,
      reduction: options?.reduction,
    })
  );
}
