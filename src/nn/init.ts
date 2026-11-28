import { noGrad } from '../autograd.js';
import type { Tensor } from '../tensor.js';

export type FanMode = 'fan_in' | 'fan_out';
export type Nonlinearity =
  'linear' | 'conv1d' | 'conv2d' | 'conv3d' | 'sigmoid' | 'tanh' | 'relu' | 'leaky_relu' | 'selu';

export function calculateFanInAndFanOut(tensor: Tensor): [number, number] {
  const dims = tensor.ndim;
  if (dims < 2) {
    throw new Error(
      'Fan in and fan out cannot be computed for tensor with fewer than 2 dimensions'
    );
  }
  const numInputFmaps = tensor.shape[1]!;
  const numOutputFmaps = tensor.shape[0]!;
  let receptiveFieldSize = 1;
  if (dims > 2) {
    for (let i = 2; i < dims; i++) {
      receptiveFieldSize *= tensor.shape[i]!;
    }
  }
  return [numInputFmaps * receptiveFieldSize, numOutputFmaps * receptiveFieldSize];
}

export function calculateGain(nonlinearity: Nonlinearity, param?: number): number {
  switch (nonlinearity) {
    case 'linear':
    case 'conv1d':
    case 'conv2d':
    case 'conv3d':
    case 'sigmoid':
      return 1;
    case 'tanh':
      return 5.0 / 3.0;
    case 'relu':
      return Math.SQRT2;
    case 'leaky_relu': {
      const negativeSlope = param ?? 0.01;
      return Math.sqrt(2.0 / (1 + negativeSlope * negativeSlope));
    }
    case 'selu':
      return 3.0 / 4.0;
    default:
      throw new Error(`Unsupported nonlinearity: ${nonlinearity}`);
  }
}

export function uniform_(tensor: Tensor, a = 0, b = 1): Tensor {
  return noGrad(() => tensor.uniform_(a, b));
}

export function normal_(tensor: Tensor, mean = 0, std = 1): Tensor {
  return noGrad(() => tensor.normal_(mean, std));
}

export function zeros_(tensor: Tensor): Tensor {
  return noGrad(() => tensor.zero_());
}

export function ones_(tensor: Tensor): Tensor {
  return noGrad(() => tensor.fill_(1));
}

export function constant_(tensor: Tensor, val: number | boolean): Tensor {
  return noGrad(() => tensor.fill_(val));
}

export function kaimingUniform_(
  tensor: Tensor,
  a = 0,
  mode: FanMode = 'fan_in',
  nonlinearity: Nonlinearity = 'leaky_relu'
): Tensor {
  const [fanIn, fanOut] = calculateFanInAndFanOut(tensor);
  const fan = mode === 'fan_in' ? fanIn : fanOut;
  const gain = calculateGain(nonlinearity, a);
  const std = gain / Math.sqrt(fan);
  const bound = Math.sqrt(3.0) * std;
  return uniform_(tensor, -bound, bound);
}

export function kaimingNormal_(
  tensor: Tensor,
  a = 0,
  mode: FanMode = 'fan_in',
  nonlinearity: Nonlinearity = 'leaky_relu'
): Tensor {
  const [fanIn, fanOut] = calculateFanInAndFanOut(tensor);
  const fan = mode === 'fan_in' ? fanIn : fanOut;
  const gain = calculateGain(nonlinearity, a);
  const std = gain / Math.sqrt(fan);
  return normal_(tensor, 0, std);
}

export function xavierUniform_(tensor: Tensor, gain = 1.0): Tensor {
  const [fanIn, fanOut] = calculateFanInAndFanOut(tensor);
  const std = gain * Math.sqrt(2.0 / (fanIn + fanOut));
  const a = Math.sqrt(3.0) * std;
  return uniform_(tensor, -a, a);
}

export function xavierNormal_(tensor: Tensor, gain = 1.0): Tensor {
  const [fanIn, fanOut] = calculateFanInAndFanOut(tensor);
  const std = gain * Math.sqrt(2.0 / (fanIn + fanOut));
  return normal_(tensor, 0, std);
}
