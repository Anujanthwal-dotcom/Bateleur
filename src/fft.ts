import { getNative } from './native.js';
import { Tensor } from './tensor.js';

export type FFTNorm = 'forward' | 'backward' | 'ortho';

export function fft(input: Tensor, n?: number | null, dim = -1, norm?: FFTNorm | null): Tensor {
  return new Tensor(getNative().fftFft(input._raw, n, dim, norm));
}

export function ifft(input: Tensor, n?: number | null, dim = -1, norm?: FFTNorm | null): Tensor {
  return new Tensor(getNative().fftIfft(input._raw, n, dim, norm));
}

export function rfft(input: Tensor, n?: number | null, dim = -1, norm?: FFTNorm | null): Tensor {
  return new Tensor(getNative().fftRfft(input._raw, n, dim, norm));
}

export function irfft(input: Tensor, n?: number | null, dim = -1, norm?: FFTNorm | null): Tensor {
  return new Tensor(getNative().fftIrfft(input._raw, n, dim, norm));
}

export function fft2(
  input: Tensor,
  s?: number[] | null,
  dim: [number, number] = [-2, -1],
  norm?: FFTNorm | null
): Tensor {
  return new Tensor(getNative().fftFft2(input._raw, s, dim, norm));
}

export function ifft2(
  input: Tensor,
  s?: number[] | null,
  dim: [number, number] = [-2, -1],
  norm?: FFTNorm | null
): Tensor {
  return new Tensor(getNative().fftIfft2(input._raw, s, dim, norm));
}

export function rfft2(
  input: Tensor,
  s?: number[] | null,
  dim: [number, number] = [-2, -1],
  norm?: FFTNorm | null
): Tensor {
  return new Tensor(getNative().fftRfft2(input._raw, s, dim, norm));
}

export function irfft2(
  input: Tensor,
  s?: number[] | null,
  dim: [number, number] = [-2, -1],
  norm?: FFTNorm | null
): Tensor {
  return new Tensor(getNative().fftIrfft2(input._raw, s, dim, norm));
}
