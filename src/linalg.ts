import { getNative } from './native.js';
import { Tensor } from './tensor.js';

export function svd(a: Tensor, fullMatrices = true): { U: Tensor; S: Tensor; Vh: Tensor } {
  const res = getNative().linalgSvd(a._raw, fullMatrices);
  return {
    U: new Tensor(res.U),
    S: new Tensor(res.S),
    Vh: new Tensor(res.Vh),
  };
}

export function qr(
  a: Tensor,
  mode: 'reduced' | 'complete' | 'r' = 'reduced'
): { Q: Tensor; R: Tensor } {
  const res = getNative().linalgQr(a._raw, mode);
  return {
    Q: new Tensor(res.Q),
    R: new Tensor(res.R),
  };
}

export function eigh(
  a: Tensor,
  UPLO: 'L' | 'U' = 'L'
): { eigenvalues: Tensor; eigenvectors: Tensor } {
  const res = getNative().linalgEigh(a._raw, UPLO);
  return {
    eigenvalues: new Tensor(res.eigenvalues),
    eigenvectors: new Tensor(res.eigenvectors),
  };
}

export function cholesky(a: Tensor, upper = false): Tensor {
  return new Tensor(getNative().linalgCholesky(a._raw, upper));
}

export function inv(a: Tensor): Tensor {
  return new Tensor(getNative().linalgInv(a._raw));
}

export function pinv(a: Tensor, rcond = 1e-15, hermitian = false): Tensor {
  return new Tensor(getNative().linalgPinv(a._raw, rcond, hermitian));
}

export function solve(a: Tensor, b: Tensor, left = true): Tensor {
  return new Tensor(getNative().linalgSolve(a._raw, b._raw, left));
}

export function det(a: Tensor): Tensor {
  return new Tensor(getNative().linalgDet(a._raw));
}

export function slogdet(a: Tensor): { sign: Tensor; logabsdet: Tensor } {
  const res = getNative().linalgSlogdet(a._raw);
  return {
    sign: new Tensor(res.sign),
    logabsdet: new Tensor(res.logabsdet),
  };
}

export function norm(
  a: Tensor,
  ord?: number | 'fro' | 'nuc' | null,
  dim?: number | number[] | null,
  keepdim = false
): Tensor {
  return new Tensor(getNative().linalgNorm(a._raw, ord, dim, keepdim));
}

export function matrixRank(a: Tensor, hermitian = false): Tensor {
  return new Tensor(getNative().linalgMatrixRank(a._raw, hermitian));
}
