import { getNative } from './native.js';

export interface DisposableTensor {
  dispose(): void;
  isDisposed: boolean;
}

const tidyStack: Array<Set<DisposableTensor>> = [];

export function trackTensorInTidy(tensor: DisposableTensor): void {
  if (tidyStack.length > 0) {
    tidyStack[tidyStack.length - 1]!.add(tensor);
  }
}

function isPromiseLike(val: unknown): val is PromiseLike<unknown> {
  return (
    val !== null &&
    (typeof val === 'object' || typeof val === 'function') &&
    typeof (val as { then?: unknown }).then === 'function'
  );
}

export function isGradEnabled(): boolean {
  return getNative().isGradEnabled();
}

export function setGradEnabled(mode: boolean): boolean {
  return getNative().setGradEnabled(mode);
}

export function noGrad<T>(fn: () => T): T {
  const prev = setGradEnabled(false);
  try {
    const result = fn();
    if (isPromiseLike(result)) {
      throw new Error(
        'torch.noGrad(fn) only supports synchronous callbacks because LibTorch GradMode is thread-local. ' +
          'Use torch.setGradEnabled(false) / try...finally around async code.'
      );
    }
    return result;
  } finally {
    setGradEnabled(prev);
  }
}

export function enableGrad<T>(fn: () => T): T {
  const prev = setGradEnabled(true);
  try {
    const result = fn();
    if (isPromiseLike(result)) {
      throw new Error(
        'torch.enableGrad(fn) only supports synchronous callbacks. Use torch.setGradEnabled(true) manually for async code.'
      );
    }
    return result;
  } finally {
    setGradEnabled(prev);
  }
}

function collectReturnedTensors(
  value: unknown,
  keep: Set<DisposableTensor>,
  visited: Set<unknown>
): void {
  if (value === null || value === undefined || typeof value !== 'object') return;
  if (visited.has(value)) return;
  visited.add(value);

  const maybeTensor = value as Partial<DisposableTensor>;
  if (typeof maybeTensor.dispose === 'function' && typeof maybeTensor.isDisposed === 'boolean') {
    keep.add(maybeTensor as DisposableTensor);
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) {
      collectReturnedTensors(item, keep, visited);
    }
    return;
  }
  const proto = Object.getPrototypeOf(value);
  if (proto === Object.prototype || proto === null) {
    for (const v of Object.values(value)) {
      collectReturnedTensors(v, keep, visited);
    }
  }
}

/**
 * Executes `fn` in a disposal scope: intermediate tensors created inside `fn`
 * are disposed when `fn` returns, while any returned tensor(s) are preserved
 * (and promoted to any outer tidy scope).
 */
export function tidy<T>(fn: () => T): T {
  const scope = new Set<DisposableTensor>();
  tidyStack.push(scope);
  let result: T;
  try {
    result = fn();
    if (isPromiseLike(result)) {
      throw new Error('torch.tidy(fn) only supports synchronous callbacks.');
    }
  } catch (err) {
    tidyStack.pop();
    for (const t of scope) {
      if (!t.isDisposed) t.dispose();
    }
    throw err;
  }
  tidyStack.pop();

  const keep = new Set<DisposableTensor>();
  collectReturnedTensors(result, keep, new Set());

  const parentScope = tidyStack.length > 0 ? tidyStack[tidyStack.length - 1]! : null;
  for (const t of scope) {
    if (keep.has(t)) {
      if (parentScope) parentScope.add(t);
    } else if (!t.isDisposed) {
      t.dispose();
    }
  }
  return result;
}
