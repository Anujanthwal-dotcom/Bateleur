import { getNative } from '../../native.js';
import { Tensor } from '../../tensor.js';
import type { Dataset } from './dataset.js';

export function defaultCollate(batch: unknown[]): unknown {
  if (batch.length === 0) return batch;
  const first = batch[0];
  if (first instanceof Tensor) {
    return new Tensor(
      getNative().stack(
        (batch as Tensor[]).map((t) => t._raw),
        0
      )
    );
  }
  if (Array.isArray(first)) {
    return first.map((_, colIdx) => defaultCollate(batch.map((row) => (row as unknown[])[colIdx])));
  }
  if (first !== null && typeof first === 'object') {
    const keys = Object.keys(first as Record<string, unknown>);
    const out: Record<string, unknown> = {};
    for (const k of keys) {
      out[k] = defaultCollate(batch.map((row) => (row as Record<string, unknown>)[k]));
    }
    return out;
  }
  return batch;
}

export interface DataLoaderOptions<T, B = T> {
  batchSize?: number;
  shuffle?: boolean;
  dropLast?: boolean;
  collateFn?: (batch: T[]) => B;
}

export class DataLoader<T = Tensor[], B = T> implements Iterable<B>, AsyncIterable<B> {
  readonly dataset: Dataset<T>;
  readonly batchSize: number;
  readonly shuffle: boolean;
  readonly dropLast: boolean;
  readonly collateFn: (batch: T[]) => B;

  constructor(dataset: Dataset<T>, options: DataLoaderOptions<T, B> = {}) {
    this.dataset = dataset;
    this.batchSize = options.batchSize ?? 1;
    this.shuffle = options.shuffle ?? false;
    this.dropLast = options.dropLast ?? false;
    this.collateFn = options.collateFn ?? (defaultCollate as (batch: T[]) => B);
    if (this.batchSize < 1) {
      throw new RangeError('batchSize must be >= 1');
    }
  }

  get length(): number {
    const n = this.dataset.length;
    return this.dropLast ? Math.floor(n / this.batchSize) : Math.ceil(n / this.batchSize);
  }

  *[Symbol.iterator](): Iterator<B> {
    const n = this.dataset.length;
    const indices = Array.from({ length: n }, (_, i) => i);
    if (this.shuffle) {
      for (let i = indices.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [indices[i], indices[j]] = [indices[j]!, indices[i]!];
      }
    }

    for (let start = 0; start < n; start += this.batchSize) {
      const end = Math.min(start + this.batchSize, n);
      if (this.dropLast && end - start < this.batchSize) break;
      const items: T[] = [];
      for (let idx = start; idx < end; idx++) {
        items.push(this.dataset.getItem(indices[idx]!));
      }
      yield this.collateFn(items);
    }
  }

  async *[Symbol.asyncIterator](): AsyncIterator<B> {
    for (const batch of this) {
      yield batch;
    }
  }
}
