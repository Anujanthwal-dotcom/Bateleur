import { Tensor } from '../../tensor.js';

export abstract class Dataset<T = Tensor[]> {
  abstract get length(): number;
  abstract getItem(index: number): T;
}

export class TensorDataset extends Dataset<Tensor[]> {
  readonly tensors: Tensor[];

  constructor(...tensors: Tensor[]) {
    super();
    if (tensors.length === 0) {
      throw new Error('TensorDataset requires at least one tensor');
    }
    const len = tensors[0]!.shape[0]!;
    for (const t of tensors) {
      if (t.shape[0] !== len) {
        throw new RangeError('Size mismatch between tensors in TensorDataset');
      }
    }
    this.tensors = tensors;
  }

  get length(): number {
    return this.tensors[0]!.shape[0]!;
  }

  getItem(index: number): Tensor[] {
    return this.tensors.map((t) => t.select(0, index));
  }
}

export class Subset<T> extends Dataset<T> {
  readonly dataset: Dataset<T>;
  readonly indices: number[];

  constructor(dataset: Dataset<T>, indices: number[]) {
    super();
    this.dataset = dataset;
    this.indices = indices;
  }

  get length(): number {
    return this.indices.length;
  }

  getItem(index: number): T {
    return this.dataset.getItem(this.indices[index]!);
  }
}

export function randomSplit<T>(dataset: Dataset<T>, lengths: number[]): Array<Subset<T>> {
  const total = dataset.length;
  const sum = lengths.reduce((a, b) => a + b, 0);
  if (sum !== total) {
    throw new RangeError(`Sum of input lengths (${sum}) does not equal dataset length (${total})`);
  }
  const indices = Array.from({ length: total }, (_, i) => i);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [indices[i], indices[j]] = [indices[j]!, indices[i]!];
  }
  const subsets: Array<Subset<T>> = [];
  let offset = 0;
  for (const len of lengths) {
    subsets.push(new Subset(dataset, indices.slice(offset, offset + len)));
    offset += len;
  }
  return subsets;
}
