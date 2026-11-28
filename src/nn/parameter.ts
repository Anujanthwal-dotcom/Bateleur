import { getNative } from '../native.js';
import { Tensor } from '../tensor.js';
import type { TensorData, TensorOptions } from '../types.js';

export class Parameter extends Tensor {
  constructor(data: Tensor | TensorData, requiresGrad = true, options?: TensorOptions) {
    if (data instanceof Tensor) {
      const detached = data.detach();
      detached.requiresGrad_(requiresGrad);
      super(detached._raw);
    } else {
      const raw = getNative().tensor(data, {
        dtype: 'float32',
        ...options,
        requiresGrad,
      });
      super(raw);
    }
  }
}
