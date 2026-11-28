# Bateleur (TorchJS)

PyTorch alternative for Node.js & TypeScript (`bateleur` on npm, named after the snake-eating eagle), backed directly by **LibTorch 2.5.1** via native C++ **N-API (`node-addon-api`)** bindings.

## Install

```bash
pnpm add bateleur
```

## Features

- **Tensors & Math**: `tensor`, `zeros`, `ones`, `randn`, `arange`, `linspace`, `eye`, `cat`, `stack`, `where`, broadcasting, `matmul`/`mm`/`bmm`/`dot`, reductions, trig/math ops, multi-axis `.index()` / `.indexPut_()`, `TypedArray` and nested array interop.
- **Autograd**: `requiresGrad`, `.backward()`, `.grad`, `.detach()`, `.retainGrad()`, `torch.noGrad(...)`, `torch.enableGrad(...)`, and `torch.tidy(...)` scope cleanup.
- **Neural Networks (`torch.nn` / `bateleur/nn`)**: Callable `Module` (`model(x)` & `model.forward(x)`), `Parameter`, `Sequential`, `ModuleList`, `Linear`, `Conv1d`/`Conv2d`/`Conv3d`, `MaxPool1d`/`2d`, `AvgPool1d`/`2d`, `AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`, `Flatten`, `BatchNorm1d`/`2d`, `GroupNorm`, `RMSNorm`, `LayerNorm`, `Dropout`, `Embedding`, `LSTM`/`GRU`/`LSTMCell`/`GRUCell`, `MultiheadAttention`, `TransformerEncoderLayer`, `TransformerEncoder`, activations, losses (`MSELoss`, `CrossEntropyLoss`, `NLLLoss`, `BCEWithLogitsLoss`), `nn.init`, `nn.functional`, and `nn.utils` (`clipGradNorm_`, `clipGradValue_`).
- **Optimizers & LR Schedulers (`torch.optim` / `bateleur/optim`)**: `SGD`, `Adam`, `AdamW`, `StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`, `LinearLR`, `OneCycleLR`, and `ReduceLROnPlateau`.
- **Linear Algebra & FFT**: `torch.linalg` (`svd`, `qr`, `eigh`, `cholesky`, `inv`, `pinv`, `solve`, `det`, `slogdet`, `norm`, `matrixRank`) and `torch.fft` (`fft`, `ifft`, `rfft`, `irfft`, `fft2`, `ifft2`, `rfft2`, `irfft2`) with `complex64`/`complex128`.
- **Data Utilities (`torch.utils.data` / `bateleur/utils/data`)**: `Dataset`, `TensorDataset`, `Subset`, `randomSplit`, `DataLoader` (sync & async iteration).
- **Serialization & TorchScript JIT**: `torch.save` / `torch.load` (LibTorch pickle `.pt` format) and `torch.jit.load` / `torch.jit.script` (`ScriptModule`).

---

## Prerequisites

- **Node.js** >= 20
- **pnpm** (recommended) or npm
- **CMake** >= 3.18 & a **C++17** compiler (`g++` / `clang++` / MSVC)

---

## Setup & Build

```bash
# 1. Install JS/TS dependencies
pnpm install

# 2. Download LibTorch 2.5.1 (CPU by default) into .libtorch/
pnpm run setup:libtorch

# 3. Build native C++ addon + TypeScript ESM/CJS/DTS bundles
pnpm run build
```

### CUDA / Custom LibTorch Options

- Use CUDA LibTorch:
  ```bash
  TORCHJS_DEVICE=cuda LIBTORCH_CUDA=cu124 pnpm run setup:libtorch
  ```
- Or point to an existing LibTorch installation:
  ```bash
  LIBTORCH_PATH=/path/to/libtorch pnpm run build:native
  ```

---

## Quickstart

```ts
import torch, { nn, optim, Tensor } from 'bateleur';
import { DataLoader, TensorDataset } from 'bateleur/utils/data';

class MLP extends nn.Module {
  net: nn.Sequential;

  constructor() {
    super();
    this.net = new nn.Sequential(new nn.Linear(2, 16), new nn.ReLU(), new nn.Linear(16, 2));
  }

  forward(x: Tensor): Tensor {
    return this.net(x);
  }
}

torch.manualSeed(42);
const x = torch.tensor(
  [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
  ],
  { dtype: torch.float32 }
);
const y = torch.tensor([0, 1, 1, 0], { dtype: torch.int64 });
const loader = new DataLoader(new TensorDataset(x, y), { batchSize: 4, shuffle: true });

const model = new MLP();
const criterion = new nn.CrossEntropyLoss();
const optimizer = new optim.AdamW(model.parameters(), { lr: 0.05 });

for (let epoch = 0; epoch < 100; epoch++) {
  for (const [bx, by] of loader) {
    optimizer.zeroGrad();
    const loss = criterion(model(bx!), by!);
    loss.backward();
    nn.utils.clipGradNorm_(model.parameters(), 1.0);
    optimizer.step();
  }
}

model.eval();
console.log(torch.noGrad(() => model(x).argmax(1).toArray())); // [0, 1, 1, 0]
```

Run the included examples:

```bash
pnpm run example             # 3-class MLP classifier
pnpm run example:transformer # Mini GPT-style causal Transformer LM
```

---

## Differences vs. Python PyTorch

1. **Method & `camelCase` naming**: JS/TS does not support operator overloading (`+`, `*`, `@`, `a[:, 1:4]`), so use `.add()`, `.mul()`, `.matmul()`, `.index(...)`, `torch.noGrad(() => ...)`, and `camelCase` names (`requiresGrad`, `zeroGrad`, `stateDict`, `loadStateDict`).
2. **Whole-number float literals**: In JS, `1.0 === 1`. `torch.tensor([1, 2])` infers `int64` (unless `requiresGrad: true` is passed, which promotes to `float32`). Pass `{ dtype: torch.float32 }` explicitly for float tensors initialized with whole numbers.
3. **Memory management**: Although `AdjustExternalMemory` notifies V8 of off-heap tensor sizes, wrapping tight training steps in `torch.tidy(() => ...)` or using `.dispose()` / `using` eagerly frees temporary tensors.

---

## Scripts

| Command                   | Description                                               |
| ------------------------- | --------------------------------------------------------- |
| `pnpm run setup:libtorch` | Resolve or download LibTorch into `.libtorch/`            |
| `pnpm run build:native`   | Compile `build/Release/torchjs.node` via CMake            |
| `pnpm run build:ts`       | Bundle ESM, CJS, and `.d.ts` files via `tsup`             |
| `pnpm run build`          | Build both native addon and TypeScript package            |
| `pnpm run stage:prebuild` | Stage relocatable binary + runtime libs into `prebuilds/` |
| `pnpm test`               | Run Vitest unit & integration test suite                  |
| `pnpm run typecheck`      | Run `tsc --noEmit`                                        |
| `pnpm run lint`           | Run ESLint across the repository                          |
| `pnpm run format:check`   | Check formatting with Prettier                            |
