<div align="center">

<img src="assets/logo.png" alt="Bateleur logo" width="144" />

# Bateleur

**PyTorch for Node.js & TypeScript — powered directly by LibTorch 2.5.1 via native N-API bindings.**

[![CI](https://github.com/Anujanthwal-dotcom/Bateleur/actions/workflows/ci.yml/badge.svg)](https://github.com/Anujanthwal-dotcom/Bateleur/actions/workflows/ci.yml)
[![npm version](https://img.shields.io/npm/v/bateleur?color=ee4c2c)](https://www.npmjs.com/package/bateleur)
[![Node.js >= 20](https://img.shields.io/badge/node-%3E%3D20-339933)](https://nodejs.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

_Named after the African [bateleur eagle](https://en.wikipedia.org/wiki/Bateleur) — a sharp-eyed predator of pythons and snakes._

</div>

---

## Install

```bash
npm install bateleur
# or
pnpm add bateleur
```

Prebuilt native binaries (bundling `bateleur.node` and LibTorch runtime libraries — no Python or C++ compiler required) are downloaded automatically during install for:

- **Linux** (`x64`)
- **macOS** (`arm64`)
- **Windows** (`x64`)

> **Using `pnpm` v10+?** Approve the install script if prompted (`pnpm approve-builds`) so the prebuilt binary is downloaded.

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

---

## What's Included

| Module                           | Highlights                                                                                                                                                                |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Tensors & Autograd**           | `tensor`, `zeros`, `ones`, `randn`, `cat`, `stack`, `where`, broadcasting, `.index()` / `.indexPut_()`, `TypedArray` interop, `.backward()`, `torch.noGrad`, `tidy`       |
| **`bateleur/nn`**                | Callable `Module`, `Linear`, `Conv1d`/`2d`/`3d`, pooling, `BatchNorm`/`GroupNorm`/`RMSNorm`/`LayerNorm`, `LSTM`/`GRU`, `MultiheadAttention`, `TransformerEncoder`, losses |
| **`bateleur/optim`**             | `SGD`, `Adam`, `AdamW`, plus `StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`, `LinearLR`, `OneCycleLR`, and `ReduceLROnPlateau`                             |
| **`torch.linalg` & `torch.fft`** | `svd`, `qr`, `eigh`, `cholesky`, `inv`, `pinv`, `solve`, `det`, `norm`, `fft` / `ifft`, `rfft` / `irfft`, `fft2` / `rfft2` with `complex64`/`complex128`                  |
| **`bateleur/utils/data`**        | `Dataset`, `TensorDataset`, `Subset`, `randomSplit`, and sync/async iterable `DataLoader`                                                                                 |
| **Serialization & JIT**          | LibTorch pickle checkpoints (`torch.save` / `torch.load`) and TorchScript (`torch.jit.script` / `torch.jit.load`)                                                         |

---

## Coming from Python PyTorch

1. **Method calls instead of operators**: Use `.add()`, `.mul()`, `.matmul()`, `.index(...)`, `torch.noGrad(() => ...)`, and `camelCase` names (`requiresGrad`, `zeroGrad`, `stateDict`, `loadStateDict`).
2. **Explicit float dtypes**: In JS, `1.0 === 1`, so `torch.tensor([1, 2])` infers `int64` (unless `requiresGrad: true`). Pass `{ dtype: torch.float32 }` for whole-number float tensors.
3. **Eager tensor cleanup**: Wrap tight training loops in `torch.tidy(() => ...)` or call `.dispose()` (or `using`) to release off-heap LibTorch memory immediately.

---

<details>
<summary><strong>Building from Source, CUDA &amp; Development Scripts</strong></summary>

### Prerequisites (Source Builds Only)

- **Node.js** >= 20, **pnpm**, **CMake** >= 3.18, and a **C++17** compiler (`g++` / `clang++` / MSVC)

### Build Commands

```bash
pnpm install
pnpm run setup:libtorch           # Downloads LibTorch 2.5.1 (or reuses LIBTORCH_PATH / Python torch)
pnpm run build                    # Builds native C++ addon + ESM/CJS/DTS bundles
pnpm run build:native             # Builds only the native C++ addon (auto-clears stale CMake caches)
pnpm run build:native -- --clean  # Forces a clean native rebuild from scratch
pnpm run build:ts                 # Builds only the ESM/CJS/DTS TypeScript bundles
```

### CUDA / Custom LibTorch

```bash
BATELEUR_DEVICE=cuda LIBTORCH_CUDA=cu124 BATELEUR_BUILD_FROM_SOURCE=1 npm install bateleur
# or point directly to an existing LibTorch install
LIBTORCH_PATH=/path/to/libtorch pnpm run build:native
```

### Examples & Checks

| Command                        | Description                                               |
| ------------------------------ | --------------------------------------------------------- |
| `pnpm run example`             | Run the 3-class MLP training example                      |
| `pnpm run example:transformer` | Run the causal Transformer language-model example         |
| `pnpm run stage:prebuild`      | Stage relocatable binary + runtime libs into `prebuilds/` |
| `pnpm test`                    | Run Vitest unit & integration suite                       |
| `pnpm run typecheck`           | Run `tsc --noEmit`                                        |
| `pnpm run lint`                | Run ESLint across the repository                          |
| `pnpm run format:check`        | Check formatting with Prettier                            |

</details>

---

## License

[MIT](LICENSE) © Anuj Anthwal
