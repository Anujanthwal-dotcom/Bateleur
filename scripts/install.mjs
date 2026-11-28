#!/usr/bin/env node
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const platformArch = `${process.platform}-${process.arch}`;
const candidates = [
  join(ROOT, 'build', 'Release', 'node_torch.node'),
  join(ROOT, 'build', 'Debug', 'node_torch.node'),
  join(ROOT, 'prebuilds', platformArch, 'node_torch.node'),
];

if (process.env.NODE_TORCH_SKIP_INSTALL === '1' || candidates.some((p) => existsSync(p))) {
  process.exit(0);
}

if (process.env.NODE_TORCH_BUILD_FROM_SOURCE === '1') {
  console.log('[node-torch] Building native addon from source...');
  execFileSync('node', [join(ROOT, 'scripts', 'setup-libtorch.mjs')], {
    cwd: ROOT,
    stdio: 'inherit',
  });
  execFileSync('node', [join(ROOT, 'scripts', 'build-native.mjs')], {
    cwd: ROOT,
    stdio: 'inherit',
  });
} else {
  console.log(
    `[node-torch] No prebuilt binary found for ${platformArch}. ` +
      'Run "pnpm run setup:libtorch && pnpm run build" (or set NODE_TORCH_BUILD_FROM_SOURCE=1) to build locally.'
  );
}
