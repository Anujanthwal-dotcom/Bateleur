import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { NativeAddon } from './types.js';

function getCurrentDir(): string {
  if (typeof __dirname === 'string') {
    return __dirname;
  }
  return dirname(fileURLToPath(import.meta.url));
}

function getLoaderRequire(): NodeRequire {
  return createRequire(import.meta.url);
}

function findNativeAddonPath(): string {
  const candidates = [
    'build/Release/node_torch.node',
    'build/Debug/node_torch.node',
    `prebuilds/${process.platform}-${process.arch}/node_torch.node`,
  ];
  let dir = getCurrentDir();
  for (let i = 0; i < 6; i++) {
    for (const rel of candidates) {
      const full = join(dir, rel);
      if (existsSync(full)) {
        return full;
      }
    }
    if (existsSync(join(dir, 'package.json'))) {
      break;
    }
    const parent = resolve(dir, '..');
    if (parent === dir) break;
    dir = parent;
  }
  throw new Error(
    'Unable to locate native addon node_torch.node (checked build/Release and build/Debug). ' +
      'Run "pnpm run setup:libtorch && pnpm run build:native" first.'
  );
}

let cachedAddon: NativeAddon | null = null;

export function getNative(): NativeAddon {
  if (!cachedAddon) {
    const addonPath = findNativeAddonPath();
    const req = getLoaderRequire();
    cachedAddon = req(addonPath) as NativeAddon;
  }
  return cachedAddon;
}
