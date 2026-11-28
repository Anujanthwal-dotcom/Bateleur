import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { delimiter, dirname, join, resolve } from 'node:path';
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
    'Unable to locate native addon node_torch.node (checked build/Release, build/Debug, and prebuilds/). ' +
      'Run "pnpm run setup:libtorch && pnpm run build:native" first.'
  );
}

function prependWin32DllPath(addonPath: string): void {
  if (process.platform !== 'win32') return;
  const libDir = join(dirname(addonPath), 'lib');
  if (existsSync(libDir)) {
    const current = process.env.PATH ?? '';
    if (!current.split(delimiter).includes(libDir)) {
      process.env.PATH = current ? `${libDir}${delimiter}${current}` : libDir;
    }
  }
}

let cachedAddon: NativeAddon | null = null;

export function getNative(): NativeAddon {
  if (!cachedAddon) {
    const addonPath = findNativeAddonPath();
    prependWin32DllPath(addonPath);
    const req = getLoaderRequire();
    cachedAddon = req(addonPath) as NativeAddon;
  }
  return cachedAddon;
}
