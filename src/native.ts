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
    'build/Release/bateleur.node',
    'build/Debug/bateleur.node',
    `prebuilds/${process.platform}-${process.arch}/bateleur.node`,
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
    'Unable to locate native addon bateleur.node (checked build/Release, build/Debug, and prebuilds/). ' +
      'Run "pnpm run setup:libtorch && pnpm run build:native" first.'
  );
}

function prependWin32DllPath(addonPath: string): void {
  if (process.platform !== 'win32') return;
  const candidates = [
    join(dirname(addonPath), 'lib'),
    resolve(dirname(addonPath), '..', '..', '.libtorch', 'libtorch', 'lib'),
    ...(process.env.LIBTORCH_PATH ? [join(resolve(process.env.LIBTORCH_PATH), 'lib')] : []),
  ];
  const current = process.env.PATH ?? '';
  const parts = current ? current.split(delimiter) : [];
  for (const dir of candidates) {
    if (existsSync(dir) && !parts.includes(dir)) {
      parts.unshift(dir);
    }
  }
  process.env.PATH = parts.join(delimiter);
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
