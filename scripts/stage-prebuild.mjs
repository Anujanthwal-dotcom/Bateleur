#!/usr/bin/env node
import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { resolveLibTorchPath } from './setup-libtorch.mjs';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const platformArch = `${process.platform}-${process.arch}`;
const buildDir = join(ROOT, 'build', 'Release');
const outDir = join(ROOT, 'prebuilds', platformArch);
const outLibDir = join(outDir, 'lib');

if (!existsSync(join(buildDir, 'bateleur.node'))) {
  console.error(
    '[bateleur] Native addon not found at build/Release/bateleur.node. Run "pnpm run build:native" first.'
  );
  process.exit(1);
}

const libtorchPath = resolveLibTorchPath();
if (!libtorchPath) {
  console.error('[bateleur] LibTorch path could not be resolved.');
  process.exit(1);
}

rmSync(outDir, { recursive: true, force: true });
mkdirSync(outLibDir, { recursive: true });

// Use cmake --install so INSTALL_RPATH ($ORIGIN:$ORIGIN/lib) strips build-machine absolute paths
const cmakeBuildDir = existsSync(join(buildDir, 'CMakeCache.txt')) ? buildDir : join(ROOT, 'build');
execFileSync('cmake', ['--install', cmakeBuildDir, '--config', 'Release', '--prefix', outDir], {
  cwd: ROOT,
  stdio: 'inherit',
});

const torchLibDir = join(libtorchPath, 'lib');
const skipPattern = /(python|test|\.a$|\.lib$|\.pdb$)/i;
const runtimeExt =
  process.platform === 'win32'
    ? /\.dll$/i
    : process.platform === 'darwin'
      ? /\.dylib$/i
      : /\.so(\.|$)/i;

const copiedLibs = [];
for (const entry of readdirSync(torchLibDir, { withFileTypes: true })) {
  if (!entry.isFile() && !entry.isSymbolicLink()) continue;
  if (!runtimeExt.test(entry.name) || skipPattern.test(entry.name)) continue;
  const src = join(torchLibDir, entry.name);
  const dest = join(outLibDir, entry.name);
  copyFileSync(src, dest);
  copiedLibs.push(entry.name);
}

writeFileSync(
  join(outDir, 'manifest.json'),
  JSON.stringify(
    {
      platform: process.platform,
      arch: process.arch,
      stagedAt: new Date().toISOString(),
      libs: copiedLibs.sort(),
    },
    null,
    2
  )
);

console.log(
  `[bateleur] Staged relocatable prebuild at ${outDir} (${copiedLibs.length} runtime libraries)`
);
