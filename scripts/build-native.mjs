#!/usr/bin/env node
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { resolveLibTorchPath } from './setup-libtorch.mjs';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const libtorchPath = resolveLibTorchPath();

if (!libtorchPath) {
  console.error(
    '[bateleur] LibTorch not found. Run "pnpm run setup:libtorch" first or set LIBTORCH_PATH.'
  );
  process.exit(1);
}

const isDebug = process.argv.includes('--debug');
const buildType = isDebug ? 'Debug' : 'Release';
const localNodeInclude = resolve(dirname(process.execPath), '..', 'include', 'node');

function hasCommand(cmd) {
  try {
    execFileSync('which', [cmd], { stdio: 'ignore' });
    return true;
  } catch {
    return false;
  }
}

console.log(`[bateleur] Building native addon against LibTorch: ${libtorchPath}`);

if (
  process.platform !== 'win32' &&
  existsSync(join(localNodeInclude, 'node_api.h')) &&
  hasCommand('cmake')
) {
  const buildDir = join(ROOT, 'build', buildType);
  mkdirSync(buildDir, { recursive: true });

  const configureArgs = [
    '-S',
    ROOT,
    '-B',
    buildDir,
    `-DCMAKE_BUILD_TYPE=${buildType}`,
    `-DCMAKE_PREFIX_PATH=${libtorchPath}`,
    `-DCMAKE_JS_INC=${localNodeInclude}`,
    `-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=${buildDir}`,
  ];
  if (hasCommand('ninja')) {
    configureArgs.push('-G', 'Ninja');
  }

  execFileSync('cmake', configureArgs, { cwd: ROOT, stdio: 'inherit' });
  execFileSync('cmake', ['--build', buildDir, '--parallel'], { cwd: ROOT, stdio: 'inherit' });
} else {
  const req = createRequire(import.meta.url);
  const cmakeJsEntry = join(dirname(req.resolve('cmake-js/package.json')), 'bin', 'cmake-js');
  const args = [cmakeJsEntry, 'compile', `--CDCMAKE_PREFIX_PATH=${libtorchPath}`];
  if (isDebug) {
    args.push('--debug');
  }
  execFileSync(process.execPath, args, {
    cwd: ROOT,
    stdio: 'inherit',
    env: {
      ...process.env,
      CMAKE_PREFIX_PATH: libtorchPath,
    },
  });
}
