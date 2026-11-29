#!/usr/bin/env node
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, rmSync } from 'node:fs';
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
const isClean = process.argv.includes('--clean');
const buildType = isDebug ? 'Debug' : 'Release';
const buildDir = join(ROOT, 'build', buildType);
const localNodeInclude = resolve(dirname(process.execPath), '..', 'include', 'node');

function hasCommand(cmd) {
  try {
    execFileSync('which', [cmd], { stdio: 'ignore' });
    return true;
  } catch {
    return false;
  }
}

function readCacheVar(cacheContent, key) {
  const match = cacheContent.match(new RegExp(`^${key}:[^=]*=(.+)$`, 'm'));
  return match ? resolve(match[1].trim()) : null;
}

function prepareBuildDir(targetBuildDir, expectedSourceDir, forceClean) {
  if (forceClean && existsSync(targetBuildDir)) {
    console.log(`[bateleur] Cleaning build directory: ${targetBuildDir}`);
    rmSync(targetBuildDir, { recursive: true, force: true });
    return;
  }

  const cacheFile = join(targetBuildDir, 'CMakeCache.txt');
  if (!existsSync(cacheFile)) return;

  const cacheContent = readFileSync(cacheFile, 'utf8');
  const cachedSource = readCacheVar(cacheContent, 'CMAKE_HOME_DIRECTORY');
  const cachedBuild = readCacheVar(cacheContent, 'CMAKE_CACHEFILE_DIR');
  const sourceMismatch = cachedSource && cachedSource !== resolve(expectedSourceDir);
  const buildMismatch = cachedBuild && cachedBuild !== resolve(targetBuildDir);

  if (sourceMismatch || buildMismatch) {
    console.log(
      `[bateleur] Stale CMake cache detected (cached source: ${cachedSource || 'unknown'}). Cleaning ${targetBuildDir} ...`
    );
    rmSync(targetBuildDir, { recursive: true, force: true });
  }
}

console.log(`[bateleur] Building native addon against LibTorch: ${libtorchPath}`);
prepareBuildDir(buildDir, ROOT, isClean);

if (
  process.platform !== 'win32' &&
  existsSync(join(localNodeInclude, 'node_api.h')) &&
  hasCommand('cmake')
) {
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
