#!/usr/bin/env node
import { existsSync, mkdirSync, rmSync, writeFileSync, createWriteStream } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const LIBTORCH_CACHE_DIR = join(ROOT, '.libtorch');
const DEFAULT_LIBTORCH_DIR = join(LIBTORCH_CACHE_DIR, 'libtorch');
const VERSION = process.env.LIBTORCH_VERSION || '2.5.1';
const DEVICE_PREF = (process.env.NODE_TORCH_DEVICE || 'cpu').toLowerCase();
const CUDA_TAG = process.env.LIBTORCH_CUDA || 'cu124';

function hasTorchConfig(dir) {
  return Boolean(dir) && existsSync(join(dir, 'share', 'cmake', 'Torch', 'TorchConfig.cmake'));
}

function detectPythonTorch() {
  try {
    const out = execFileSync(
      'python3',
      ['-c', 'import torch; print(torch.utils.cmake_prefix_path)'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }
    ).trim();
    if (out) {
      // torch.utils.cmake_prefix_path points to <torch>/share/cmake; TorchConfig.cmake is inside Torch/
      const torchRoot = resolve(out, '..', '..');
      if (hasTorchConfig(torchRoot)) return torchRoot;
    }
  } catch {
    // python torch not installed
  }
  return null;
}

function hasCommand(cmd) {
  try {
    execFileSync('which', [cmd], { stdio: 'ignore' });
    return true;
  } catch {
    return false;
  }
}

function resolveDownloadSpec() {
  let device = DEVICE_PREF;
  if (device === 'auto') {
    device = hasCommand('nvcc') ? 'cuda' : 'cpu';
  }
  const platform = process.platform;
  const arch = process.arch;

  if (platform === 'linux' && arch === 'x64') {
    if (device === 'cuda') {
      return {
        device,
        url: `https://download.pytorch.org/libtorch/${CUDA_TAG}/libtorch-cxx11-abi-shared-with-deps-${VERSION}%2B${CUDA_TAG}.zip`,
      };
    }
    return {
      device: 'cpu',
      url: `https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-${VERSION}%2Bcpu.zip`,
    };
  }

  if (platform === 'darwin' && arch === 'arm64') {
    return {
      device: 'cpu',
      url: `https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-${VERSION}.zip`,
    };
  }

  if (platform === 'win32' && arch === 'x64') {
    if (device === 'cuda') {
      return {
        device,
        url: `https://download.pytorch.org/libtorch/${CUDA_TAG}/libtorch-win-shared-with-deps-${VERSION}%2B${CUDA_TAG}.zip`,
      };
    }
    return {
      device: 'cpu',
      url: `https://download.pytorch.org/libtorch/cpu/libtorch-win-shared-with-deps-${VERSION}%2Bcpu.zip`,
    };
  }

  throw new Error(
    `Unsupported platform/arch for automatic LibTorch download: ${platform}/${arch}. ` +
      'Please download LibTorch manually and set LIBTORCH_PATH.'
  );
}

async function downloadFile(url, destPath) {
  console.log(`[node-torch] Downloading LibTorch from ${url} ...`);
  const res = await fetch(url, { redirect: 'follow' });
  if (!res.ok || !res.body) {
    throw new Error(`Failed to download LibTorch (${res.status} ${res.statusText}): ${url}`);
  }
  const totalBytes = Number(res.headers.get('content-length') || 0);
  let downloaded = 0;
  let lastLoggedPct = -10;

  const reader = Readable.fromWeb(res.body);
  reader.on('data', (chunk) => {
    downloaded += chunk.length;
    if (totalBytes > 0) {
      const pct = Math.floor((downloaded / totalBytes) * 100);
      if (pct >= lastLoggedPct + 10) {
        lastLoggedPct = pct;
        console.log(
          `[node-torch] Download progress: ${pct}% (${(downloaded / 1048576).toFixed(1)} MB / ${(totalBytes / 1048576).toFixed(1)} MB)`
        );
      }
    }
  });

  await pipeline(reader, createWriteStream(destPath));
}

function extractZip(zipPath, targetDir) {
  console.log(`[node-torch] Extracting ${zipPath} to ${targetDir} ...`);
  if (hasCommand('unzip')) {
    execFileSync('unzip', ['-q', '-o', zipPath, '-d', targetDir], { stdio: 'inherit' });
    return;
  }
  if (process.platform === 'win32') {
    execFileSync(
      'powershell',
      [
        '-NoProfile',
        '-Command',
        `Expand-Archive -Path "${zipPath}" -DestinationPath "${targetDir}" -Force`,
      ],
      { stdio: 'inherit' }
    );
    return;
  }
  execFileSync('python3', ['-m', 'zipfile', '-e', zipPath, targetDir], { stdio: 'inherit' });
}

export function resolveLibTorchPath() {
  const envPath = process.env.LIBTORCH_PATH;
  if (envPath) {
    const abs = resolve(envPath);
    if (!hasTorchConfig(abs)) {
      throw new Error(`LIBTORCH_PATH=${abs} does not contain share/cmake/Torch/TorchConfig.cmake`);
    }
    return abs;
  }

  if (hasTorchConfig(DEFAULT_LIBTORCH_DIR)) {
    return DEFAULT_LIBTORCH_DIR;
  }

  const pyTorch = detectPythonTorch();
  if (pyTorch) {
    return pyTorch;
  }

  return null;
}

async function main() {
  const existing = resolveLibTorchPath();
  if (existing) {
    console.log(`[node-torch] Using existing LibTorch at: ${existing}`);
    return;
  }

  mkdirSync(LIBTORCH_CACHE_DIR, { recursive: true });
  const spec = resolveDownloadSpec();
  const zipPath = join(LIBTORCH_CACHE_DIR, `libtorch-${VERSION}-${spec.device}.zip`);

  await downloadFile(spec.url, zipPath);
  if (existsSync(DEFAULT_LIBTORCH_DIR)) {
    rmSync(DEFAULT_LIBTORCH_DIR, { recursive: true, force: true });
  }
  extractZip(zipPath, LIBTORCH_CACHE_DIR);
  rmSync(zipPath, { force: true });

  if (!hasTorchConfig(DEFAULT_LIBTORCH_DIR)) {
    throw new Error(
      `Extraction completed, but TorchConfig.cmake not found in ${DEFAULT_LIBTORCH_DIR}`
    );
  }

  writeFileSync(
    join(LIBTORCH_CACHE_DIR, '.manifest.json'),
    JSON.stringify(
      {
        version: VERSION,
        device: spec.device,
        url: spec.url,
        installedAt: new Date().toISOString(),
      },
      null,
      2
    )
  );
  console.log(`[node-torch] LibTorch ready at: ${DEFAULT_LIBTORCH_DIR}`);
}

const isMain = process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  main().catch((err) => {
    console.error('[node-torch] setup:libtorch failed:', err);
    process.exit(1);
  });
}
