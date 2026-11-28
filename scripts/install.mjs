#!/usr/bin/env node
import { execFileSync } from 'node:child_process';
import { createWriteStream, existsSync, mkdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const platformArch = `${process.platform}-${process.arch}`;
const prebuildDir = join(ROOT, 'prebuilds', platformArch);
const candidates = [
  join(ROOT, 'build', 'Release', 'node_torch.node'),
  join(ROOT, 'build', 'Debug', 'node_torch.node'),
  join(prebuildDir, 'node_torch.node'),
];

if (process.env.NODE_TORCH_SKIP_INSTALL === '1' || candidates.some((p) => existsSync(p))) {
  process.exit(0);
}

function resolvePrebuildUrl() {
  if (process.env.NODE_TORCH_PREBUILD_URL) {
    return process.env.NODE_TORCH_PREBUILD_URL;
  }
  const pkg = JSON.parse(readFileSync(join(ROOT, 'package.json'), 'utf8'));
  const repoUrl = typeof pkg.repository === 'string' ? pkg.repository : pkg.repository?.url || '';
  const match = repoUrl.match(/github\.com[:/]([^/]+\/[^/.]+?)(?:\.git)?$/i);
  if (!match || match[1].includes('<YOUR_GITHUB_USERNAME>')) {
    return null;
  }
  const version = pkg.version;
  return `https://github.com/${match[1]}/releases/download/v${version}/node-torch-v${version}-${platformArch}.tar.gz`;
}

async function downloadAndExtractPrebuild(url) {
  console.log(`[node-torch] Downloading prebuild for ${platformArch} from ${url} ...`);
  const res = await fetch(url, { redirect: 'follow' });
  if (!res.ok || !res.body) {
    throw new Error(`HTTP ${res.status} ${res.statusText}`);
  }
  const tmpArchive = join(tmpdir(), `node-torch-${platformArch}-${Date.now()}.tar.gz`);
  try {
    await pipeline(Readable.fromWeb(res.body), createWriteStream(tmpArchive));
    mkdirSync(prebuildDir, { recursive: true });
    execFileSync('tar', ['-xzf', tmpArchive, '-C', prebuildDir], { stdio: 'inherit' });
  } finally {
    rmSync(tmpArchive, { force: true });
  }
  if (!existsSync(join(prebuildDir, 'node_torch.node'))) {
    throw new Error(`Extracted prebuild is missing node_torch.node in ${prebuildDir}`);
  }
  console.log(`[node-torch] Prebuild installed at ${prebuildDir}`);
}

async function main() {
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
    return;
  }

  const url = resolvePrebuildUrl();
  if (url) {
    try {
      await downloadAndExtractPrebuild(url);
      return;
    } catch (err) {
      console.warn(
        `[node-torch] Prebuild download failed (${err instanceof Error ? err.message : String(err)}).`
      );
    }
  }

  console.log(
    `[node-torch] No prebuilt binary installed for ${platformArch}. ` +
      'Run "pnpm run setup:libtorch && pnpm run build" (or set NODE_TORCH_BUILD_FROM_SOURCE=1) to build locally.'
  );
}

main().catch((err) => {
  console.error('[node-torch] install script error:', err);
  process.exit(1);
});
