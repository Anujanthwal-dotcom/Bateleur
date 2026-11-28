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
  join(ROOT, 'build', 'Release', 'bateleur.node'),
  join(ROOT, 'build', 'Debug', 'bateleur.node'),
  join(prebuildDir, 'bateleur.node'),
];

if (process.env.BATELEUR_SKIP_INSTALL === '1' || candidates.some((p) => existsSync(p))) {
  process.exit(0);
}

function resolvePrebuildUrl() {
  if (process.env.BATELEUR_PREBUILD_URL) {
    return process.env.BATELEUR_PREBUILD_URL;
  }
  const pkg = JSON.parse(readFileSync(join(ROOT, 'package.json'), 'utf8'));
  const repoUrl = typeof pkg.repository === 'string' ? pkg.repository : pkg.repository?.url || '';
  const match = repoUrl.match(/github\.com[:/]([^/]+\/[^/.]+?)(?:\.git)?$/i);
  if (!match || match[1].includes('<YOUR_GITHUB_USERNAME>')) {
    return null;
  }
  const version = pkg.version;
  const ext = process.platform === 'win32' ? 'zip' : 'tar.gz';
  return `https://github.com/${match[1]}/releases/download/v${version}/bateleur-v${version}-${platformArch}.${ext}`;
}

function extractPrebuildArchive(archivePath, destDir, isZip) {
  if (!isZip) {
    execFileSync('tar', ['-xzf', archivePath, '-C', destDir], { stdio: 'inherit' });
    return;
  }
  if (process.platform === 'win32') {
    const escapedSrc = archivePath.replace(/'/g, "''");
    const escapedDest = destDir.replace(/'/g, "''");
    execFileSync(
      'powershell',
      [
        '-NoProfile',
        '-Command',
        `Expand-Archive -LiteralPath '${escapedSrc}' -DestinationPath '${escapedDest}' -Force`,
      ],
      { stdio: 'inherit' }
    );
    return;
  }
  execFileSync('unzip', ['-q', '-o', archivePath, '-d', destDir], { stdio: 'inherit' });
}

async function downloadAndExtractPrebuild(url) {
  console.log(`[bateleur] Downloading prebuild for ${platformArch} from ${url} ...`);
  const res = await fetch(url, { redirect: 'follow' });
  if (!res.ok || !res.body) {
    throw new Error(`HTTP ${res.status} ${res.statusText}`);
  }
  const isZip = url.split('?')[0].toLowerCase().endsWith('.zip');
  const tmpArchive = join(
    tmpdir(),
    `bateleur-${platformArch}-${Date.now()}.${isZip ? 'zip' : 'tar.gz'}`
  );
  try {
    await pipeline(Readable.fromWeb(res.body), createWriteStream(tmpArchive));
    mkdirSync(prebuildDir, { recursive: true });
    extractPrebuildArchive(tmpArchive, prebuildDir, isZip);
  } finally {
    rmSync(tmpArchive, { force: true });
  }
  if (!existsSync(join(prebuildDir, 'bateleur.node'))) {
    throw new Error(`Extracted prebuild is missing bateleur.node in ${prebuildDir}`);
  }
  console.log(`[bateleur] Prebuild installed at ${prebuildDir}`);
}

async function main() {
  if (process.env.BATELEUR_BUILD_FROM_SOURCE === '1') {
    console.log('[bateleur] Building native addon from source...');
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
        `[bateleur] Prebuild download failed (${err instanceof Error ? err.message : String(err)}).`
      );
    }
  }

  console.log(
    `[bateleur] No prebuilt binary installed for ${platformArch}. ` +
      'Run "pnpm run setup:libtorch && pnpm run build" (or set BATELEUR_BUILD_FROM_SOURCE=1) to build locally.'
  );
}

main().catch((err) => {
  console.error('[bateleur] install script error:', err);
  process.exit(1);
});
