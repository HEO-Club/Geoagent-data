import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { findWindowsNativeCodex } from '../lib/codex.mjs';

test('Windows npm shims resolve to the package native executable without invoking cmd', async t => {
  const root = await mkdtemp(path.join(tmpdir(), 'geoagent-codex-discovery-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const exe = path.join(root, 'node_modules', '@openai', 'codex', 'node_modules', '@openai', 'codex-win32-x64', 'vendor', 'x86_64-pc-windows-msvc', 'codex', 'codex.exe');
  await mkdir(path.dirname(exe), { recursive: true });
  await writeFile(exe, 'synthetic test executable; never run');
  assert.equal(findWindowsNativeCodex(path.join(root, 'codex.cmd')), exe);
  assert.equal(findWindowsNativeCodex(path.join(root, 'codex.ps1')), exe);
});

test('missing Windows npm native executable is reported without scanning unrelated paths', async t => {
  const root = await mkdtemp(path.join(tmpdir(), 'geoagent-codex-missing-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  assert.equal(findWindowsNativeCodex(path.join(root, 'codex.cmd')), null);
});
