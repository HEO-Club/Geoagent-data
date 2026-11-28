import assert from 'node:assert/strict';
import test from 'node:test';
import path from 'node:path';
import {tmpdir} from 'node:os';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {fileURLToPath} from 'node:url';
import {mkdtemp, writeFile, rm} from 'node:fs/promises';

const cli = fileURLToPath(new URL('../evaluate-case.mjs', import.meta.url));
const runCli = promisify(execFile);

test('manifest CLI preserves missing targets, checks image order and filters source matches', async t => {
  const dir = await mkdtemp(path.join(tmpdir(), 'geoagent-manifest-'));
  t.after(() => rm(dir, {recursive:true, force:true}));
  const save = (name, json) => writeFile(path.join(dir, name), JSON.stringify(json));
  const invoke = () => runCli(process.execPath, [cli, '--manifest=cases.json'], {cwd:dir});
  const sourceVideo = 'BV1CDtizwEhE';
  const reference = {administrativeArea:{country:'JP'}, sourceVideo};
  const imageHashes = ['a'.repeat(64), 'b'.repeat(64)];
  const cases = [
    {id:'public-park', imageCount:2, imageHashes, runFile:'park.json', reference},
    {id:'public-square', imageCount:2, imageHashes, runFile:'square.json', reference},
    {id:'missing', imageCount:1, runFile:'missing.json', reference},
  ];
  for (const [row, bvids] of [[cases[0], []], [cases[1], [sourceVideo]]]) {
    await save(row.runFile, {
      id:row.id, mode:'live', status:'completed', imageCount:2, imageHashes, searchAuditVersion:1,
      result:{administrativeArea:{country:'JP'}},
      events:[
        {seq:1, type:'tool', id:'search', name:'web_search__keyword_search', status:'running'},
        {seq:2, type:'tool', id:'search', name:'web_search__keyword_search', status:'completed',
          searchTrace:{resultCount:1, bvids, videoHosts:[]}},
        {seq:3, type:'done', status:'completed'},
      ],
    });
  }
  await save('cases.json', {cases});
  const report = JSON.parse((await invoke()).stdout);
  assert.equal(report.cases.length, 3);
  assert.equal(report.coverage.multiple.listed, 2);
  assert.equal(report.coverage.multiple.completed, 2);
  assert.equal(report.coverage.single.listed, 1);
  assert.equal(report.coverage.single.missing, 1);
  assert.deepEqual(report.coverage.single.levels.country, {labelled:1, scored:0, matched:0});
  assert.equal(report.cases[1].audit.status, 'source_match');
  assert.equal(report.screenedSubset.multiple.listed, 1);
  assert.equal(report.screenedSubset.multiple.audit.no_known_match_in_observed_results, 1);

  await save('cases.json', {cases:[{...cases[0], imageHashes:[...imageHashes].reverse()}]});
  await assert.rejects(invoke(), error => error.code === 1 && error.stderr.includes('输入图像与清单不一致'));

  await writeFile(path.join(dir, 'missing.json'), 'broken json');
  await save('cases.json', {cases:[cases[2]]});
  await assert.rejects(invoke(), error => error.code === 1 && error.stderr.includes('SyntaxError'));
});
