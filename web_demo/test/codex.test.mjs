import test from 'node:test';
import assert from 'node:assert/strict';
import { buildInstructions, RESULT_SCHEMA, toPublicTool } from '../lib/codex.mjs';
import { makeRedactor, normalizeResult } from '../lib/security.mjs';

const redact = makeRedactor(new URL('./nonexistent-redaction-fixture.env', import.meta.url));
const tool = overrides => ({
  id: 'tool-1', tool: 'web_search__search', status: 'completed', durationMs: 123,
  arguments: { purpose: 'Verify a landmark', query: 'PRIVATE_ARGUMENTS' },
  result: { content: [{ type: 'text', text: JSON.stringify({ ok: true, raw: 'PRIVATE_OBSERVATION' }) }] },
  ...overrides,
});

test('completed video download receipts retain bounded retry evidence without URLs or raw transport details', () => {
  const diagnostics = {retry_count:1, retry_transport:'private.exe', url:'PRIVATE_URL',
    attempts:[{stage:'download', transport_stage:'tls_handshake', error_code:'timeout', retry_transport:'system_curl',
      endpoint_host:'upload.wikimedia.org', request_headers:'PRIVATE_HEADER', retry_count:0}]};
  const item = tool({tool:'video_frame_extract__frame_retrieve',
    result:{content:[{type:'text', text:JSON.stringify({ok:true, diagnostics})}]}});
  assert.deepEqual(toPublicTool(item, true, redact).diagnostics, {retryCount:1, attempts:[{
    stage:'download', transportStage:'tls_handshake', errorCode:'timeout', endpointHost:'upload.wikimedia.org',
    retryCount:0, retryTransport:'system_curl'}]});
  assert.equal(toPublicTool(item, false, redact).diagnostics, undefined);
  assert.equal(toPublicTool({...item, tool:'web_search__search'}, true, redact).diagnostics, undefined);

  const failed = tool({tool:item.tool, result:{content:[{type:'text', text:JSON.stringify({ok:false, diagnostics:{
    stage:'download', transport_stage:'response', retry_count:1, retry_transport:'system_curl', http_status:503,
    endpoint_host:'PRIVATE_HOST', attempts:Array(10).fill({error_code:'tls_eof', url:'PRIVATE_URL'})}})}]}});
  assert.deepEqual(toPublicTool(failed, true, redact).diagnostics, {stage:'download', transportStage:'response',
    retryCount:1, retryTransport:'system_curl', httpStatus:503, attempts:Array(4).fill({errorCode:'tls_eof'})});
});

test('RESULT_SCHEMA is closed, requires the normalized public fields, and permits unknown coordinates', () => {
  const sample = normalizeResult({ location: 'Place', summary: 'Uncertain' });
  assert.equal(RESULT_SCHEMA.type, 'object');
  assert.equal(RESULT_SCHEMA.additionalProperties, false);
  assert.deepEqual([...RESULT_SCHEMA.required].sort(), Object.keys(sample).sort());
  assert.deepEqual(Object.keys(RESULT_SCHEMA.properties).sort(), Object.keys(sample).sort());
  for (const key of ['location', 'summary']) assert.equal(RESULT_SCHEMA.properties[key].type, 'string');
  assert.deepEqual(RESULT_SCHEMA.properties.confidence.enum, ['high', 'medium', 'low', 'unknown']);
  for (const key of ['evidence', 'limitations']) {
    assert.deepEqual(RESULT_SCHEMA.properties[key], { type: 'array', items: { type: 'string' } });
  }
  assert.deepEqual(RESULT_SCHEMA.properties.coordinates.anyOf, [
    { type: 'object', additionalProperties: false, properties: { lat: { type: 'number' }, lon: { type: 'number' } }, required: ['lat', 'lon'] },
    { type: 'null' },
  ]);
});

test('toPublicTool emits only a bounded public projection, never raw arguments or observations', () => {
  const item = tool({ credentials: 'PRIVATE_CREDENTIALS', command: 'PRIVATE_COMMAND',
    reasoning: 'PRIVATE_REASONING', reasoningSummary: 'PRIVATE_REASONING_SUMMARY',
    result: { content: [{ type: 'text', text: JSON.stringify({ ok: true,
      raw: 'PRIVATE_OBSERVATION', reasoning: 'PRIVATE_PAYLOAD_REASONING' }) }] },
  });
  const before = structuredClone(item);
  assert.deepEqual(toPublicTool(item, true, redact), {
    id: 'tool-1', name: 'web_search__search', status: 'completed', purpose: 'Verify a landmark',
    summary: '已取得工具返回，交由 Agent 核验', durationMs: 123,
  });
  const wire = JSON.stringify(toPublicTool(item, true, redact));
  assert.doesNotMatch(wire, /PRIVATE_|arguments|content|credentials|command|reasoning/i);
  assert.deepEqual(item, before);
  assert.equal(toPublicTool(tool({ durationMs: 0 }), true, redact).durationMs, 0);
  assert.equal(toPublicTool(tool({ durationMs: undefined, arguments: undefined }), true, redact).durationMs, null);
  assert.equal(toPublicTool(tool({ arguments: undefined }), true, redact).purpose, '');
});

test('toPublicTool keeps in-progress events running even if a final failure is already present', () => {
  const output = toPublicTool(tool({ status: 'failed', error: { message: 'failure' } }), false, redact);
  assert.equal(output.status, 'running');
  assert.equal(output.summary, '正在调用真实 MCP 工具');
});

test('public tools distinguish discovered coverage from actual delivered pixels', () => {
  const item = payload => tool({ result: { content: [{type:'text', text:JSON.stringify({ok:true,result:payload})}] } });
  assert.match(toPublicTool(item({coverage:true}),true,redact).summary,/尚需截图/);
  assert.match(toPublicTool(item({coverage:false}),true,redact).summary,/本次查询范围/);
  const image = item({});
  image.result.content.push({type:'image',data:'PRIVATE_IMAGE'});
  const output=toPublicTool(image,true,redact);
  assert.match(output.summary,/交付 1 张实际图像/);
  assert.doesNotMatch(JSON.stringify(output),/PRIVATE_IMAGE/);
});

test('toPublicTool marks payload ok:false as failed despite a completed transport status', () => {
  const output = toPublicTool(tool({ result: { content: [
    { type: 'image', data: 'PRIVATE_IMAGE' },
    { type: 'text', text: JSON.stringify({ ok: false, error: 'Provider refused', raw: 'PRIVATE_ERROR_PAYLOAD' }) },
  ] } }), true, redact);
  assert.equal(output.status, 'failed');
  assert.equal(output.summary, 'Provider refused');
  assert.doesNotMatch(JSON.stringify(output), /PRIVATE_/);
});

test('toPublicTool recognizes status/error failures and uses safe fallback summaries', async t => {
  for (const [name, overrides, summary] of [
    ['failed status', { status: 'failed' }, '工具未返回有效结果'],
    ['RPC error', { error: { message: 'RPC refused' } }, 'RPC refused'],
    ['payload error takes precedence', { error: { message: 'RPC refused' }, result: { content: [
      { type: 'text', text: '{"ok":false,"error":"Provider refused"}' },
    ] } }, 'Provider refused'],
    ['payload without error', { result: { content: [{ type: 'text', text: '{"ok":false}' }] } }, '工具未返回有效结果'],
  ]) {
    await t.test(name, () => {
      const output = toPublicTool(tool(overrides), true, redact);
      assert.equal(output.status, 'failed');
      assert.equal(output.summary, summary);
    });
  }
});

test('toPublicTool tolerates missing/non-JSON observations without forwarding their content', () => {
  for (const result of [undefined, {}, { content: [] }, { content: [{ type: 'text', text: 'PRIVATE_NOT_JSON' }] },
    { content: [{ type: 'text', text: 'null' }] }, { content: [{ type: 'image', data: 'PRIVATE_IMAGE' }] }]) {
    const output = toPublicTool(tool({ result }), true, redact);
    assert.equal(output.status, 'completed');
    assert.equal(output.summary, '已取得工具返回，交由 Agent 核验');
    assert.doesNotMatch(JSON.stringify(output), /PRIVATE_/);
  }
});

test('toPublicTool redacts secrets in purpose/errors before truncation', () => {
  const secret = 'sk-synthetic_projection_secret_123456';
  const output = toPublicTool(tool({ arguments: { purpose: `${secret} ${'p'.repeat(1000)}` },
    result: { content: [{ type: 'text', text: JSON.stringify({ ok: false, error: `Bearer synthetic.token ${'e'.repeat(1500)}` }) }] },
  }), true, redact);
  assert.equal(output.purpose.length, 600);
  assert.equal(output.summary.length, 1000);
  assert.ok(output.purpose.startsWith('[REDACTED] '));
  assert.ok(output.summary.startsWith('[REDACTED] '));
  assert.doesNotMatch(JSON.stringify(output), /sk-synthetic|synthetic\.token/);
});

test('buildInstructions includes selected skill full text, not arbitrary skill metadata', () => {
  const instructions = buildInstructions([{ name: 'Visual clues', content: 'TRUSTED_SKILL_FULL_TEXT', path: 'PRIVATE_SKILL_PATH' }]);
  assert.match(instructions, /## Visual clues\nTRUSTED_SKILL_FULL_TEXT/);
  assert.doesNotMatch(instructions, /PRIVATE_SKILL_PATH/);
  assert.match(buildInstructions([]), /未选择额外技能/);
});
