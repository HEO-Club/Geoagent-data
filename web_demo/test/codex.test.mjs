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
    summary: '已取得工具返回，交由 Agent 核验', durationMs: 123, imageCount:0, errorCode:null,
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

test('public receipts preserve structured failure stages and drop untrusted diagnostic fields', () => {
  const payload = {
    ok: false, error_code: 'tls_eof',
    diagnostics: {
      stage: 'place_resolution', retry_count: 0, url: 'https://private.example/',
      attempts: [
        {provider:'google', error_code:'engine_unavailable', provider_code:'sk-synthetic_projection_secret_123456'},
        {provider:'serpapi_maps', error_code:'tls_eof', http_status:503, retry_count:1,
          transport_stage:'before_response_headers'},
      ],
    },
  };
  const item = tool({result:{content:[{type:'text', text:JSON.stringify(payload)}]}});
  const output = toPublicTool(item, true, redact);
  assert.equal(output.errorCode, 'tls_eof');
  assert.deepEqual(output.diagnostics, {
    stage:'place_resolution', retryCount:0,
    attempts:[
      {provider:'google', errorCode:'engine_unavailable'},
      {provider:'serpapi_maps', errorCode:'tls_eof', httpStatus:503, retryCount:1,
        transportStage:'before_response_headers'},
    ],
  });
  assert.equal(toPublicTool(item, false, redact).diagnostics, undefined);
});

test('video retry receipts show the selected system transport without exposing arbitrary transport labels', () => {
  const diagnostics = {retry_count:1, retry_transport:'unknown.exe', attempts:[
    {error_code:'timeout', transport_stage:'tls_handshake', retry_transport:'system_curl'},
  ]};
  const item = tool({tool:'video_frame_extract__frame_retrieve',
    result:{content:[{type:'text', text:JSON.stringify({ok:true, diagnostics})}]}});
  assert.deepEqual(toPublicTool(item, true, redact).diagnostics, {
    retryCount:1, attempts:[{errorCode:'timeout', transportStage:'tls_handshake', retryTransport:'system_curl'}],
  });
});

test('public receipts retain the difference between empty results, no coverage and restricted content', () => {
  const receipt = (result, diagnostics) => toPublicTool(tool({
    result:{content:[{type:'text',text:JSON.stringify({ok:true,result,diagnostics})}]},
  }), true, redact);
  assert.equal(receipt({results:[]}).candidateCount, 0);
  assert.equal(receipt({coverage:false}).coverage, false);
  const restricted = receipt({restriction:'js_required', applied:{reader:'http'}}, {excerpt_chars:0});
  assert.equal(restricted.restriction, 'js_required');
  assert.deepEqual(restricted.diagnostics, {provider:'http',excerptChars:0});
});

test('map receipts retain bounded layer and endpoint diagnostics for failed and recovered requests', () => {
  const fields = {provider:'terrestris', stage:'get_map', layer:'terrain', endpoint_host:'ows.terrestris.de',
    transport_stage:'read_body', retry_count:1};
  const receipt = (ok, diagnostics) => toPublicTool(tool({tool:'map_layer_query__load_layer', result:{content:[
    {type:'text', text:JSON.stringify({ok, diagnostics, ...(ok ? {} : {error_code:'tls_eof'})})},
    ...(ok ? [{type:'image'}] : []),
  ]}}), true, redact);
  for (const ok of [true, false]) {
    const event = receipt(ok, fields);
    assert.deepEqual(event.diagnostics, {provider:'terrestris', stage:'get_map', layer:'terrain',
      endpointHost:'ows.terrestris.de', transportStage:'read_body', retryCount:1});
    assert.equal(event.imageCount, ok ? 1 : 0);
  }
  const unsafe = receipt(false, {layer:'road?token=private', endpoint_host:'user:password@example.com',
    attempts:[{stage:'get_map', endpoint_host:'https://private.example/path'}]});
  assert.deepEqual(unsafe.diagnostics, {attempts:[{stage:'get_map'}]});
});

test('POI events preserve which service failed and which supplied the candidates', () => {
  const payload = {ok:true, result:{results:[{name:'Square'}]}, diagnostics:{
    provider:'overpass', fallback_from:'amap', amap_attempt_count:2, fallback_error_code:'timeout',
    call_retry_count:1, endpoint_attempt_count:3,
  }};
  const event = toPublicTool(tool({tool:'poi_search__poi_search',
    result:{content:[{type:'text', text:JSON.stringify(payload)}]}}), true, redact);
  assert.equal(event.candidateCount, 1);
  assert.deepEqual(event.diagnostics, {provider:'overpass', fallbackFrom:'amap', amapAttemptCount:2,
    fallbackErrorCode:'timeout', callRetryCount:1, endpointAttemptCount:3});
});

test('Overpass receipts preserve each endpoint and distinguish a timeout from an empty query', () => {
  const receipt = payload => toPublicTool(tool({
    tool:'osm_query__query', result:{content:[{type:'text', text:JSON.stringify(payload)}]},
  }), true, redact);
  const attempts = Array.from({length:12}, (_, i) => ({
    endpoint_host:'example.org', call_attempt:i < 6 ? 1 : 2, query_index:1, mirror_round:1 + Math.floor((i % 6) / 3),
    elapsed_ms:i, outcome:'error', error_code:'timeout', url:'https://private.example/path',
  }));
  const fail = receipt({ok:false, error_code:'timeout', diagnostics:{
    call_retry_count:1, endpoint_attempt_count:12, attempts,
  }});
  assert.equal(fail.candidateCount, undefined);
  assert.equal(fail.diagnostics.callRetryCount, 1);
  assert.equal(fail.diagnostics.endpointAttemptCount, 12);
  assert.equal(fail.diagnostics.attempts.length, 12);
  assert.deepEqual(fail.diagnostics.attempts.at(-1), {
    endpointHost:'example.org', callAttempt:2, queryIndex:1, mirrorRound:2, elapsedMs:11, outcome:'error', errorCode:'timeout',
  });
  const empty = receipt({ok:true, result:{elements:[]}, diagnostics:{
    call_retry_count:0, endpoint_attempt_count:1,
    attempts:[{endpoint_host:'example.org', outcome:'success', elapsed_ms:15}],
  }});
  assert.equal(empty.candidateCount, 0);
  assert.match(empty.summary, /没有匹配结果/);
  assert.equal(empty.diagnostics.callRetryCount, 0);
  assert.equal(empty.diagnostics.attempts[0].outcome, 'success');
});

test('satellite receipts distinguish catalog matches from usable pixels', () => {
  for (const [preview_status, coverage, summary] of [
    ['no_valid_pixels', true, /来自所选场景且通过质量筛选/], ['no_scene', false, /未找到/],
  ]) {
    const item = tool({tool:'satellite_imagery_query__retrieve', result:{content:[
      {type:'text', text:JSON.stringify({ok:true, result:{coverage, preview_status}})},
    ]}});
    const receipt = toPublicTool(item, true, redact);
    assert.equal(receipt.previewStatus, preview_status);
    assert.equal(receipt.imageCount, 0);
    assert.match(receipt.summary, summary);
  }
  const protocolError = tool({result:{isError:true, content:[]}});
  assert.equal(toPublicTool(protocolError, true, redact).status, 'failed');
});

test('streetview receipts distinguish a missing date from missing spatial coverage', () => {
  const item = tool({tool:'streetview_query__change_time', result:{content:[{type:'text',
    text:JSON.stringify({ok:true, result:{coverage:false, spatial_coverage:true}})}]}});
  const receipt = toPublicTool(item, true, redact);
  assert.equal(receipt.coverage, false);
  assert.equal(receipt.spatialCoverage, true);
  assert.match(receipt.summary, /有街景，未发现符合指定日期的影像/);
});

test('page receipts link one alternate to the failed page and report delivery without asserting a match', () => {
  const ref = 'page_' + 'a'.repeat(32);
  const receipt = (ok, diagnostics) => toPublicTool(tool({tool:'web_page_read__open_result',
    result:{content:[{type:'text', text:JSON.stringify({ok, diagnostics})}]} }), true, redact);
  const primary = receipt(false, {read_ref:ref, source_role:'primary', body_status:'unavailable',
    next_action:'try_alternate_html', transport_stage:'resolve', dns_address_class:'mixed_public_nonpublic',
    private_ip:'10.0.0.5'});
  assert.match(primary.summary, /公网和非公网地址.*补读一次/);
  assert.match(receipt(false, {source_role:'primary', body_status:'unavailable',
    transport_stage:'tls_handshake'}).summary, /失败阶段：TLS 握手/);
  assert.deepEqual(primary.diagnostics, {readRef:ref, sourceRole:'primary', bodyStatus:'unavailable',
    nextAction:'try_alternate_html', transportStage:'resolve', dnsAddressClass:'mixed_public_nonpublic'});
  const alternate = receipt(true, {fallback_for:ref, source_role:'alternate', body_status:'delivered'});
  assert.deepEqual(alternate.diagnostics, {fallbackFor:ref, sourceRole:'alternate', bodyStatus:'delivered'});
  assert.match(alternate.summary, /备用来源正文.*核对/);
  const invalid = receipt(true, {read_ref:'https://unsafe.example/', fallback_for:'secret',
    source_role:'untrusted role', body_status:'untrusted status', dns_address_class:'10.0.0.5'});
  assert.equal(invalid.diagnostics, undefined);
});

test('only usable road lines count as results for spatial evidence', () => {
  const toolResult = (name, payload) => tool({
    tool:name, result:{content:[{type:'text', text:JSON.stringify(payload)}]},
  });
  const payload = {
    ok: true, result: {elements: [
      {osm_type:'way', tags:{highway:'secondary'}, geometry:{type:'LineString',coordinates:[[2,48],[3,48]]}},
      {osm_type:'way', tags:{highway:'residential'}, geometry:[[2,48],[2,50]]},
      {osm_type:'way', tags:{waterway:'river'}, geometry:[[2,48],[2,50]]},
      {osm_type:'node', tags:{highway:'crossing'}, geometry:{type:'Point',coordinates:[2,48]}},
      {osm_type:'way', tags:{highway:'residential'}, geometry:[[2,48],[2,48]]},
      {osm_type:'way', tags:{highway:'secondary'}, geometry:[[2,48],[3,180]]},
      {osm_type:'way', tags:{highway:'secondary'}},
    ]},
  };
  assert.equal(toPublicTool(toolResult('osm_query__query', payload), true, redact).roadGeometryCount, 2);
  assert.equal(toPublicTool(toolResult('osm_query__count', payload), true, redact).roadGeometryCount, undefined);
  assert.equal(toPublicTool(toolResult('osm_query__query', {...payload, ok:false}), true, redact).roadGeometryCount, undefined);
  const empty = {ok:true, result:{elements:[]}};
  assert.equal(toPublicTool(toolResult('osm_query__query', empty), true, redact).roadGeometryCount, 0);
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

test('geography instructions prefer observed routing inputs and constrain evidence fallback', () => {
  const instructions = buildInstructions([]);
  assert.match(instructions, /仅有店名或语言线索时留空 country_code/);
  assert.match(instructions, /coordinates 数组 \[经度, 纬度\]/);
  assert.match(instructions, /在 limitations 说明哪项核验未完成及原因/);
  assert.match(instructions, /http_not_found 或 unsafe_url.*独立公开来源.*result_id/);
  assert.match(instructions, /最多补读一次.*read_ref.*fallback_for/);
  assert.match(instructions, /body_status=delivered.*仅搜索摘要，正文未核实/);
  assert.match(instructions, /仅搜索摘要，正文未核实/);
  assert.match(instructions, /只对 coverage=true 的 session 截图/);
  assert.match(instructions, /coverage=false 时跳过该视图的 capture/);
  assert.match(instructions, /先用 poi_search 查名称.*小范围.*有比对轮廓的需求才用 osm_query/);
  assert.match(instructions, /结束本轮同参数请求/);
});

test('instructions bound the Mapillary fallback to the same supported overseas point and its returned session', () => {
  const instructions = buildInstructions([]);
  assert.match(instructions, /已有坐标依据的海外点.*Google 的 open 返回 ok=true 且 coverage=false/);
  assert.match(instructions, /Google 的 open\/capture 因网络或服务错误失败.*同一坐标.*provider="mapillary"/);
  assert.match(instructions, /每个点最多尝试一次 Mapillary open/);
  assert.match(instructions, /coverage=true，用该次 Mapillary open 返回的 session 调用 streetview_query\.capture/);
  assert.match(instructions, /is_pano=false 时只取原图朝向，省略 heading、pitch、fov/);
  assert.match(instructions, /按实际回执记录 provider 与 viewpoint/);
  assert.match(instructions, /未配置凭证时.*本轮停止尝试 Mapillary/);
});

test('instructions reuse delivered pixels only for matching capture parameters in the current run', () => {
  const instructions = buildInstructions([]);
  assert.match(instructions, /实际 provider、viewpoint\.image_id.*heading、pitch、fov/);
  assert.match(instructions, /五项相同.*本轮已交付的画面.*原 capture 返回的 result\.image_id.*一次交付/);
  assert.match(instructions, /只有编号而没有图像块时仍缺画面/);
  assert.match(instructions, /不同视点或有意改变的全景观察角度可以分别截图/);
  assert.match(instructions, /复用限本轮上下文，图片不持久保存/);
});
