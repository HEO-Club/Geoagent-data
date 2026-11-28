import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { once } from 'node:events';
import { createHash, randomUUID } from 'node:crypto';
import { mkdtemp, mkdir, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { createApp } from '../server.mjs';
import { toPublicTool } from '../lib/codex.mjs';

// Every server uses an offline probe. A demo must work even when all live dependencies are absent.
const PROBE = {
  codex: { available: false, authenticated: false, version: null },
  python: { available: false },
  mcp: { available: false, toolCount: 44, realToolApi: false, blockedTools: ['ocr_read'] },
};
const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=', 'base64');
const demoBody = overrides => ({ prompt: 'A local-only test, not a real investigation', mode: 'demo', skills: [], ...overrides });

async function fixture(t, { prepare, ...options } = {}) {
  const store = await mkdtemp(path.join(tmpdir(), 'geoagent-http-test-'));
  const apps = new Set();
  t.after(async () => {
    try { for (const app of apps) await app.close(); }
    finally { await rm(store, { recursive: true, force: true }); }
  });
  async function start() {
    const app = await createApp({ store, probeOverride: structuredClone(PROBE), demoSpeed: 0.001, allowReplay: true, ...options });
    apps.add(app);
    app.server.listen(0, '127.0.0.1');
    await once(app.server, 'listening');
    return app;
  }
  async function stop(app) { await app.close(); apps.delete(app); }
  if (prepare) await prepare(store);
  return { app: await start(), store, start, stop };
}

// Raw http keeps traversal paths and Host headers intact; URL/fetch helpers normalize dot segments.
function request(app, route = '/', { method = 'GET', headers = {}, body } = {}) {
  return new Promise((resolve, reject) => {
    const req = http.request({ hostname: '127.0.0.1', port: app.server.address().port,
      method, path: route, headers, agent: false }, res => {
      const chunks = [];
      res.on('data', chunk => chunks.push(chunk));
      res.on('error', reject);
      res.on('end', () => {
        const bytes = Buffer.concat(chunks);
        const text = bytes.toString('utf8');
        try {
          resolve({ status: res.statusCode, headers: res.headers, bytes, text,
            body: res.headers['content-type']?.includes('application/json') ? JSON.parse(text) : text });
        } catch (error) { reject(error); }
      });
    });
    req.on('error', reject);
    req.setTimeout(5000, () => req.destroy(new Error(`HTTP timeout: ${route}`)));
    req.end(body);
  });
}

function post(app, route, body, headers = {}) {
  return request(app, route, { method: 'POST',
    headers: { 'Content-Type': 'application/json; charset=utf-8', 'X-GeoAgent-Client': 'web', ...headers },
    body: JSON.stringify(body) });
}

// SSE deliberately stays open after done. Close our owned connection at the terminal event.
function events(app, id, { after, lastEventId } = {}) {
  return new Promise((resolve, reject) => {
    const collected = [];
    let buffer = '';
    let settled = false;
    let response;
    const finish = (error, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      response?.destroy();
      req.destroy();
      error ? reject(error) : resolve(value);
    };
    const route = `/api/runs/${id}/events${after === undefined ? '' : `?after=${after}`}`;
    const req = http.request({ hostname: '127.0.0.1', port: app.server.address().port,
      path: route, headers: lastEventId === undefined ? {} : { 'Last-Event-ID': String(lastEventId) }, agent: false }, res => {
      response = res;
      res.setEncoding('utf8');
      res.on('error', error => finish(error));
      res.on('end', () => finish(new Error('SSE ended before a done event')));
      res.on('data', chunk => {
        buffer += chunk;
        try {
          let boundary;
          while ((boundary = buffer.indexOf('\n\n')) !== -1) {
            const frame = buffer.slice(0, boundary);
            buffer = buffer.slice(boundary + 2);
            if (frame.startsWith(':')) continue;
            const data = frame.split('\n').find(line => line.startsWith('data: '));
            if (!data) continue;
            const event = JSON.parse(data.slice(6));
            const wireId = frame.split('\n').find(line => line.startsWith('id: '));
            assert.equal(wireId, `id: ${event.seq}`);
            collected.push(event);
            if (event.type === 'done') return finish(null, { status: res.statusCode, headers: res.headers, events: collected });
          }
        } catch (error) { finish(error); }
      });
    });
    const timer = setTimeout(() => finish(new Error(`SSE timeout for ${id}`)), 5000);
    req.on('error', error => finish(error));
    req.end();
  });
}

function assertHeaders(response) {
  assert.equal(response.headers['x-content-type-options'], 'nosniff');
  assert.equal(response.headers['referrer-policy'], 'no-referrer');
  assert.equal(response.headers['cache-control'], 'no-store');
  const csp = response.headers['content-security-policy'];
  for (const directive of ["default-src 'self'", "script-src 'self'", "connect-src 'self'",
    "frame-ancestors 'none'", "base-uri 'none'", "form-action 'self'"]) assert.ok(csp.includes(directive));
  assert.equal(response.headers['access-control-allow-origin'], undefined);
}

function assertPublicRun(run) {
  for (const key of ['dir', 'imagePath', 'imagePaths', 'rpc']) assert.ok(!Object.hasOwn(run, key), `${key} must stay private`);
  assert.match(run.id, /^[a-f0-9-]{36}$/);
}

test('multi-view runs store, serve and reload every image in upload order', async t => {
  const second = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGNkYPjPwMDAxMDAwMDAAAALHwEDmIWXfgAAAABJRU5ErkJggg==', 'base64');
  const images = [PNG, second].map(bytes => ({ dataUrl: 'data:image/png;base64,' + bytes.toString('base64') }));
  const { app, start, stop } = await fixture(t);
  const response = await post(app, '/api/runs', demoBody({ prompt: '', images }));
  assert.equal(response.status, 201, response.text);
  const id = response.body.id;
  await events(app, id);
  await stop(app);
  const restarted = await start();
  const { body: run } = await request(restarted, '/api/runs/' + id);
  assertPublicRun(run);
  assert.equal(run.imageCount, 2);
  assert.equal(run.imageUrl, run.imageUrls[0]);
  assert.deepEqual(run.imageHashes, [PNG, second].map(bytes => createHash('sha256').update(bytes).digest('hex')));
  for (const [i, route] of run.imageUrls.entries()) {
    const image = await request(restarted, route);
    assert.equal(image.status, 200);
    assert.deepEqual(image.bytes, [PNG, second][i]);
  }
  assert.equal((await request(restarted, `/api/runs/${id}/images/3`)).status, 404);
});

test('invalid multi-view inputs never leave partial photo records', async t => {
  const { app, store } = await fixture(t);
  const image = { dataUrl: 'data:image/png;base64,' + PNG.toString('base64') };
  const truncated = { dataUrl: 'data:image/png;base64,' + PNG.subarray(0, 12).toString('base64') };
  for (const invalid of [{ image, images: [image] }, { images: Array(9).fill(image) }, { images: [image, truncated] }]) {
    const response = await post(app, '/api/runs', demoBody(invalid));
    assert.equal(response.status, 400);
  }
  assert.deepEqual(await readdir(store), []);
});

test('status uses only the injected probe and exposes skill metadata, not local paths/content', async t => {
  const { app } = await fixture(t);
  for (const host of ['127.0.0.1', 'localhost']) {
    const authority = `${host}:${app.server.address().port}`;
    const response = await request(app, '/api/status', { headers: { Host: authority, Origin: `http://${authority}` } });
    assert.equal(response.status, 200);
    assertHeaders(response);
    for (const field of ['codex', 'python', 'mcp']) assert.deepEqual(response.body[field], PROBE[field]);
    assert.equal(response.body.demoAvailable, true);
    assert.ok(response.body.skills.length > 0);
    for (const skill of response.body.skills) {
      assert.deepEqual(Object.keys(skill).sort(), ['description', 'id', 'name']);
      assert.equal(typeof skill.description, 'string');
    }
  }
  assert.deepEqual((await request(app, '/api/runs')).body, { runs: [] });
});

test('static document, stylesheet, and explicitly advertised assets are served with security headers', async t => {
  const { app } = await fixture(t);
  for (const [route, type] of [['/', 'text/html'], ['/index.html', 'text/html'], ['/styles.css', 'text/css'],
    ['/app.js', 'text/javascript'], ['/favicon.svg', 'image/svg+xml'], ['/results.css','text/css'],
    ['/presentation.html','text/html'], ['/presentation.css','text/css'], ['/presentation.js','text/javascript'], ['/run-display.mjs','text/javascript']]) {
    await t.test(route, async () => {
      const response = await request(app, route);
      assert.equal(response.status, 200, `${route} must exist`);
      assert.ok(response.headers['content-type'].startsWith(type));
      assert.ok(response.bytes.length > 0);
      assertHeaders(response);
    });
  }
});

test('Host and Origin checks reject non-loopback and cross-origin requests without side effects', async t => {
  const { app } = await fixture(t);
  const port = app.server.address().port;
  for (const headers of [
    { Host: `example.invalid:${port}` }, { Host: '127.0.0.1:1' }, { Host: `127.0.0.1.evil.invalid:${port}` },
    { Origin: 'https://example.invalid' }, { Origin: `https://127.0.0.1:${port}` },
    { Origin: 'null' }, { Origin: 'http://localhost:1' }, { Origin: `http://localhost:${port}.evil.invalid` },
  ]) {
    const response = await post(app, '/api/runs', demoBody(), headers);
    assert.equal(response.status, 403);
    assertHeaders(response);
    assert.equal(typeof response.body.error, 'string');
  }
  assert.deepEqual((await request(app, '/api/runs')).body.runs, []);
});

test('POST requires the exact client marker and JSON content type, including cancellation', async t => {
  const { app } = await fixture(t);
  for (const route of ['/api/runs', `/api/runs/${randomUUID()}/cancel`]) {
    for (const headers of [{ 'Content-Type': 'application/json' },
      { 'Content-Type': 'application/json', 'X-GeoAgent-Client': 'other' },
      { 'Content-Type': 'text/plain', 'X-GeoAgent-Client': 'web' }, { 'X-GeoAgent-Client': 'web' }]) {
      const response = await request(app, route, { method: 'POST', headers, body: JSON.stringify(demoBody()) });
      assert.equal(response.status, 403);
      assertHeaders(response);
    }
  }
  assert.deepEqual((await request(app, '/api/runs')).body.runs, []);
});

test('HTTP validation rejects malformed JSON/input and unsafe image data before launching any bridge', async t => {
  const { app, store } = await fixture(t);
  const invalidJson = await request(app, '/api/runs', { method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-GeoAgent-Client': 'web' }, body: '{' });
  assert.equal(invalidJson.status, 400);
  assert.match(invalidJson.body.error, /JSON/);
  for (const body of [null, [], {}, demoBody({ prompt: '' }), demoBody({ mode: 'invalid' }),
    demoBody({ mode: 'live', consent: false }), demoBody({ skills: ['not-a-skill'] }),
    demoBody({ prompt: 'x'.repeat(20001) }), demoBody({ image: { dataUrl: 'https://example.invalid/x.png' } }),
    demoBody({ image: { dataUrl: 'data:image/png;base64,bm90LXBuZw==' } })]) {
    const response = await post(app, '/api/runs', body);
    assert.equal(response.status, 400);
    assert.equal(typeof response.body.error, 'string');
  }
  assert.deepEqual(await readdir(store), []);
  assert.deepEqual((await request(app, '/api/runs')).body.runs, []);
});

test('unknown resources/methods and raw or encoded path traversal never disclose source or secrets', async t => {
  const { app } = await fixture(t);
  for (const route of ['/missing', '/server.mjs', '/lib/security.mjs', '/.env', '/../.env', '/%2e%2e/.env',
    '/%2e%2e%2f.env', '/..%5c.env', '/public/../../.env', '/api/runs/../../server.mjs',
    '/api/runs/not-an-id', `/api/runs/${randomUUID()}`, `/api/runs/${randomUUID()}/image`,
    `/api/runs/${randomUUID()}/events`, `/api/runs/${randomUUID()}/report`,
    '/api/runs/%2e%2e/image']) {
    const response = await request(app, route);
    assert.equal(response.status, 404, route);
    assert.deepEqual(Object.keys(response.body), ['error']);
    assert.doesNotMatch(response.text, /ENOENT|process\.env|import |API_KEY|PASSWORD/i);
    assertHeaders(response);
  }
  assert.equal((await request(app, '/', { method: 'PUT' })).status, 405);
  assert.equal((await post(app, '/missing', {})).status, 405);
});

test('demo completes over ordered SSE with result, report, and Last-Event-ID/query replay', async t => {
  const { app } = await fixture(t);
  const status = (await request(app, '/api/status')).body;
  const skill = status.skills[0].id;
  const created = await post(app, '/api/runs', demoBody({ skills: [skill, skill] }));
  assert.equal(created.status, 201);
  assert.deepEqual(Object.keys(created.body), ['id']);
  const id = created.body.id;
  const stream = await events(app, id);
  assert.equal(stream.status, 200);
  assertHeaders(stream);
  assert.match(stream.headers['content-type'], /^text\/event-stream/);
  assert.equal(stream.headers['x-accel-buffering'], 'no');
  assert.deepEqual(stream.events.map(e => e.seq), stream.events.map((_, i) => i + 1));
  for (const event of stream.events) assert.ok(Number.isFinite(Date.parse(event.at)));
  assert.equal(stream.events[0].type, 'phase');
  assert.equal(stream.events.at(-1).type, 'done');
  assert.equal(stream.events.at(-1).status, 'completed');
  assert.equal(stream.events.filter(e => e.type === 'done').length, 1);
  assert.ok(stream.events.some(e => e.type === 'analysis'));
  assert.ok(stream.events.some(e => e.type === 'delta'));
  assert.deepEqual(stream.events.filter(e => e.type === 'tool').map(e => e.status), ['running', 'completed', 'running', 'completed']);
  assert.ok(!stream.events.some(e => /reasoning/i.test(e.type)));
  const results = stream.events.filter(e => e.type === 'result');
  assert.equal(results.length, 1);
  assert.equal(results[0].result.confidence, 'unknown');
  assert.deepEqual(results[0].result.coordinates, { lat: 48.85837, lon: 2.294481 });
  assert.match(results[0].result.summary, /演示/);
  assert.ok(results[0].result.limitations.length > 0);

  const runResponse = await request(app, `/api/runs/${id}`);
  assert.equal(runResponse.status, 200);
  const run = runResponse.body;
  assertPublicRun(run);
  assert.equal(run.status, 'completed');
  assert.deepEqual(run.skills, [skill]);
  assert.deepEqual(run.events, stream.events);
  assert.deepEqual(run.result, results[0].result);
  assert.equal(run.imageUrl, null);
  assert.ok(Number.isFinite(Date.parse(run.finishedAt)));
  const listed = (await request(app, '/api/runs')).body.runs;
  assert.equal(listed.length, 1);
  assertPublicRun(listed[0]);
  assert.deepEqual(listed[0].events, []);
  assert.deepEqual(listed[0].result, run.result);

  const report = await request(app, `/api/runs/${id}/report`);
  assert.equal(report.status, 200);
  assert.equal(report.headers['content-disposition'], `attachment; filename="geoagent-${id}.json"`);
  assert.deepEqual(report.body, run);
  assert.equal((await request(app, `/api/runs/${id}/image`)).status, 404);
  assert.equal((await request(app, `/api/runs/${id}`, { method: 'DELETE' })).status, 405);

  const midpoint = stream.events[4].seq;
  for (const options of [{ lastEventId: midpoint }, { after: midpoint },
    { after: stream.events.at(-1).seq, lastEventId: midpoint },
    { lastEventId: stream.events.at(-1).seq - 1 }, { lastEventId: 'invalid' }, { after: -10 }]) {
    const after = Math.max(0, Number(options.lastEventId ?? options.after) || 0);
    assert.deepEqual((await events(app, id, options)).events, stream.events.filter(e => e.seq > after));
  }
});

test('concurrent POST starts reserve one active demo and reject all competitors with 409', async t => {
  const { app } = await fixture(t);
  const responses = await Promise.all(Array.from({ length: 6 }, () => post(app, '/api/runs', demoBody())));
  assert.deepEqual(responses.map(r => r.status).sort(), [201, 409, 409, 409, 409, 409]);
  const accepted = responses.find(r => r.status === 201);
  const stream = await events(app, accepted.body.id);
  assert.equal(stream.events.at(-1).status, 'completed');
  assert.equal((await request(app, '/api/runs')).body.runs.length, 1);
});

test('failed validation releases the start reservation for the next valid request', async t => {
  const { app } = await fixture(t);
  assert.equal((await post(app, '/api/runs', demoBody({ prompt: '' }))).status, 400);
  const created = await post(app, '/api/runs', demoBody());
  assert.equal(created.status, 201);
  assert.equal((await events(app, created.body.id)).events.at(-1).status, 'completed');
});

test('completed demo survives a real app restart with identical events, result, report, and replay', async t => {
  const { app, store, start, stop } = await fixture(t);
  const created = await post(app, '/api/runs', demoBody());
  const id = created.body.id;
  await events(app, id);
  const before = (await request(app, `/api/runs/${id}`)).body;
  await stop(app);
  const disk = JSON.parse(await readFile(path.join(store, id, 'run.json'), 'utf8'));
  assert.deepEqual(disk, before);
  assertPublicRun(disk);
  const restarted = await start();
  assert.deepEqual((await request(restarted, `/api/runs/${id}`)).body, before);
  assert.deepEqual((await request(restarted, `/api/runs/${id}/report`)).body, before);
  assert.deepEqual((await events(restarted, id, { lastEventId: 3 })).events, before.events.filter(e => e.seq > 3));
  assert.deepEqual((await request(restarted, '/api/runs')).body.runs[0].events, []);
});

test('restart marks persisted active runs interrupted and serves only their stored image', async t => {
  const id = randomUUID();
  const ignoredId = randomUUID();
  const persisted = { id, prompt: 'Saved image', mode: 'demo', consent: false, skills: [], status: 'running',
    createdAt: '2026-01-01T00:00:00.000Z', imageExtension: 'png', imageUrl: `/api/runs/${id}/image`,
    events: [{ type: 'phase', seq: 1, at: '2026-01-01T00:00:00.000Z', label: 'Started' }] };
  const { app } = await fixture(t, { prepare: async store => {
    const dir = path.join(store, id);
    await mkdir(dir);
    await writeFile(path.join(dir, 'run.json'), JSON.stringify(persisted));
    await writeFile(path.join(dir, 'input.png'), PNG);
    await mkdir(path.join(store, ignoredId));
    await writeFile(path.join(store, ignoredId, 'run.json'), '{broken JSON');
    await writeFile(path.join(store, 'not-a-run'), 'ignored');
  } });
  const run = (await request(app, `/api/runs/${id}`)).body;
  assertPublicRun(run);
  assert.equal(run.status, 'interrupted');
  assert.deepEqual(run.events.map(e => e.seq), [1, 2, 3]);
  assert.equal(run.events[1].type, 'error');
  assert.deepEqual(run.events[2], { seq: 3, at: persisted.createdAt, elapsedMs: 0, type: 'done', status: 'interrupted' });
  assert.equal(run.finishedAt, persisted.createdAt);
  assert.equal(run.elapsedMs, 0);
  assert.deepEqual((await events(app, id, { lastEventId: 1 })).events, run.events.slice(1));
  assert.equal((await request(app, '/api/runs')).body.runs.length, 1);
  const image = await request(app, `/api/runs/${id}/image`);
  assert.equal(image.status, 200);
  assert.equal(image.headers['content-type'], 'image/png');
  assertHeaders(image);
  assert.deepEqual(image.bytes, PNG);
  assert.equal((await request(app, `/api/runs/${id}/image/../../run.json`)).status, 404);
  assert.equal((await post(app, `/api/runs/${id}/cancel`, {})).body.status, 'interrupted');
});

test('cancel stops the actual demo, is idempotent, persists, and allows another run', async t => {
  const { app, start, stop } = await fixture(t);
  const created = await post(app, '/api/runs', demoBody());
  assert.equal(created.status, 201);
  const id = created.body.id;
  // Cancel immediately, not via an injected liveRunner (which has different control ownership).
  const cancelled = await post(app, `/api/runs/${id}/cancel`, {});
  assert.equal(cancelled.status, 200);
  assert.equal(cancelled.body.status, 'cancelled');
  const stream = await events(app, id);
  assert.equal(stream.events.at(-1).status, 'cancelled');
  assert.equal(stream.events.filter(e => e.type === 'done').length, 1);
  assert.ok(!stream.events.some(e => e.type === 'result'));
  assert.equal((await post(app, `/api/runs/${id}/cancel`, {})).body.status, 'cancelled');
  const next = await post(app, '/api/runs', demoBody());
  assert.equal(next.status, 201);
  await events(app, next.body.id);
  // Finishing another demo gives the cancelled demo's pending tick time to observe cancellation.
  const before = (await request(app, `/api/runs/${id}`)).body;
  assert.deepEqual(before.events, stream.events);
  assert.equal((await post(app, `/api/runs/${next.body.id}/cancel`, {})).body.status, 'completed');
  assert.equal((await post(app, `/api/runs/${randomUUID()}/cancel`, {})).status, 404);
  await stop(app);
  const restarted = await start();
  assert.deepEqual((await request(restarted, `/api/runs/${id}`)).body, before);
});

test('injected offline runner output is redacted in SSE, public JSON, reports, and persisted events', async t => {
  const secret = 'sk-synthetic_http_secret_123456';
  const { app, store, stop } = await fixture(t, { liveRunner: async (_run, emit) => {
    emit('analysis', { text: `Public explanation ${secret}` });
    emit('tool', toPublicTool({ id: 'offline-tool', tool: 'test__lookup', status: 'completed',
      arguments: { purpose: `Verify ${secret}`, query: 'PRIVATE_ARGUMENTS' }, reasoning: 'PRIVATE_REASONING',
      result: { content: [{ type: 'text', text: JSON.stringify({ ok: false, error: `Provider denied ${secret}`,
        raw: 'PRIVATE_OBSERVATION', reasoning: 'PRIVATE_PAYLOAD_REASONING' }) }] },
    }, true, value => String(value)));
    throw new Error(`Offline failure Bearer synthetic.http.token ${secret}`);
  } });
  const created = await post(app, '/api/runs', demoBody({ mode: 'live', consent: true }));
  assert.equal(created.status, 201);
  const id = created.body.id;
  const stream = await events(app, id);
  assert.equal(stream.events.at(-1).status, 'error');
  assert.equal(stream.events.find(e => e.type === 'tool').status, 'failed');
  const run = (await request(app, `/api/runs/${id}`)).body;
  assertPublicRun(run);
  for (const data of [stream.events, run, (await request(app, `/api/runs/${id}/report`)).body]) {
    const wire = JSON.stringify(data);
    assert.doesNotMatch(wire, /sk-synthetic|synthetic\.http\.token|PRIVATE_|reasoning/i);
    assert.match(wire, /\[REDACTED\]/);
  }
  const history = (await request(app, '/api/runs')).body;
  assert.doesNotMatch(JSON.stringify(history), /sk-synthetic|synthetic\.http\.token|PRIVATE_|reasoning/i);
  assert.deepEqual(history.runs[0].events, []);
  await stop(app);
  const disk = await readFile(path.join(store, id, 'run.json'), 'utf8');
  assert.doesNotMatch(disk, /sk-synthetic|synthetic\.http\.token|PRIVATE_|reasoning/i);
  assert.match(disk, /\[REDACTED\]/);
});

test('production refuses replay and reports live-only, with no silently generated answer', async t => {
  const { app,store } = await fixture(t,{allowReplay:false});
  const status=(await request(app,'/api/status')).body;
  assert.equal(status.demoAvailable,false);
  assert.equal(status.defaultMode,'live');
  const r=await post(app,'/api/runs',demoBody());
  assert.equal(r.status,400);
  assert.match(r.body.error,/真实 Codex/);
  assert.equal((await request(app,'/api/runs')).body.runs.length,0);
  assert.deepEqual(await readdir(store),[]);
});

test('elapsed time is persisted and frozen, and interrupted history excludes offline time',async t=>{
  const {app}=await fixture(t);
  const id=(await post(app,'/api/runs',demoBody())).body.id;
  await events(app,id);
  const r=(await request(app,`/api/runs/${id}`)).body;
  assert.equal(r.elapsedMs,Date.parse(r.finishedAt)-Date.parse(r.createdAt));
  assert.equal(r.events.at(-1).elapsedMs,r.elapsedMs);
  const again=(await request(app,`/api/runs/${id}`)).body;
  assert.equal(again.elapsedMs,r.elapsedMs);
});
