import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { decodeImage, makeRedactor, normalizeResult, validateRequest } from '../lib/security.mjs';
import { DEFAULT_POSITIONING } from '../lib/positioning.mjs';

const SKILLS = [{ id: 'visual-investigation' }, { id: 'geo-verification' }];
const PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';
const image = (mime, bytes) => ({ dataUrl: `data:image/${mime};base64,${bytes.toString('base64')}` });
const valid = overrides => ({ mode: 'demo', prompt: 'Locate this landmark', ...overrides });

test('validateRequest trims, deduplicates skills, and projects only public input fields', () => {
  const body = valid({ prompt: '  巴黎\n ', skills: ['geo-verification', 'visual-investigation', 'geo-verification'],
    consent: 'true', id: 'untrusted', status: 'completed', dir: '/private' });
  const before = structuredClone(body);
  assert.deepEqual(validateRequest(body, SKILLS), {
    prompt: '巴黎', mode: 'demo', skills: ['geo-verification', 'visual-investigation'], consent: false,
  });
  assert.deepEqual(body, before);
  assert.deepEqual(validateRequest(valid({ mode: 'live', consent: true }), SKILLS), {
    prompt: 'Locate this landmark', mode: 'live', consent: true, skills: [],
  });
});

test('validateRequest accepts image-only input and the 20,000-character boundary', () => {
  const result = validateRequest(valid({ prompt: '  ', image: { dataUrl: `data:image/png;base64,${PNG}` } }), SKILLS);
  assert.equal(result.prompt, '请根据图片定位，说明证据与不确定性。');
  assert.equal(validateRequest(valid({ prompt: 'x'.repeat(20000) }), SKILLS).prompt.length, 20000);
  assert.deepEqual(validateRequest(valid({ skills: null }), SKILLS).skills, []);
});

test('validateRequest rejects malformed requests, modes, unauthorized live runs, and skills', async t => {
  const cases = [
    ['null', null, /请求格式/], ['array', [], /请求格式/], ['string', 'bad', /请求格式/],
    ['empty', {}, /请输入/], ['blank prompt', valid({ prompt: '\n ' }), /请输入/],
    ['non-string prompt', valid({ prompt: 42 }), /请输入/],
    ['overlong prompt', valid({ prompt: 'x'.repeat(20001) }), /20,000/],
    ['missing mode', valid({ mode: undefined }), /模式/], ['unknown mode', valid({ mode: 'other' }), /模式/],
    ['missing consent', valid({ mode: 'live' }), /授权/],
    ['false consent', valid({ mode: 'live', consent: false }), /授权/],
    ['string consent', valid({ mode: 'live', consent: 'true' }), /授权/],
    ['numeric consent', valid({ mode: 'live', consent: 1 }), /授权/],
    ['scalar skills', valid({ skills: 'geo-verification' }), /skill/],
    ['unknown skill', valid({ skills: ['unknown'] }), /skill/],
    ['non-string skill', valid({ skills: [null] }), /skill/],
  ];
  for (const [name, body, error] of cases) {
    await t.test(name, () => assert.throws(() => validateRequest(body, SKILLS), error));
  }
});

test('decodeImage preserves PNG bytes and maps JPEG/WebP signatures to their MIME and extension', () => {
  const png = Buffer.from(PNG, 'base64');
  assert.deepEqual(decodeImage({ dataUrl: `data:image/png;base64,${PNG}`, name: '../../outside.png' }), {
    bytes: png, extension: 'png', mime: 'image/png',
  });
  // This function checks signatures; full image decoding belongs to the Python bridge.
  for (const [mime, hex, extension] of [
    ['jpeg', 'ffd8ffe000104a4649460001', 'jpg'],
    ['webp', '524946460400000057454250', 'webp'],
  ]) {
    const bytes = Buffer.from(hex, 'hex');
    assert.deepEqual(decodeImage(image(mime, bytes)), { bytes, extension, mime: `image/${mime}` });
  }
});

test('decodeImage rejects unsupported inputs, malformed data URLs, and mismatched signatures', async t => {
  const cases = [
    null, {}, { dataUrl: 123 }, { dataUrl: 'https://example.invalid/photo.png' },
    { dataUrl: 'data:image/svg+xml;base64,PHN2Zy8+' }, { dataUrl: 'data:image/gif;base64,R0lGODlh' },
    { dataUrl: 'data:image/jpg;base64,/9j/' }, { dataUrl: 'data:image/png;base64,' },
    { dataUrl: `data:image/png;base64,${PNG.slice(0, 12)}\n${PNG.slice(12)}` }, { dataUrl: 'data:image/png;base64,!!!!' },
    { dataUrl: 'data:image/png;charset=utf-8;base64,aGVsbG8=' },
    image('png', Buffer.from('not a PNG')), image('jpeg', Buffer.from(PNG, 'base64')),
    image('webp', Buffer.from('RIFF0000NOTP')), image('webp', Buffer.from('xxxx0000WEBP')),
  ];
  for (const [index, input] of cases.entries()) {
    await t.test(`invalid image ${index + 1}`, () => assert.throws(() => decodeImage(input), /图片|PNG/));
  }
});

test('decodeImage accepts exactly 10 MiB and rejects larger decoded images', () => {
  const bytes = Buffer.alloc(10 * 1024 * 1024);
  Buffer.from('89504e470d0a1a0a', 'hex').copy(bytes);
  assert.equal(decodeImage(image('png', bytes)).bytes.length, bytes.length);
  assert.throws(() => decodeImage(image('png', Buffer.concat([bytes, Buffer.from([0])]))), /10 MB/);
});

test('makeRedactor loads synthetic environment and dotenv secrets without exposing their values', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'geoagent-redactor-test-'));
  const envName = 'GEOAGENT_TEST_REDACTION_SECRET';
  const previous = process.env[envName];
  const values = ['synthetic-env-value-1234', 'synthetic-file-key-1234', 'synthetic-file-token-1234',
    'synthetic-file-password-1234', 'synthetic-file-secret-1234'];
  try {
    process.env[envName] = values[0];
    const envFile = path.join(dir, '.env');
    await writeFile(envFile, [
      `export TEST_API_KEY="${values[1]}"`, `TEST_TOKEN='${values[2]}'`,
      ` TEST_PASSWORD = ${values[3]} `, `TEST_SECRET=${values[4]}`,
      'TEST_KEY=short', 'TEST_LABEL=ordinary-value', '# TEST_SECRET=comment-value',
    ].join('\n'));
    const redact = makeRedactor(envFile);
    const output = redact([...values, values[0], 'ordinary-value', 'short', 'comment-value'].join(' | '));
    for (const secret of values) assert.ok(!output.includes(secret));
    assert.equal(output.split('[REDACTED]').length - 1, 6);
    assert.match(output, /ordinary-value \| short \| comment-value$/);
  } finally {
    if (previous === undefined) delete process.env[envName]; else process.env[envName] = previous;
    await rm(dir, { recursive: true, force: true });
  }
});

test('makeRedactor works without a dotenv file and removes token patterns and URL credentials', () => {
  const redact = makeRedactor(new URL('./nonexistent-redaction-fixture.env', import.meta.url));
  const input = 'sk-synthetic_token_123456 Bearer synthetic.token-123 ' +
    'https://example.invalid/?api_key=url-secret&token=token-value&key=key-value&secret=secret-value&safe=public';
  assert.equal(redact(input), '[REDACTED] [REDACTED] ' +
    'https://example.invalid/?api_key=[REDACTED]&token=[REDACTED]&key=[REDACTED]&secret=[REDACTED]&safe=public');
  assert.equal(redact(null), '');
  assert.equal(redact(undefined), '');
  assert.equal(redact(123), '123');
});

test('normalizeResult projects the result schema, clamps text/arrays, and does not mutate input', () => {
  const raw = {
    location: 'L'.repeat(1001), summary: 'S'.repeat(12001), coordinates: { lat: 0, lon: 0, private: 'omit' },
    confidence: 'invalid', evidence: [null, 1, ...Array.from({ length: 25 }, (_, i) => `e${i}`)],
    limitations: [false, {}, ...Array.from({ length: 25 }, (_, i) => `l${i}`)], rawResponse: 'omit',
  };
  const before = structuredClone(raw);
  assert.deepEqual(normalizeResult(raw), {
    location: 'L'.repeat(1000), summary: 'S'.repeat(12000), coordinates: { lat: 0, lon: 0 },
    administrativeArea:null, confidence: 'unknown', evidence: Array.from({ length: 20 }, (_, i) => `e${i}`),
    limitations: Array.from({ length: 20 }, (_, i) => `l${i}`), positioning: DEFAULT_POSITIONING, approximatePosition: null,
  });
  assert.deepEqual(raw, before);
  assert.deepEqual(normalizeResult({ location: 'Uncertain', summary: '' }), {
    location: 'Uncertain', summary: '', coordinates: null, administrativeArea:null, confidence: 'unknown', evidence: [], limitations: [], positioning: DEFAULT_POSITIONING, approximatePosition: null,
  });
});

test('normalizeResult validates coordinate bounds and finite numeric values', () => {
  const base = { location: 'Landmark', summary: 'Evidence' };
  for (const coordinates of [{ lat: 90, lon: 180 }, { lat: -90, lon: -180 }, { lat: 48.85837, lon: 2.294481 }]) {
    assert.deepEqual(normalizeResult({ ...base, coordinates }).coordinates, coordinates);
  }
  for (const coordinates of [null, {}, { lat: 91, lon: 0 }, { lat: 0, lon: 181 },
    { lat: -91, lon: 0 }, { lat: 0, lon: -181 }, { lat: '48', lon: 2 },
    { lat: NaN, lon: 2 }, { lat: 1, lon: Infinity }, { lat: 1 }]) {
    assert.equal(normalizeResult({ ...base, coordinates }).coordinates, null);
  }
  for (const confidence of ['high', 'medium', 'low', 'unknown']) {
    assert.equal(normalizeResult({ ...base, confidence }).confidence, confidence);
  }
});

test('normalizeResult rejects missing, blank, or wrongly typed required text', () => {
  for (const input of [null, [], 'bad', {}, { location: '', summary: 's' }, { location: ' \n ', summary: 's' },
    { location: 1, summary: 's' }, { location: 'Place' }, { location: 'Place', summary: null }]) {
    assert.throws(() => normalizeResult(input), /有效的地点结果/);
  }
});
