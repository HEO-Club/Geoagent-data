import { readFileSync } from 'node:fs';
import { normalizePositioning, normalizeApproximatePosition } from './positioning.mjs';

export function makeRedactor(envFile) {
  const secrets = Object.entries(process.env).filter(([k, v]) => /key|token|secret|password/i.test(k) && v?.length >= 8).map(([, v]) => v);
  try {
    for (const line of readFileSync(envFile, 'utf8').split(/\r?\n/)) {
      const match = line.match(/^\s*(?:export\s+)?([\w]+)\s*=\s*(.*?)\s*$/);
      if (match && /key|token|secret|password/i.test(match[1])) {
        const value = match[2].replace(/^(['"])(.*)\1$/, '$2');
        if (value.length >= 8) secrets.push(value);
      }
    }
  } catch {}
  return value => {
    let text = String(value ?? '');
    for (const secret of secrets) text = text.split(secret).join('[REDACTED]');
    return text.replace(/\b(?:sk-[\w-]{12,}|Bearer\s+[\w.-]+)/gi, '[REDACTED]')
      .replace(/([?&](?:api_?key|token|key|secret)=)[^\s&"<>]+/gi, '$1[REDACTED]');
  };
}

export function decodeImage(image) {
  if (!image || typeof image.dataUrl !== 'string') throw new Error('图片必须是 PNG、JPEG 或 WebP 文件');
  const match = /^data:image\/(png|jpeg|webp);base64,([A-Za-z0-9+/]+={0,2})$/.exec(image.dataUrl);
  if (!match) throw new Error('只接受 PNG、JPEG、WebP，不接受 URL 或 SVG');
  const bytes = Buffer.from(match[2], 'base64');
  if (!bytes.length || bytes.length > 10 * 1024 * 1024) throw new Error('图片大小须在 10 MB 以内');
  const magic = match[1] === 'png' ? bytes.subarray(0, 8).equals(Buffer.from('89504e470d0a1a0a', 'hex'))
    : match[1] === 'jpeg' ? bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255
      : bytes.toString('ascii', 0, 4) === 'RIFF' && bytes.toString('ascii', 8, 12) === 'WEBP';
  if (!magic) throw new Error('图片内容与文件类型不一致');
  return { bytes, extension: match[1] === 'jpeg' ? 'jpg' : match[1], mime: `image/${match[1]}` };
}

export function validateRequest(body, skills) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) throw new Error('请求格式不正确');
  const prompt = typeof body.prompt === 'string' ? body.prompt.trim() : '';
  if (body.images !== undefined && (!Array.isArray(body.images) || body.images.length > 8)) throw new Error('images 必须为数组，最多 8 张同地点照片');
  if (body.image && body.images !== undefined) throw new Error('请只使用 image 或 images 中的一个字段');
  if ((!prompt && !body.image && !body.images?.length) || prompt.length > 20000) throw new Error('请输入问题或上传图片，文字不超过 20,000 字符');
  if (!['live', 'demo'].includes(body.mode)) throw new Error('请选择真实运行或演示模式');
  if (body.mode === 'live' && body.consent !== true) throw new Error('请先确认图片发送给 Codex 模型及公开查询的使用授权');
  const selected = body.skills ?? [];
  if (!Array.isArray(selected) || selected.some(id => !skills.some(s => s.id === id))) throw new Error('未知的 skill');
  return { prompt: prompt || '请根据图片定位，说明证据与不确定性。', mode: body.mode, skills: [...new Set(selected)], consent: body.consent === true };
}

export function normalizeResult(raw) {
  if (!raw || typeof raw !== 'object' || typeof raw.location !== 'string' || !raw.location.trim() || typeof raw.summary !== 'string') throw new Error('模型未返回有效的地点结果');
  const c = raw.coordinates;
  const coordinates = c && Number.isFinite(c.lat) && Number.isFinite(c.lon) && Math.abs(c.lat) <= 90 && Math.abs(c.lon) <= 180 ? { lat: c.lat, lon: c.lon } : null;
  return { location: raw.location.slice(0, 1000), summary: raw.summary.slice(0, 12000), coordinates,
    administrativeArea:raw.administrativeArea ? Object.fromEntries(
      ['country','region','city','district'].map(level=>[level,
        typeof raw.administrativeArea[level]==='string' ? raw.administrativeArea[level].trim().slice(0,200) || null : null])) : null,
    confidence: ['high', 'medium', 'low', 'unknown'].includes(raw.confidence) ? raw.confidence : 'unknown',
    evidence: Array.isArray(raw.evidence) ? raw.evidence.filter(x => typeof x === 'string').slice(0, 20) : [],
    limitations: Array.isArray(raw.limitations) ? raw.limitations.filter(x => typeof x === 'string').slice(0, 20) : [],
    positioning: normalizePositioning(raw.positioning), approximatePosition: normalizeApproximatePosition(raw.approximatePosition) };
}
