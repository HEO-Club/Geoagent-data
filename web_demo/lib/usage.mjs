export function publicTokenUsage(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const pick = value => Object.fromEntries(['inputTokens','cachedInputTokens','outputTokens','reasoningOutputTokens','totalTokens'].filter(k=>Number.isFinite(value?.[k])&&value[k]>=0).map(k=>[k,value[k]]));
  return { total:pick(raw.total), last:pick(raw.last) };
}
export function publicRateLimits(raw) {
  const value=raw?.rateLimits || raw;
  if (!value || typeof value!=='object') return null;
  const window = v => v && Number.isFinite(v.usedPercent) ? { usedPercent:v.usedPercent,windowDurationMins:v.windowDurationMins,resetsAt:v.resetsAt } : null;
  return { primary:window(value.primary),secondary:window(value.secondary) };
}
