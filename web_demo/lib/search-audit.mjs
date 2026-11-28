// Retain only source identifiers and video domains from results actually shown.
const BV = /BV[0-9A-Za-z]{10}(?![0-9A-Za-z])/g;
const videoDomains = ['bilibili.com','b23.tv','youtube.com','youtu.be','douyin.com','tiktok.com','ixigua.com','v.qq.com','youku.com','vimeo.com'];

export function searchSourceTrace(rows) {
  const ids = new Set();
  const hosts = new Set();
  for (const row of rows) {
    for (const field of ['url','title','snippet','description']) {
      if (typeof row?.[field] !== 'string') continue;
      for (const id of row[field].match(BV) || []) ids.add(id);
    }
    try {
      const host = new URL(row?.url).hostname.toLowerCase().replace(/\.$/, '');
      if (videoDomains.some(domain => host === domain || host.endsWith('.' + domain))) hosts.add(host);
    } catch {}
  }
  return {resultCount:rows.length, bvids:[...ids], videoHosts:[...hosts]};
}

export function auditSearchSources(run, reference = {}) {
  const raw = reference.sourceVideos ?? [reference.sourceVideo ?? reference.source_video ?? reference.video_id];
  const sources = Array.isArray(raw) ? raw : [raw];
  const ids = new Set(sources.flatMap(source => String(source ?? '').match(BV) || []));
  const sourcesComplete = sources.length > 0 && sources.every(source => String(source ?? '').match(BV));
  const calls = new Map();
  for (const event of run.events ?? []) {
    if (event.type === 'tool' && event.name?.startsWith('web_search__')) calls.set(event.id, event);
  }
  const completed = [...calls.values()].filter(event => event.status === 'completed');
  const traces = completed.map(event => event.searchTrace).filter(Boolean);
  // Legacy exports retained successful observation URLs, sometimes truncated; snippets were discarded.
  const fallback = searchSourceTrace((run.sourceUrls ?? []).map(url => ({url})));
  const observed = new Set([...fallback.bvids, ...traces.flatMap(trace => trace.bvids)]);
  const videoHosts = [...new Set([...fallback.videoHosts, ...traces.flatMap(trace => trace.videoHosts)])];
  const matched = [...observed].filter(id => ids.has(id));
  const events = run.events ?? [];
  const last = events.at(-1);
  const fullLog = last?.type === 'done' && last.status === 'completed' &&
    events.every((event, index) => event.seq === index + 1);
  const traceComplete = fullLog && run.searchAuditVersion === 1 && completed.length === traces.length &&
    [...calls.values()].every(event => event.status !== 'running');
  let status = 'no_known_match_in_observed_results';
  if (matched.length) status = 'source_match';
  else if (videoHosts.length || observed.size) status = 'video_result_needs_review';
  else if (!sourcesComplete) status = 'source_id_missing';
  else if (!traceComplete) status = 'incomplete_trace';
  return {status, sourcesComplete, traceComplete, searchCalls:calls.size, completedSearchCalls:completed.length,
    recordedSearchCalls:traces.length, sourceBvids:[...ids], observedBvids:[...observed], matched, videoHosts};
}
