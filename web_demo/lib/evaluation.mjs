import {auditSearchSources} from './search-audit.mjs';
import {separation} from '../public/case-metrics.mjs';

export const levels = ['country','region','city','district'];
const normalize = value => typeof value === 'string' ? value.normalize('NFKC').trim().replace(/\s+/gu, ' ').toLowerCase() : '';
const regionNames = ['en','zh-Hans','zh-Hant'].map(locale =>
  new Intl.DisplayNames([locale], {type:'region', fallback:'none'}));
const countryCodes = new Map();
for (const first of 'ABCDEFGHIJKLMNOPQRSTUVWXYZ') {
  for (const second of 'ABCDEFGHIJKLMNOPQRSTUVWXYZ') {
    const code = first + second;
    if (!regionNames[0].of(code)) continue;
    const canonical = new Intl.Locale('und-' + code).region;
    for (const label of [code, ...regionNames.map(names => names.of(code))]) {
      const name = normalize(label);
      if (name) countryCodes.set(name, canonical);
    }
  }
}

function areaName(level, value) {
  const name = normalize(value);
  return level === 'country' ? countryCodes.get(name) ?? name : name;
}

export function scoreAdministrativeArea(prediction, reference = {}) {
  let parentIssue = null;
  const scores = {};
  for (const level of levels) {
    const value = reference[level];
    const accepted = (Array.isArray(value) ? value : [value]).map(name => areaName(level, name)).filter(Boolean);
    const actual = areaName(level, prediction?.[level]);
    if (!accepted.length) scores[level] = 'unlabelled';
    else if (!prediction) scores[level] = 'unstructured_prediction';
    else if (parentIssue) scores[level] = parentIssue;
    else if (!actual) {
      scores[level] = 'unanswered';
      parentIssue = 'parent_unanswered';
    }
    else if (accepted.includes(actual)) scores[level] = 'match';
    else {
      parentIssue = 'parent_mismatch';
      scores[level] = 'mismatch';
    }
  }
  return scores;
}

export function evaluateEvidence(run, reference = {}, toleranceMetres = 100) {
  const calls = new Map();
  for (const event of run.events ?? []) if (event.type === 'tool') calls.set(event.id,event);
  const receipts = [...calls.values()];
  const labelPoint = {lat:reference.lat ?? reference.latitude, lon:reference.lon ?? reference.longitude};
  const hasReferencePoint = reference.needs_review !== true && reference.precision === 'camera_point' &&
    Number.isFinite(labelPoint.lat) && Math.abs(labelPoint.lat) <= 90 && Number.isFinite(labelPoint.lon) && Math.abs(labelPoint.lon) <= 180;
  const pos = run.result?.positioning;
  const cameraClaim = pos?.precision === 'camera_point' && pos.coordinateStatus === 'verified' && run.map?.referenceOnly === false;
  const hasVerifiedPrediction = !!(cameraClaim && pos.comparisonImageId && receipts.some(e =>
    e.status === 'completed' && e.imageCount > 0 && e.comparisonImageId === pos.comparisonImageId));
  const missingLegacyReceipt = cameraClaim && run.searchAuditVersion !== 1 && !pos.comparisonImageId;
  const comparison = hasVerifiedPrediction && hasReferencePoint ? separation(labelPoint,run.result.coordinates) : null;
  const distanceMetres = comparison ? comparison.distanceKm * 1000 : null;
  const deliveries = name => receipts.filter(e => e.name === name && e.status === 'completed' &&
    (e.imageCount > 0 || (e.imageCount === undefined && /交付 [1-9]\d* 张实际图像/.test(e.summary)))).length;
  return {
    imageCount:run.imageCount ?? (run.imageUrl || run.engine?.imageAttached ? 1 : 0),
    levels:scoreAdministrativeArea(run.result?.administrativeArea, reference.administrativeArea),
    point:{hasVerifiedPrediction, hasReferencePoint, missingLegacyReceipt:!!missingLegacyReceipt, distanceMetres,
      exactReproduction:hasReferencePoint && !missingLegacyReceipt ? distanceMetres !== null && distanceMetres <= toleranceMetres : null},
    searches:receipts.filter(e => e.name?.startsWith('web_search__')).length,
    mapsDelivered:deliveries('map_layer_query__load_layer'), streetViewsDelivered:deliveries('streetview_query__capture'),
    audit:auditSearchSources(run,reference)
  };
}

// The manifest enumerates the population. Missing run files stay in the denominator.
export function summarizeCoverage(cases) {
  const groups = {};
  for (const entry of cases) {
    const group = entry.imageCount == null ? 'unknown' : entry.imageCount > 1 ? 'multiple' : entry.imageCount === 1 ? 'single' : 'text';
    const totals = groups[group] ??= {listed:0, completed:0, missing:0, unsuccessful:0,
      levels:Object.fromEntries(levels.map(level=>[level,{labelled:0,scored:0,matched:0}])), audit:{}};
    totals.listed++;
    for (const level of levels) {
      if (entry.levels[level] !== 'unlabelled') totals.levels[level].labelled++;
    }
    if (!entry.status) { totals.missing++; continue; }
    if (entry.status !== 'completed') { totals.unsuccessful++; continue; }
    totals.completed++;
    for (const level of levels) {
      if (['unlabelled','unstructured_prediction'].includes(entry.levels[level])) continue;
      totals.levels[level].scored++;
      if (entry.levels[level] === 'match') totals.levels[level].matched++;
    }
    const status = entry.audit.status;
    totals.audit[status] = (totals.audit[status] ?? 0) + 1;
  }
  return groups;
}
