// Presentation precision is separate from the model's qualitative confidence.
export const PRECISIONS = ['unknown', 'country', 'region', 'city', 'street', 'landmark', 'camera_point'];
export const DEFAULT_POSITIONING = { precision: 'unknown', detailedAddress: '', coordinateStatus: 'unknown', verificationSummary: '', sources: [] };
export function normalizePositioning(raw) {
  return { precision: PRECISIONS.includes(raw?.precision) ? raw.precision : 'unknown',
    ...(/^img_\d+$/.test(raw?.comparisonImageId) ? {comparisonImageId:raw.comparisonImageId} : {}),
    detailedAddress: typeof raw?.detailedAddress === 'string' ? raw.detailedAddress.slice(0, 1000) : '',
    coordinateStatus: ['unknown', 'reference', 'verified'].includes(raw?.coordinateStatus) ? raw.coordinateStatus : 'unknown',
    verificationSummary: typeof raw?.verificationSummary === 'string' ? raw.verificationSummary.slice(0, 3000) : '',
    sources: Array.isArray(raw?.sources) ? raw.sources.filter(s => typeof s === 'string' && /^https?:\/\//i.test(s)).slice(0, 12) : [] };
}
export function normalizeApproximatePosition(raw) {
  if(!raw || !Number.isFinite(raw.lat)||!Number.isFinite(raw.lon)||Math.abs(raw.lat)>90||Math.abs(raw.lon)>180)return null;
  if(!['country','region','city','street','landmark'].includes(raw.precision)||!['model_estimate','tool_geocode'].includes(raw.method))return null;
  if(typeof raw.label!=='string'||raw.label.trim().length<2||typeof raw.basis!=='string'||raw.basis.trim().length<12)return null;
  if(raw.method==='model_estimate'&&!['country','region','city'].includes(raw.precision))return null;
  return {lat:raw.lat,lon:raw.lon,label:raw.label.slice(0,600),precision:raw.precision,method:raw.method,basis:raw.basis.slice(0,2000),
    uncertaintyKm:Number.isFinite(raw.uncertaintyKm)&&raw.uncertaintyKm>0?raw.uncertaintyKm:null,
    sources:Array.isArray(raw.sources)?raw.sources.filter(s=>typeof s==='string'&&/^https?:\/\//i.test(s)).slice(0,12):[]};
}
export function publicSourceUrls(item) {
  if (item.status !== 'completed' || item.error) return [];
  const texts = (item.result?.content || []).filter(c => c.type === 'text').map(c => c.text);
  let payload; try { payload = JSON.parse(texts[0]); } catch { return []; }
  if (payload?.ok !== true) return [];
  // Only inspect successful observations, not arguments or provider diagnostics.
  const urls = JSON.stringify(payload.result ?? null).match(/https?:\/\/[^\s"<>\\]+/g) || [];
  return [...new Set(urls)].filter(url => {
    try { const u = new URL(url); return !u.username && !u.password && !/[?&](?:key|api_?key|token|secret)=/i.test(url); } catch { return false; }
  }).slice(0, 50);
}
function urlKey(value) { try { const u = new URL(value); u.hash = ''; return u.href.replace(/\/$/, ''); } catch { return ''; } }
export function applyCoordinatePolicy(result, observedSources = [], deliveredImageIds = []) {
  const p = normalizePositioning(result.positioning);
  const observed = new Set(observedSources.map(urlKey).filter(Boolean));
  p.sources = p.sources.filter(url => observed.has(urlKey(url)));
  const detailed = ['street', 'landmark', 'camera_point'].includes(p.precision) && p.detailedAddress.trim().length >= 8;
  const visualComparison = p.comparisonImageId && deliveredImageIds.includes(p.comparisonImageId);
  if (!visualComparison) delete p.comparisonImageId;
  const verified = detailed && p.precision === 'camera_point' && p.coordinateStatus === 'verified'
    && !!result.coordinates && visualComparison && p.verificationSummary.trim().length >= 20 && result.confidence === 'high';
  // A geocoder match or a confident city guess cannot unlock a camera-point claim.
  if (!verified && p.coordinateStatus === 'verified') p.coordinateStatus = 'reference';
  if (!verified && p.precision === 'camera_point') p.precision = 'landmark';
  const displayable = detailed && p.coordinateStatus !== 'unknown' && (p.sources.length > 0 || verified);
  const coordinates = displayable ? result.coordinates : null;
  const limitations = [...result.limitations];
  if (result.coordinates && !coordinates) limitations.push('精确坐标暂不展示：尚缺可核验的详细地点及坐标来源，不能用城市或区域中心代替拍摄点。');
  let approximatePosition=normalizeApproximatePosition(result.approximatePosition);
  if(approximatePosition){
    approximatePosition.sources=approximatePosition.sources.filter(url=>observed.has(urlKey(url)));
    if(approximatePosition.method==='tool_geocode'&&!approximatePosition.sources.length){
      // A source-less geocoder claim cannot be presented as tool-verified data.
      if(['country','region','city'].includes(approximatePosition.precision)){
        approximatePosition.method='model_estimate';approximatePosition.basis+='（未记录可核验工具来源，仅作为模型粗估。）';
      }else approximatePosition=null;
    }
  }
  return { ...result, coordinates, positioning: p, approximatePosition, limitations };
}

export const ROAD_GEOMETRY_TOOLS = new Set(['osm_query__query', 'osm_query__intersect', 'osm_query__near', 'osm_query__crossings']);
const STREET_OPEN = 'streetview_query__open';
const STREET_CAPTURE = 'streetview_query__capture';

/** Describe evidence missing from this run without judging the candidate or changing its coordinates. */
export function addSpatialEvidenceLimitations(result, receipts = []) {
  const latest = new Map();
  for (const receipt of receipts) {
    if (!receipt || typeof receipt.name !== 'string') continue;
    const id = receipt.id ?? receipt;
    // A late start notification cannot supersede a terminal receipt for the same call.
    if (receipt.status === 'running' && latest.has(id)) continue;
    latest.set(id, receipt);
  }
  const calls = [...latest.values()];
  const street = calls.filter(r => r.name === STREET_OPEN || r.name === STREET_CAPTURE);
  const captured = street.some(r => r.name === STREET_CAPTURE && r.status === 'completed' &&
    !r.restriction && Number.isSafeInteger(r.imageCount) && r.imageCount > 0);
  const additions = [];
  if (street.length && !captured) {
    const reasons = [];
    const noCoverage = r => (r.name === STREET_OPEN && r.status === 'completed' && r.coverage === false) ||
      (r.status === 'failed' && r.errorCode === 'no_coverage');
    const missingImage = r => r.name === STREET_CAPTURE && (r.status === 'completed' ||
      (r.status === 'failed' && (r.errorCode === 'image_delivery_failed' || r.diagnostics?.stage === 'image_delivery')));
    if (street.some(noCoverage)) reasons.push('有街景查询在所查范围内未发现覆盖');
    if (street.some(r => r.status === 'failed' && !noCoverage(r) && !missingImage(r))) {
      reasons.push('有街景工具调用失败');
    }
    if (street.some(missingImage)) {
      reasons.push('截图未交付可供比对的实际图像');
    } else if (street.some(r => r.name === STREET_OPEN && r.status === 'completed' && r.coverage === true)) {
      reasons.push('查询找到了附近全景，本轮尚无可供比对的街景截图');
    } else {
      reasons.push('本轮缺少可供比对的街景截图');
    }
    additions.push(reasons.join('，') + '。');
  }

  const osm = calls.filter(r => ROAD_GEOMETRY_TOOLS.has(r.name));
  const roadGeometry = osm.some(r => r.status === 'completed' && !r.restriction &&
    Number.isSafeInteger(r.roadGeometryCount) && r.roadGeometryCount > 0);
  if (osm.some(r => r.status === 'failed') && !roadGeometry) {
    additions.push('OSM 查询曾失败，本轮未取得可用于核验候选道路几何的线数据。');
  }
  const existing = result.limitations ?? [];
  const extra = additions.filter(note => !existing.includes(note));
  return extra.length ? { ...result, limitations: [...existing, ...extra] } : result;
}
