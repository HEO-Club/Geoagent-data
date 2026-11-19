// Presentation precision is separate from the model's qualitative confidence.
export const PRECISIONS = ['unknown', 'country', 'region', 'city', 'street', 'landmark', 'camera_point'];
export const DEFAULT_POSITIONING = { precision: 'unknown', detailedAddress: '', coordinateStatus: 'unknown', verificationSummary: '', sources: [] };
export function normalizePositioning(raw) {
  return { precision: PRECISIONS.includes(raw?.precision) ? raw.precision : 'unknown',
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
export function applyCoordinatePolicy(result, observedSources = []) {
  const p = normalizePositioning(result.positioning);
  const observed = new Set(observedSources.map(urlKey).filter(Boolean));
  p.sources = p.sources.filter(url => observed.has(urlKey(url)));
  const detailed = ['street', 'landmark', 'camera_point'].includes(p.precision) && p.detailedAddress.trim().length >= 8;
  const verified = detailed && p.precision === 'camera_point' && p.coordinateStatus === 'verified'
    && p.verificationSummary.trim().length >= 20 && p.sources.length > 0 && result.confidence === 'high';
  // A geocoder match or a confident city guess cannot unlock a camera-point claim.
  if (!verified && p.coordinateStatus === 'verified') p.coordinateStatus = 'reference';
  if (!verified && p.precision === 'camera_point') p.precision = 'landmark';
  const displayable = detailed && p.coordinateStatus !== 'unknown' && p.sources.length > 0;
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
