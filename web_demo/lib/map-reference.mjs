export function validCoordinates(value) {
  return value && Number.isFinite(value.lat) && Number.isFinite(value.lon) && Math.abs(value.lat) <= 90 && Math.abs(value.lon) <= 180;
}

export function needsMapLookup(result, prompt = '') {
  if (result?.positioning && (!['street','landmark','camera_point'].includes(result.positioning.precision) || !result.positioning.detailedAddress || !result.positioning.sources?.length)) return false;
  if (validCoordinates(result?.coordinates)) return false;
  if (!['high', 'medium'].includes(result?.confidence)) return false;
  const place = result?.location?.trim();
  if (!place || place.length > 600 || /自检|集成测试|无法|未能|不能确定|尚未|不确定|未知|unknown|uncertain|self.?test/i.test(place)) return false;
  if (/不要联网|不联网|禁止联网|禁止.*外部|仅.{0,8}本地|离线|do not (?:browse|use.*internet)|offline|no internet|local.only/i.test(prompt)) return false;
  return true;
}

export function mapFromAnswer(result) {
  const a=result?.approximatePosition;
  if(!validCoordinates(result?.coordinates)&&validCoordinates(a))return {status:'ready',coordinates:{lat:a.lat,lon:a.lon},label:a.label,source:a.method,referenceOnly:true,approximate:true,
    note:a.method==='model_estimate'?'模型粗估的区域代表点，不是精确拍摄点。':'候选区域的地理编码参考点，尚未实景核验。'};
  if (!validCoordinates(result?.coordinates)) return null;
  const verified = result.positioning?.coordinateStatus === 'verified' && result.positioning.precision === 'camera_point';
  return { status: 'ready', coordinates: result.coordinates, label: result.positioning?.detailedAddress || result.location, source: 'answer', referenceOnly: !verified,
    note: verified ? '拍摄点坐标 · 已有公开实景核验依据，仍可独立复核。' : '详细地点的参考坐标；不代表已经核验的精确拍摄位置。' };
}

export function mapFromGeocode(result, payload) {
  if (!payload?.ok) return { status: 'unavailable', label: result.location, note: '地图定位服务暂不可用，未猜测坐标。' };
  const data = payload.result;
  const rows = data?.results || data?.candidates || [];
  const candidates=[];
  for (const row of rows) {
    const point = row.location || { lat: row.latitude, lon: row.longitude };
    const coordinates = { lat: point.lat, lon: point.lon };
    if (!validCoordinates(coordinates)) continue;
    if (point.crs && point.crs.toLowerCase() !== 'wgs84') continue;
    if (candidates.some(c => Math.abs(c.coordinates.lat-coordinates.lat)<0.00001 && Math.abs(c.coordinates.lon-coordinates.lon)<0.00001)) continue;
    candidates.push({ coordinates, label: String(row.formatted_address || row.display_name || row.name || result.location).slice(0,600) });
  }
  if (!candidates.length) return { status:'not_found',label:result.location,note:'没有找到可核验的地点坐标，未猜测位置。' };
  if (candidates.length > 1) return { status:'ambiguous',label:result.location,candidates:candidates.slice(0,10),note:'找到多个同名候选；地图展示候选参考点，不自动认定其中一个。' };
  return { status:'ready',...candidates[0],source:'geocode',provider:data?.applied?.provider || 'configured-geocoder',referenceOnly:true,
    note:'根据结论地名匹配的参考点，可能为地标或行政区中心，不是精确拍摄点。' };
}
