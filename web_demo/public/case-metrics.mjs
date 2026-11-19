// Shared presentation/evaluation math. No reference point is sent to the model.
export function validPoint(p){return !!p&&Number.isFinite(p.lat)&&Number.isFinite(p.lon)&&Math.abs(p.lat)<=90&&Math.abs(p.lon)<=180;}
export function normalizeReference(raw){
  if(!validPoint(raw))throw new Error('参考坐标须为有效数值：纬度 -90..90，经度 -180..180');
  return {lat:raw.lat,lon:raw.lon,label:typeof raw.label==='string'?raw.label.slice(0,200):'用户提供的原始参考位置',source:'用户提供，未独立核验'};
}
export function selectCandidate(run){
  const r=run?.result,p=r?.positioning;
  if(p?.precision==='camera_point'&&p.coordinateStatus==='verified'&&run.map?.referenceOnly===false&&validPoint(r.coordinates))return {...r.coordinates,kind:'camera_point',label:p.detailedAddress||r.location,precision:'camera_point',method:'scene_match',basis:p.verificationSummary};
  if(validPoint(r?.approximatePosition))return {...r.approximatePosition,kind:'approximate'};
  if(['street','landmark'].includes(p?.precision)&&p?.detailedAddress&&validPoint(run.map?.coordinates||r.coordinates))return {...(run.map?.coordinates||r.coordinates),kind:'place_reference',label:p.detailedAddress,precision:p.precision,method:'tool_geocode',basis:'详细地点参考点，尚未确认拍摄位置'};
  return null;
}
export function separation(from,to){
  if(!validPoint(from)||!validPoint(to))return null;
  const rad=v=>v*Math.PI/180,lat1=rad(from.lat),lat2=rad(to.lat),dlat=lat2-lat1,dlon=rad(to.lon-from.lon);
  const h=Math.max(0,Math.min(1,Math.sin(dlat/2)**2+Math.cos(lat1)*Math.cos(lat2)*Math.sin(dlon/2)**2));
  const distanceKm=6371.0088*2*Math.atan2(Math.sqrt(h),Math.sqrt(1-h));
  const bearingDeg=distanceKm<0.000001?null:(Math.atan2(Math.sin(dlon)*Math.cos(lat2),Math.cos(lat1)*Math.sin(lat2)-Math.sin(lat1)*Math.cos(lat2)*Math.cos(dlon))*180/Math.PI+360)%360;
  const direction=bearingDeg===null?'重合':['北','东北偏北','东北','东北偏东','东','东南偏东','东南','东南偏南','南','西南偏南','西南','西南偏西','西','西北偏西','西北','西北偏北'][Math.round(bearingDeg/22.5)%16];
  return {distanceKm,bearingDeg,direction,method:'球面大圆距离近似；方位为原始参考点指向候选点，不是拍摄朝向'};
}
export function caseMetrics(run,reference=null){
  const candidate=selectCandidate(run),comparison=reference&&candidate?separation(reference,candidate):null;
  const tools=new Map();for(const e of run.events||[])if(e.type==='tool')tools.set(e.id,e);
  const evidence=[...new Set((run.result?.evidence||[]).filter(x=>typeof x==='string'&&x.trim()).map(x=>x.trim()))];
  const sources=[...new Set([...(run.result?.positioning?.sources||[]),...(run.result?.approximatePosition?.sources||[])])];
  return {runId:run.id,reference,candidate,comparison,elapsedMs:Number.isFinite(run.elapsedMs)?run.elapsedMs:null,
    toolCounts:{total:tools.size,completed:[...tools.values()].filter(t=>t.status==='completed').length,failed:[...tools.values()].filter(t=>t.status==='failed').length},
    clueCount:evidence.length,evidence,sourceCount:sources.length,sources,totalTokens:run.usage?.tokens?.total?.totalTokens??null,
    outcome:!candidate?'尚未形成可比较点位':candidate.kind==='camera_point'?'拍摄点候选，待独立复核':'区域或地点参考点，未完成精确定位',
    comparisonLabel:candidate?.kind==='camera_point'?'与参考点的距离':'候选代表点偏差（非拍摄点误差）'};
}
