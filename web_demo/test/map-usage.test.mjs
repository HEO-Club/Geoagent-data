import test from 'node:test';
import assert from 'node:assert/strict';
import { mapFromAnswer,needsMapLookup,mapFromGeocode,validCoordinates } from '../lib/map-reference.mjs';
import { publicTokenUsage,publicRateLimits } from '../lib/usage.mjs';
const result={location:'北京市天安门',confidence:'high',coordinates:null};
test('valid answer coordinates including zero are usable without another network call',()=>{
  const r={...result,coordinates:{lat:0,lon:0}};
  assert.ok(validCoordinates(r.coordinates));assert.equal(needsMapLookup(r),false);
  assert.equal(mapFromAnswer(r).referenceOnly,true);
  for(const c of [{lat:91,lon:1},{lat:1,lon:181},{lat:'1',lon:1},{lat:NaN,lon:1}]) assert.ok(!validCoordinates(c));
});
test('automatic name lookup respects uncertainty, local-only and self-test cases',()=>{
  assert.equal(needsMapLookup(result),true);
  assert.equal(needsMapLookup({...result,confidence:'low'}),false);
  assert.equal(needsMapLookup({...result,location:'图片工具集成自检'}),false);
  assert.equal(needsMapLookup({...result,location:'尚不能确定地点'}),false);
  for(const prompt of ['不要联网','不联网','仅本地处理','offline','no internet']) assert.equal(needsMapLookup(result,prompt),false);
});
test('geocode maps a unique WGS84 result but does not claim a camera position',()=>{
  const map=mapFromGeocode(result,{ok:true,result:{results:[{name:'天安门',location:{lon:116.397,lat:39.908,crs:'wgs84'}}],applied:{provider:'test'}}});
  assert.equal(map.status,'ready');assert.deepEqual(map.coordinates,{lon:116.397,lat:39.908});assert.equal(map.referenceOnly,true);assert.match(map.note,/不是精确拍摄点/);
});
test('ambiguous, duplicate, failed, invalid and unsupported-CRS responses are handled honestly',()=>{
  const hit=(lon,crs='wgs84')=>({name:'候选',location:{lon,lat:39,crs}});
  assert.equal(mapFromGeocode(result,{ok:false}).status,'unavailable');
  assert.equal(mapFromGeocode(result,{ok:true,result:{results:[]}}).status,'not_found');
  assert.equal(mapFromGeocode(result,{ok:true,result:{results:[hit(116,'gcj02')]}}).status,'not_found');
  assert.equal(mapFromGeocode(result,{ok:true,result:{results:[hit(116),hit(116)]}}).status,'ready');
  const map=mapFromGeocode(result,{ok:true,result:{results:[hit(116),hit(120)]}});
  assert.equal(map.status,'ambiguous');assert.equal(map.coordinates,undefined);assert.equal(map.candidates.length,2);
});
test('usage projects only valid numeric counters, never account or credential fields',()=>{
  const tokens=publicTokenUsage({total:{inputTokens:100,cachedInputTokens:20,outputTokens:5,reasoningOutputTokens:2,totalTokens:105,apiKey:'PRIVATE'},last:{totalTokens:-1},email:'PRIVATE'});
  assert.deepEqual(tokens.total,{inputTokens:100,cachedInputTokens:20,outputTokens:5,reasoningOutputTokens:2,totalTokens:105});
  assert.deepEqual(tokens.last,{});assert.doesNotMatch(JSON.stringify(tokens),/PRIVATE|apiKey|email/);
  assert.equal(publicTokenUsage(null),null);
});
test('quota snapshot contains only windows and does not turn percentages into money',()=>{
  const limits=publicRateLimits({rateLimits:{primary:{usedPercent:29,windowDurationMins:300,resetsAt:123},secondary:{usedPercent:11,windowDurationMins:10080,resetsAt:456},credits:{balance:'PRIVATE'},email:'PRIVATE'}});
  assert.equal(limits.primary.usedPercent,29);assert.doesNotMatch(JSON.stringify(limits),/PRIVATE|credits|email/);
});
