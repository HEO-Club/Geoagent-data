import test from 'node:test';
import assert from 'node:assert/strict';
import { applyCoordinatePolicy, publicSourceUrls, normalizePositioning } from '../lib/positioning.mjs';
import { selectHighEffort } from '../lib/codex.mjs';
import { needsMapLookup } from '../lib/map-reference.mjs';
const source='https://example.org/public-road';
const base={location:'区域候选',summary:'公开摘要',coordinates:{lat:10,lon:100},confidence:'high',limitations:[],evidence:[],
  positioning:{precision:'camera_point',detailedAddress:'已核验城市公共道路交叉口',coordinateStatus:'verified',verificationSummary:'已对照公开实景的道路转折、围墙和固定建筑相对位置。',sources:[source]}};
test('high must be supported by the selected model; no silent model switch or downgrade',()=>{
  const m={model:'test-default',isDefault:true,supportedReasoningEfforts:[{reasoningEffort:'medium'},{reasoningEffort:'high'}]};
  assert.deepEqual(selectHighEffort({data:[m]}),{model:'test-default',effort:'high'});
  assert.throws(()=>selectHighEffort({data:[m]},'other'),/未找到/);
  assert.throws(()=>selectHighEffort({data:[{...m,supportedReasoningEfforts:['medium']}]}),/未声明支持 high/);
});
test('a real source and detailed camera-point verification unlock coordinates, without mutating input',()=>{
  const before=structuredClone(base),r=applyCoordinatePolicy(base,[source]);
  assert.equal(r.positioning.coordinateStatus,'verified');assert.deepEqual(r.coordinates,base.coordinates);assert.deepEqual(base,before);
});
test('city centers, invented sources, low confidence and missing alignment cannot claim an exact camera point',()=>{
  const cases=[
    {precision:'city'}, {detailedAddress:''}, {sources:['https://invented.example/']}, {verificationSummary:'猜测'}
  ];
  for(const p of cases){const r=applyCoordinatePolicy({...base,positioning:{...base.positioning,...p}},[source]);assert.notEqual(r.positioning.coordinateStatus,'verified');}
  assert.equal(applyCoordinatePolicy({...base,confidence:'low'},[source]).positioning.coordinateStatus,'reference');
  assert.equal(applyCoordinatePolicy({...base,positioning:{...base.positioning,precision:'city'}},[source]).coordinates,null);
  assert.equal(applyCoordinatePolicy(base,[]).coordinates,null);
  assert.equal(needsMapLookup({...base,coordinates:null,positioning:{...base.positioning,precision:'city'}}),false);
});
test('reference landmark coordinates remain explicitly non-camera coordinates',()=>{
  const r=applyCoordinatePolicy({...base,positioning:{...base.positioning,precision:'landmark'}},[source]);
  assert.equal(r.positioning.coordinateStatus,'reference');assert.ok(r.coordinates);
});
test('source audit reads only successful observations, never tool arguments or secrets',()=>{
  const result={status:'completed',arguments:{url:'https://private.example'},result:{content:[{type:'text',text:JSON.stringify({ok:true,result:{url:source,secret:'https://example.org/?api_key=private'}})}]}};
  assert.deepEqual(publicSourceUrls(result),[source]);
  assert.deepEqual(publicSourceUrls({...result,status:'failed'}),[]);
  assert.deepEqual(publicSourceUrls({...result,result:{content:[{type:'text',text:'{"ok":false}'}]}}),[]);
  assert.deepEqual(publicSourceUrls({...result,result:{content:[{type:'text',text:'{"ok":true}'}]}}),[]);
  assert.equal(normalizePositioning({precision:'bad',coordinateStatus:'bad'}).precision,'unknown');
});
