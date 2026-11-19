import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import {mkdtemp,readFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {once} from 'node:events';
import {createApp} from '../server.mjs';
import {selectExtraHighEffort} from '../lib/codex.mjs';
import {normalizeApproximatePosition,applyCoordinatePolicy} from '../lib/positioning.mjs';
import {caseMetrics,selectCandidate,separation,normalizeReference} from '../public/case-metrics.mjs';
const approximate={lat:10.5,lon:106,label:'候选区域示意中心',precision:'region',method:'model_estimate',basis:'这是基于视觉特征形成的未核验区域代表点，不是拍摄点。',uncertaintyKm:250,sources:[]};
const result={location:'候选区域',summary:'公开结果',confidence:'low',coordinates:null,evidence:['可见道路线索','可见道路线索','建筑线索'],limitations:[],positioning:{precision:'region',detailedAddress:'',coordinateStatus:'reference',verificationSummary:'尚未实景对齐',sources:[]},approximatePosition:approximate};
test('explicit gpt-6.1-sol xhigh selection never silently downgrades or substitutes',()=>{
  const m={model:'gpt-6.1-sol',supportedReasoningEfforts:[{reasoningEffort:'high'},{reasoningEffort:'xhigh'}]};
  assert.deepEqual(selectExtraHighEffort({data:[m]}),{model:'gpt-6.1-sol',effort:'xhigh'});
  assert.throws(()=>selectExtraHighEffort({data:[{...m,model:'other'}]}),/未提供指定/);
  assert.throws(()=>selectExtraHighEffort({data:[{...m,supportedReasoningEfforts:['high']}]}),/未声明支持 xhigh/);
  assert.throws(()=>selectExtraHighEffort({data:[{...m,model:'gpt-6.2-sol'}]}),/未提供指定/);
  assert.deepEqual(selectExtraHighEffort({data:[{...m,model:'gpt-6.2-sol'},m]}),{model:'gpt-6.1-sol',effort:'xhigh'});
});
test('coarse estimates are separate from exact coordinates and cannot acquire verified status',()=>{
  const normalized=normalizeApproximatePosition(approximate);assert.deepEqual(normalized,approximate);
  assert.equal(normalizeApproximatePosition({...approximate,lat:91}),null);
  assert.equal(normalizeApproximatePosition({...approximate,precision:'street'}),null);
  assert.equal(normalizeApproximatePosition({...approximate,basis:'猜测'}),null);
  assert.equal(normalizeApproximatePosition({...approximate,uncertaintyKm:-1}).uncertaintyKm,null);
  const r=applyCoordinatePolicy({...result,coordinates:{lat:10.5,lon:106}},[]);
  assert.equal(r.coordinates,null);assert.ok(r.approximatePosition);assert.notEqual(r.positioning.coordinateStatus,'verified');
  const mislabeled=applyCoordinatePolicy({...result,approximatePosition:{...approximate,method:'tool_geocode'}},[]);
  assert.equal(mislabeled.approximatePosition.method,'model_estimate');
});
test('distance, antimeridian, coincidence and compass bearings are stable and explicitly approximate',()=>{
  assert.ok(Math.abs(separation({lat:0,lon:0},{lat:0,lon:1}).distanceKm-111.195)<.001);
  assert.equal(separation({lat:0,lon:0},{lat:0,lon:1}).direction,'东');
  assert.equal(separation({lat:0,lon:0},{lat:0,lon:0}).bearingDeg,null);
  assert.ok(separation({lat:0,lon:179.9},{lat:0,lon:-179.9}).distanceKm<23);
  assert.equal(separation({lat:91,lon:0},{lat:0,lon:0}),null);
  assert.throws(()=>normalizeReference({lat:'11',lon:1}),/有效数值/);
});
test('metrics count distinct reviewable clues, preserve unknown money/time and label regional distance',()=>{
  const run={id:'test',result,events:[]};const a=caseMetrics(run,{lat:0,lon:0});
  assert.equal(a.clueCount,2);assert.equal(a.elapsedMs,null);assert.equal(a.totalTokens,null);
  assert.match(a.comparisonLabel,/非拍摄点误差/);assert.equal(selectCandidate(run).kind,'approximate');
  assert.equal(selectCandidate({result:{...result,approximatePosition:null}}),null);
});
test('reference API is post-run only, survives restart and never enters model input, run file or report',async t=>{
  const folder=await mkdtemp(path.join(tmpdir(),'xunjing-review-test-')),store=path.join(folder,'runs'),referenceStore=path.join(folder,'references');let app;let release;
  const waiting=new Promise(r=>{release=r;});
  const start=async()=>{app=await createApp({store,referenceStore,liveRunner:async(run,emit)=>{await waiting;emit('result',{result});emit('done',{status:'completed'});}});app.server.listen(0,'127.0.0.1');await once(app.server,'listening');return `http://127.0.0.1:${app.server.address().port}`;};
  t.after(async()=>{release();if(app)await app.close();await rm(folder,{recursive:true,force:true});});
  let base=await start();
  const post=(url,body)=>fetch(url,{method:'POST',headers:{'Content-Type':'application/json','X-GeoAgent-Client':'web'},body:JSON.stringify(body)});
  const created=await(await post(base+'/api/runs',{mode:'live',consent:true,prompt:'Only image workflow',skills:[]})).json();
  const endpoint=`/api/runs/${created.id}/evaluation`,reference={lat:83.123451,lon:-170.456012,label:'验收点',apiKey:'SYNTHETIC_UNTRUSTED_FIELD'};
  assert.equal((await post(base+endpoint,{reference})).status,409);release();
  let snapshot;for(let i=0;i<50;i++){snapshot=await(await fetch(`${base}/api/runs/${created.id}`)).json();if(snapshot.status==='completed')break;await new Promise(r=>setTimeout(r,10));}
  assert.equal(snapshot.status,'completed');const before=JSON.stringify(snapshot.result);
  assert.equal((await post(base+endpoint,{reference:{lat:91,lon:0}})).status,400);
  const response=await post(base+endpoint,{reference});assert.equal(response.status,200);const evaluation=await response.json();assert.equal(evaluation.reference.lat,reference.lat);assert.ok(evaluation.comparison.distanceKm>0);
  assert.doesNotMatch(JSON.stringify(evaluation),/SYNTHETIC_UNTRUSTED_FIELD/);
  const report=await(await fetch(`${base}/api/runs/${created.id}/report`)).json();assert.equal(JSON.stringify(report.result),before);assert.doesNotMatch(JSON.stringify(report),/83\.123451|170\.456012/);
  const disk=await readFile(path.join(store,created.id,'run.json'),'utf8');assert.doesNotMatch(disk,/83\.123451|170\.456012/);
  await app.close();app=null;base=await start();const restored=await(await fetch(base+endpoint)).json();assert.equal(restored.reference.lat,reference.lat);
});
