import test from 'node:test';
import assert from 'node:assert/strict';
import { addSpatialEvidenceLimitations, applyCoordinatePolicy, publicSourceUrls, normalizePositioning } from '../lib/positioning.mjs';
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
  const input = {...base,positioning:{...base.positioning,comparisonImageId:'img_3'}};
  const before=structuredClone(input),r=applyCoordinatePolicy(input,[source],['img_3']);
  assert.equal(r.positioning.coordinateStatus,'verified');assert.deepEqual(r.coordinates,base.coordinates);assert.deepEqual(input,before);
  assert.equal(applyCoordinatePolicy(input,[source],['img_1']).positioning.coordinateStatus,'reference');
  assert.equal(applyCoordinatePolicy(base,[source]).positioning.coordinateStatus,'reference');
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

const open = {id:'open', name:'streetview_query__open', status:'completed'};
const capture = {id:'capture', name:'streetview_query__capture', status:'completed'};
const osm = {id:'osm', name:'osm_query__query', status:'failed'};

test('streetview gaps distinguish coverage, missing image delivery and tool failures', () => {
  const cases = [
    [[{...open, coverage:false}], /所查范围内未发现覆盖/],
    [[{...open, coverage:true, imageCount:1}], /找到了附近全景.*尚无可供比对的街景截图/],
    [[{...capture, imageCount:0, comparisonImageId:'img_1'}], /截图未交付/],
    [[{...capture, status:'failed', errorCode:'image_delivery_failed'}], /截图未交付/],
    [[{...open, status:'failed', errorCode:'tls_eof'}], /街景工具调用失败/],
    [[{...capture, status:'running', imageCount:1}], /缺少可供比对的街景截图/],
    [[{...open, coverage:false}, {...capture, status:'failed', errorCode:'tls_eof'}], /未发现覆盖.*调用失败/],
  ];
  for (const [receipts, expected] of cases) {
    const result = addSpatialEvidenceLimitations(base, receipts);
    assert.equal(result.limitations.length, 1);
    assert.match(result.limitations[0], expected);
  }
  assert.deepEqual(base.limitations, []);
});

test('only actual successful capture delivery removes the run-wide image gap', () => {
  const result = {...base, limitations:['候选位置尚待核验。']};
  const received = {...capture, imageCount:1};
  const failed = {...capture, id:'failed', status:'failed', errorCode:'permission_denied'};
  const otherTool = {...received, name:'satellite_imagery_query__retrieve'};
  assert.equal(addSpatialEvidenceLimitations(result, [failed, otherTool]).limitations.length, 2);
  assert.equal(addSpatialEvidenceLimitations(result, [{...received, restriction:'denied'}]).limitations.length, 2);
  assert.deepEqual(addSpatialEvidenceLimitations(result, [failed, received]), result);
  assert.deepEqual(addSpatialEvidenceLimitations(result, [otherTool]), result);
});

test('OSM gaps depend on failed geometry-capable calls and positive road geometry in a successful receipt', () => {
  const notes = receipts => addSpatialEvidenceLimitations(base, receipts).limitations;
  for (const name of ['osm_query__query','osm_query__intersect','osm_query__near','osm_query__crossings']) {
    assert.match(notes([{...osm, name}])[0], /未取得可用于核验候选道路几何的线数据/);
  }
  const completed = {...osm, id:'next', status:'completed', candidateCount:10};
  assert.equal(notes([osm, completed]).length, 1);
  assert.equal(notes([osm, {...completed, roadGeometryCount:0}]).length, 1);
  assert.equal(notes([osm, {...completed, roadGeometryCount:1, status:'failed'}]).length, 1);
  assert.equal(notes([osm, {...completed, roadGeometryCount:1, name:'osm_query__count'}]).length, 1);
  assert.deepEqual(notes([osm, {...completed, roadGeometryCount:1}]), []);
  assert.deepEqual(notes([completed, {...osm, name:'osm_query__count'}]), []);
  assert.deepEqual(notes([]), []);
});

test('final receipts govern combined limitations without touching other result fields or duplicating notes', () => {
  const input = {...base, limitations:['已有说明。']};
  const before = structuredClone(input);
  const started = {...osm, status:'running'};
  const noGeometry = {...osm, status:'completed', candidateCount:1};
  const delivered = {...capture, imageCount:1};
  assert.deepEqual(addSpatialEvidenceLimitations(input, [osm, noGeometry, {...capture, status:'running'}, delivered]), input);
  const final = [{...open, coverage:true}, osm, started];
  const withNotes = addSpatialEvidenceLimitations(input, final.values());
  assert.equal(withNotes.limitations.length, 3);
  assert.deepEqual({...withNotes, limitations:input.limitations}, input);
  assert.deepEqual(addSpatialEvidenceLimitations(withNotes, final), withNotes);
  assert.deepEqual(input, before);
});
