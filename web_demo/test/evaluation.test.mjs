import test from 'node:test';
import assert from 'node:assert/strict';
import {toPublicTool} from '../lib/codex.mjs';
import {auditSearchSources} from '../lib/search-audit.mjs';
import {evaluateEvidence, scoreAdministrativeArea, summarizeCoverage} from '../lib/evaluation.mjs';

function searchEvent(rows) {
  const item = {id:'search-one',tool:'web_search__keyword_search',status:'completed',result:{
    content:[{type:'text',text:JSON.stringify({ok:true,result:{results:rows}})}]}};
  return {type:'tool', ...toPublicTool(item, true, String)};
}
const bvid = 'BV1CDtizwEhE';
test('search audit matches source IDs from returned snippets and keeps short links unresolved', () => {
  const run = {searchAuditVersion:1, events:[searchEvent([
    {url:'https://b23.tv/short',title:'视频',snippet:'题目片段 ' + bvid},
    {url:'https://example.org',snippet:'sensitive text that should not persist'}])]};
  const ref = {source_video:bvid+'.mp4'};
  assert.equal(auditSearchSources(run,ref).status,'source_match');
  assert.doesNotMatch(JSON.stringify(run.events),/sensitive text/);
  assert.equal(auditSearchSources(run,{}).sourcesComplete,false);
  assert.equal(auditSearchSources(run,{sourceVideos:[bvid,null]}).sourcesComplete,false);
  assert.equal(auditSearchSources({events:[],sourceUrls:['https://b23.tv/foo']},ref).status,'video_result_needs_review');
  assert.equal(auditSearchSources({events:[]},ref).status,'incomplete_trace');
  assert.equal(auditSearchSources({events:[],searchAuditVersion:1},{}).status,'source_id_missing');
  const done = {type:'done',status:'completed',seq:1};
  const historySummary = {status:'completed',searchAuditVersion:1,events:[]};
  assert.equal(auditSearchSources(historySummary,ref).status,'incomplete_trace');
  assert.equal(auditSearchSources({...historySummary,events:[{...done,seq:3}]},ref).status,'incomplete_trace');
  assert.equal(auditSearchSources({...historySummary,events:[done]},ref).status,'no_known_match_in_observed_results');
});
test('a delivered screenshot of a restricted page cannot verify a camera point', () => {
  const result = {ok:true,result:{restriction:'captcha'},artifacts:{screenshot:'img_7'}};
  const item = {id:'page',tool:'web_page_read__open_result',status:'completed',result:{
    content:[{type:'text',text:JSON.stringify(result)},{type:'image'}]}};
  const receipt = toPublicTool(item, true, String);
  assert.equal(receipt.imageCount,1);
  assert.equal(receipt.comparisonImageId,undefined);
});
test('missing labels, aliases and country mismatches have distinct scoring outcomes', () => {
  const ref = {country:['JP','Japan','日本'],city:['Tokyo','东京']};
  const match = scoreAdministrativeArea({country:' ＪＰ ',city:'Tokyo'},ref);
  assert.deepEqual(match,{country:'match',region:'unlabelled',city:'match',district:'unlabelled'});
  const wrong = scoreAdministrativeArea({country:'UK',city:'Tokyo'},ref);
  assert.equal(wrong.city,'parent_mismatch');
  const groups = summarizeCoverage([
    {imageCount:1,levels:match,status:'completed',audit:{status:'source_match'}},
    {imageCount:3,levels:scoreAdministrativeArea(null,ref),status:null},
    {imageCount:1,levels:scoreAdministrativeArea(null,ref),status:'error'}
  ]);
  assert.equal(groups.multiple.missing,1);
  assert.equal(groups.single.unsuccessful,1);
  assert.deepEqual(groups.single.levels.city,{labelled:2,scored:1,matched:1});
  assert.equal(scoreAdministrativeArea({country:'日本'},{country:'JP'}).country,'match');
  assert.equal(scoreAdministrativeArea({country:'US',city:'New York'},{country:'United States',city:'New York'}).city,'match');
  assert.equal(scoreAdministrativeArea({country:'日本'},{country:'Japan'}).country,'match');
});

test('a labelled camera point and its returned image receipt enable distance scoring', () => {
  const point = {lat:0,lon:1};
  const run = {result:{coordinates:point,positioning:{precision:'camera_point',coordinateStatus:'verified',comparisonImageId:'img_3'}},
    map:{referenceOnly:false},events:[{type:'tool',id:'a',status:'completed',imageCount:1,comparisonImageId:'img_3'}]};
  assert.equal(evaluateEvidence(run,point).point.exactReproduction,null);
  const label = {...point,precision:'camera_point'};
  assert.equal(evaluateEvidence(run,label).point.distanceMetres,0);
  assert.equal(evaluateEvidence(run,{...label,needs_review:true}).point.exactReproduction,null);
  delete run.result.positioning.comparisonImageId;
  assert.equal(evaluateEvidence(run,label).point.exactReproduction,null);
});
