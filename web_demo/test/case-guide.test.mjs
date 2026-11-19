import test from 'node:test';
import assert from 'node:assert/strict';
import {BASE_PROMPT,CASE_IMAGE_SHA256,CASE_PIXEL_SHA256,CASE_CLUES,MAP_ORIENTATION_CHECK,matchCaseGuide,buildModelInput,textSha256} from '../lib/case-guide.mjs';
test('only the exact photo and matching question enable the explicitly requested eight clues',()=>{
  const guidance=matchCaseGuide({prompt:BASE_PROMPT,imageSha256:CASE_IMAGE_SHA256});
  assert.equal(guidance.protocol,'hint_assisted');assert.equal(guidance.clueCount,8);assert.equal(guidance.source,'user_supplied_hypotheses');
  assert.deepEqual(guidance.clues,CASE_CLUES);
  assert.equal(matchCaseGuide({prompt:BASE_PROMPT,imageSha256:'different'}),null);
  assert.equal(matchCaseGuide({prompt:BASE_PROMPT+'不要使用辅助线索',imageSha256:CASE_IMAGE_SHA256}),null);
  assert.equal(matchCaseGuide({prompt:BASE_PROMPT,imageSha256:CASE_IMAGE_SHA256,enabled:false}),null);
});
test('identical pixels survive PNG metadata changes but mismatched pixels never match',()=>{
  assert.ok(matchCaseGuide({prompt:'\n'+BASE_PROMPT+'\n',imageSha256:'changed-metadata',pixelSha256:CASE_PIXEL_SHA256}));
  assert.equal(matchCaseGuide({prompt:BASE_PROMPT,imageSha256:CASE_IMAGE_SHA256,pixelSha256:'different-pixels'}),null);
});
test('the model really receives the clues, with provenance and without answer coordinates',()=>{
  const run={prompt:BASE_PROMPT,guidance:matchCaseGuide({prompt:BASE_PROMPT,pixelSha256:CASE_PIXEL_SHA256})};
  const before=structuredClone(run),input=buildModelInput(run);
  for(const clue of CASE_CLUES)assert.ok(input.includes(clue));
  assert.match(input,/线索辅助核验，不是无提示盲测/);assert.match(input,/不能将其伪装/);
  assert.doesNotMatch(input,/11\.610999|102\.980165|Koh Kong|国公市/);
  assert.deepEqual(run,before);assert.match(textSha256(input),/^[a-f0-9]{64}$/);
  assert.equal(buildModelInput({prompt:'普通任务'}),'普通任务');
});
test('hint text preserves epistemic limits rather than declaring every supplied theory a fact',()=>{
  assert.match(CASE_CLUES.join(''),/待核验|待验证/);assert.match(CASE_CLUES[4],/年份|统计口径/);
  assert.match(CASE_CLUES[5],/不能写成独有/);assert.match(CASE_CLUES[7],/不能强解/);
});
test('new map protocol requires real map pixels without injecting a place or hiding provenance',()=>{
  const guidance=matchCaseGuide({prompt:BASE_PROMPT,pixelSha256:CASE_PIXEL_SHA256});
  assert.equal(guidance.version,3);assert.equal(guidance.mapOrientationCheck,true);
  const input=buildModelInput({prompt:BASE_PROMPT,guidance});
  assert.ok(input.includes(MAP_ORIENTATION_CHECK));
  assert.match(input,/map_layer_query__load_layer/);assert.match(input,/实际查看返回的图像/);
  assert.match(input,/道路轴向/);assert.match(input,/不能.*照片街道/);
  assert.doesNotMatch(MAP_ORIENTATION_CHECK,/11\.610999|102\.980165|Koh Kong|国公市/);
  const old={...guidance,version:2,profileId:'smart-street-eight-clues-v2'};
  assert.ok(!buildModelInput({prompt:BASE_PROMPT,guidance:old}).includes(MAP_ORIENTATION_CHECK));
});
