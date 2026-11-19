import test from 'node:test';
import assert from 'node:assert/strict';
import {isGuidancePreamble,isGuidanceSetupPhase} from '../public/run-display.mjs';
import {BASE_PROMPT,CASE_IMAGE_SHA256,matchCaseGuide,buildModelInput,textSha256} from '../lib/case-guide.mjs';

test('setup banner can be relocated only for an assisted run',()=>{
  const event={type:'phase',label:'线索辅助核验',detail:'本轮加载8条外部待核验线索'};
  assert.equal(isGuidanceSetupPhase(event,true),true);
  assert.equal(isGuidanceSetupPhase(event,false),false);
  assert.equal(isGuidanceSetupPhase({...event,label:'调查开始'},true),false);
});
test('opening source/count announcements are identified without deleting actual observations',()=>{
  for(const value of ['你提供的八条线索会作为待核验假设','我已收到8个提示，先核查品牌','八项外部待核验假设需要核验','本轮是线索辅助核验'])assert.equal(isGuidancePreamble(value),true,value);
  for(const value of ['照片中有8条道路，招牌可见黄色图形。','图中有八个方孔。','还未收到工具结果。','先检查绿色棚布的图形，再放大白色路牌。'])assert.equal(isGuidancePreamble(value),false,value);
});
test('new guide version gives opening style guidance without changing the archived v1 input',()=>{
  const guide=matchCaseGuide({prompt:BASE_PROMPT,imageSha256:CASE_IMAGE_SHA256});
  assert.equal(guide.version,3);
  assert.match(buildModelInput({prompt:BASE_PROMPT,guidance:guide}),/不清点提示数量/);
  const archived={prompt:BASE_PROMPT,guidance:{...guide,version:1}};
  assert.doesNotMatch(buildModelInput(archived),/公开进度的呈现顺序/);
  assert.match(textSha256(buildModelInput(archived)),/^[a-f0-9]{64}$/);
});
