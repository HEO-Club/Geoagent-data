import test from 'node:test';
import assert from 'node:assert/strict';
import {createFinalizationReminder} from '../lib/budget.mjs';
import {toPublicTool} from '../lib/codex.mjs';
test('restricted and empty responses do not masquerade as evidence',()=>{
  const item=result=>({id:'1',tool:'test',status:'completed',result:{content:[{type:'text',text:JSON.stringify({ok:true,result})}]}});
  assert.match(toPublicTool(item({restriction:'denied'}),true,x=>x).summary,/页面受限/);
  assert.match(toPublicTool(item({results:[]}),true,x=>x).summary,/没有匹配结果/);
});
test('finalization reminder is sent only once, without geographic answers',async()=>{
  let calls=0,accepted=0;
  const remind=createFinalizationReminder({active:()=>true,send:async text=>{calls++;assert.doesNotMatch(text,/柬埔寨|菲律宾|11\.610999/);},onAccepted:()=>accepted++});
  assert.equal(await remind('预算接近上限'),true);
  assert.equal(await remind('再次提醒'),false);
  assert.equal(calls,1);assert.equal(accepted,1);
});
test('inactive turn is not steered and rejection is not reported as accepted',async()=>{
  const inactive=createFinalizationReminder({active:()=>false,send:async()=>assert.fail()});
  assert.equal(await inactive('结束'),false);
  let accepted=0,rejected=0;
  const failed=createFinalizationReminder({active:()=>true,send:async()=>{throw Error('ended')},onAccepted:()=>accepted++,onRejected:()=>rejected++});
  assert.equal(await failed('结束'),false);assert.equal(accepted,0);assert.equal(rejected,1);
});
