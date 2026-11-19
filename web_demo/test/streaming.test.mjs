import test from 'node:test';
import assert from 'node:assert/strict';
import { partialResult, CodexMessageStream } from '../lib/streaming.mjs';

test('partial JSON exposes only top-level public location/summary, never other fields', () => {
  assert.deepEqual(partialResult('{"location":"巴黎","summary":"正在流'), { location:'巴黎', summary:'正在流' });
  assert.deepEqual(partialResult('{"evidence":[{"summary":"PRIVATE"}],"summary":"PUBLIC"'), { summary:'PUBLIC' });
  assert.deepEqual(partialResult('{"other":{"summary":"PRIVATE"},"confidence":null,"summary":"PUB'), { summary:'PUB' });
  assert.deepEqual(partialResult('not JSON PRIVATE'), {});
});

test('incremental strings handle quotes, escaped newlines, Unicode, split escape and surrogate pairs', () => {
  const value = { location:'带"引号"', summary:'第一行\n第二行 🧭 \\ END' };
  const raw = JSON.stringify(value);
  let last = '';
  for (let i = 1; i <= raw.length; i++) {
    const summary = partialResult(raw.slice(0,i)).summary || '';
    assert.ok(summary.startsWith(last));
    assert.ok(value.summary.startsWith(summary)); last = summary;
  }
  assert.equal(last, value.summary);
  assert.equal(partialResult('{"summary":"\\u5317\\u4e').summary, '北');
  assert.equal(partialResult('{"summary":"\\ud83e').summary, '');
  assert.equal(partialResult('{"summary":"\\ud83e\\udded').summary, '🧭');
});

test('real assistant message deltas yield final answer before item completion, then authoritative reconciliation', () => {
  const events=[]; const stream=new CodexMessageStream((type,data)=>events.push({type,...data}));
  stream.onNotification('item/started',{item:{id:'f',type:'agentMessage',phase:'final_answer'}});
  const raw=JSON.stringify({location:'本地自检',summary:'这是一段真实生成的完整回答。',coordinates:null,evidence:[]});
  for (let i=0;i<raw.length;i+=3) stream.onNotification('item/agentMessage/delta',{itemId:'f',delta:raw.slice(i,i+3)});
  assert.equal(events.filter(e=>e.type==='answer_delta').map(e=>e.text).join(''),'这是一段真实生成的完整回答。');
  assert.ok(events.filter(e=>e.type==='answer_delta').length>3);
  assert.equal(stream.finalText,'');
  stream.onNotification('item/completed',{item:{id:'f',type:'agentMessage',text:raw,phase:'final_answer'}});
  assert.equal(stream.finalText,raw);
  assert.equal(events.at(-1).replace,true);
  assert.equal(events.at(-1).text,'这是一段真实生成的完整回答。');
});

test('commentary streams separately; reasoning, logs and arbitrary tools are ignored', () => {
  const events=[]; const stream=new CodexMessageStream((type,data)=>events.push({type,...data}));
  stream.onNotification('item/started',{item:{id:'a',type:'agentMessage',phase:'commentary'}});
  stream.onNotification('item/agentMessage/delta',{itemId:'a',delta:'公开进度'});
  stream.onNotification('item/reasoning/textDelta',{delta:'PRIVATE_REASONING'});
  stream.onNotification('item/reasoning/summaryTextDelta',{delta:'PRIVATE_REASONING_SUMMARY'});
  stream.onNotification('item/commandExecution/outputDelta',{delta:'PRIVATE_LOG'});
  stream.onNotification('item/completed',{item:{id:'secret',type:'reasoning',text:'PRIVATE_REASONING'}});
  stream.onNotification('item/completed',{item:{id:'a',type:'agentMessage',phase:'commentary',text:'公开进度'}});
  assert.deepEqual(events.map(e=>e.type),['delta','message_done']);
  assert.doesNotMatch(JSON.stringify(events),/PRIVATE/);
});

test('phase missing streams only schema strings; completed-only messages get a fallback', () => {
  const events=[]; const stream=new CodexMessageStream((type,data)=>events.push({type,...data}));
  stream.onNotification('item/agentMessage/delta',{itemId:'x',delta:'{"summary":"回答'});
  assert.equal(events[0].text,'回答');
  stream.onNotification('item/completed',{item:{id:'a',type:'agentMessage',phase:'commentary',text:'公开进度'}});
  assert.equal(events[1].type,'analysis');
});
