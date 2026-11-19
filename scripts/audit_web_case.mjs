// Read-only audit of one explicitly selected run. Never starts a model turn,
// reads historic answers, or expects a specific location/distance to make QA pass.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir,writeFile} from 'node:fs/promises';
import {buildModelInput,textSha256,CASE_IMAGE_SHA256} from '../web_demo/lib/case-guide.mjs';
import {DEFAULT_LIVE_MODEL} from '../web_demo/lib/codex.mjs';
import {isGuidancePreamble} from '../web_demo/public/run-display.mjs';
const id=process.argv.find(a=>a.startsWith('--run='))?.slice(6);
assert.match(id||'',/^[a-f0-9-]{36}$/);
const base=process.env.GEOAGENT_URL||'http://127.0.0.1:4318';
const response=await fetch(`${base}/api/runs/${id}`);
assert.equal(response.status,200);
const run=await response.json();
assert.equal(run.status,'completed','Audit requires a completed real run');
assert.equal(run.mode,'live');
// Historical runs can explicitly request --model=gpt-6.2-sol.
const expectedModel=process.argv.find(a=>a.startsWith('--model='))?.slice(8)||DEFAULT_LIVE_MODEL;
assert.equal(run.engine.model,expectedModel);
assert.equal(run.engine.effort,'xhigh');
assert.equal(run.engine.imageAttached,true);
assert.equal(run.guidance.protocol,'hint_assisted');
assert.equal(run.guidance.clueCount,8);
assert.equal(run.guidance.mapOrientationCheck,true);
assert.equal(textSha256(buildModelInput(run)),run.modelInputSha256);
const imageResponse=await fetch(`${base}/api/runs/${id}/image`);
assert.equal(imageResponse.status,200);
assert.equal(createHash('sha256').update(Buffer.from(await imageResponse.arrayBuffer())).digest('hex'),CASE_IMAGE_SHA256);
assert.ok(run.events.every((e,i)=>e.seq===i+1),'SSE order must survive persistence');
const commentary=new Map();
for(const event of run.events){
  if(event.type==='delta')commentary.set(event.id,(commentary.get(event.id)||'')+event.text);
  else if(event.type==='analysis')commentary.set(event.id,event.text);
}
const firstPublicMessage=[...commentary.values()].find(text=>text.trim());
assert.ok(firstPublicMessage,'A live run must have public progress');
assert.equal(isGuidancePreamble(firstPublicMessage),false,'Opening must describe the scene, not enumerate supplied hints');
const tools=run.events.filter(e=>e.type==='tool'&&['completed','failed'].includes(e.status));
const mapCalls=tools.filter(e=>e.name==='map_layer_query__load_layer');
const streetCalls=tools.filter(e=>e.name?.startsWith('streetview_query__'));
const report={runId:id,status:run.status,model:run.engine.model,effort:run.engine.effort,
  imageSha256:CASE_IMAGE_SHA256,modelInputSha256:run.modelInputSha256,protocol:run.guidance.protocol,
  firstPublicMessage,
  elapsedMs:run.elapsedMs,toolMs:tools.reduce((sum,e)=>sum+(e.durationMs||0),0),
  toolCount:tools.length,failedCount:tools.filter(e=>e.status==='failed').length,
  restrictedCount:tools.filter(e=>/页面受限/.test(e.summary)).length,
  mapCallCount:mapCalls.length,mapActualImageDelivery:mapCalls.some(e=>e.status==='completed'&&/交付 \d+ 张实际图像/.test(e.summary)),
  streetviewCallCount:streetCalls.length,
  tools:tools.map(({name,status,purpose,summary,durationMs})=>({name,status,purpose,summary,durationMs})),
  result:run.result,sourceUrls:run.sourceUrls||[],
  note:'Checks validate provenance and transport, not whether the geographic answer is true. No expected location is hard-coded.'};
const destination=new URL('../.cache/web-case-audits/',import.meta.url);
await mkdir(destination,{recursive:true});
await writeFile(new URL(`${id}.json`,destination),JSON.stringify(report,null,2));
console.log(JSON.stringify(report,null,2));
