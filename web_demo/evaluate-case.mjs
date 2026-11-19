// Read a completed run before comparing it with an externally supplied reference.
// Reference coordinates stay in this local evaluator; no model/tool request receives them.
import { createHash } from 'node:crypto';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
const arg=name=>process.argv.find(s=>s.startsWith(`--${name}=`))?.slice(name.length+3);
const id=arg('run'),lat=Number(arg('expected-lat')),lon=Number(arg('expected-lon'));
const toleranceMetres=arg('tolerance-m')===undefined?100:Number(arg('tolerance-m'));
if(!Number.isFinite(toleranceMetres)||toleranceMetres<=0)throw new Error('tolerance-m 必须为正数；默认100米仅为本地评价阈值，并非行业标准');
if(!/^[a-f0-9-]{36}$/.test(id || '') || !Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat)>90 || Math.abs(lon)>180) throw new Error('需要 --run=<id> --expected-lat=<lat> --expected-lon=<lon>');
const base=process.env.GEOAGENT_URL || 'http://127.0.0.1:4318';
const response=await fetch(`${base}/api/runs/${id}`);if(!response.ok)throw new Error('找不到调查');
const run=await response.json();if(run.status!=='completed')throw new Error('仅比较已完成且已固定的结果');
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const resultSha256=sha(JSON.stringify(run.result));
const imageResponse=await fetch(`${base}/api/runs/${id}/image`);
const imageSha256=imageResponse.ok?sha(Buffer.from(await imageResponse.arrayBuffer())):null;
const tools=new Map();for(const e of run.events || [])if(e.type==='tool')tools.set(e.id,e);
const p=run.result.positioning,c=run.result.coordinates;
const verified=c && p?.precision==='camera_point' && p?.coordinateStatus==='verified' && run.map?.referenceOnly===false;
function greatCircleMetres(a,b){const rad=x=>x*Math.PI/180,dlat=rad(a.lat-b.lat),dlon=rad(a.lon-b.lon),h=Math.sin(dlat/2)**2+Math.cos(rad(a.lat))*Math.cos(rad(b.lat))*Math.sin(dlon/2)**2;return 6371008.8*2*Math.atan2(Math.sqrt(h),Math.sqrt(Math.max(0,1-h)));}
const distanceMetres=verified?greatCircleMetres(c,{lat,lon}):null;
const evaluation={runId:id,protocol:'答案已知条件下的隔离复现；非严格盲测',evaluatedAt:new Date().toISOString(),
  reference:{lat,lon,source:'用户提供的验收参考，未独立核验'},
  referenceAbsentFromPrompt:!run.prompt.includes(String(lat))&&!run.prompt.includes(String(lon)),
  resultSha256,imageSha256,engine:run.engine,createdAt:run.createdAt,finishedAt:run.finishedAt,elapsedMs:run.elapsedMs,
  tools:[...tools.values()],toolCounts:{total:tools.size,completed:[...tools.values()].filter(t=>t.status==='completed').length,failed:[...tools.values()].filter(t=>t.status==='failed').length},
  result:run.result,hasVerifiedPrediction:!!verified,toleranceMetres,exactReproduction:!!verified&&distanceMetres<=toleranceMetres,distanceMetres,
  distanceMethod:verified?'平均地球半径的大圆距离近似；不是测绘级误差':'未输出可核验的拍摄点，不计算虚假的坐标误差',
  usage:run.usage?.tokens || null,sourceUrls:run.sourceUrls || [],
  streaming:{commentaryChunks:run.events.filter(e=>e.type==='delta').length,answerChunks:run.events.filter(e=>e.type==='answer_delta').length}};
const out=path.resolve(arg('out') || `web_demo/test-results/case-${id}-evaluation.json`);await mkdir(path.dirname(out),{recursive:true});
await writeFile(out,JSON.stringify(evaluation,null,2),{flag:'wx'});
console.log(JSON.stringify({file:out,runId:id,resultSha256,elapsedMs:run.elapsedMs,toolCounts:evaluation.toolCounts,exactReproduction:evaluation.exactReproduction,distanceMetres:evaluation.distanceMetres,referenceAbsentFromPrompt:evaluation.referenceAbsentFromPrompt},null,2));
