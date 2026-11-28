// Read a completed run before comparing it with an externally supplied reference.
// Reference coordinates stay in this local evaluator; no model/tool request receives them.
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { evaluateEvidence, scoreAdministrativeArea, summarizeCoverage } from './lib/evaluation.mjs';
const arg=name=>process.argv.find(s=>s.startsWith(`--${name}=`))?.slice(name.length+3);
const manifestPath = arg('manifest');
async function evaluateManifest(manifestPath) {
  const manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
  if (!Array.isArray(manifest.cases)) throw new Error('清单需要 cases 数组');
  const cases = [], seen = new Set(), usedRuns = new Set();
  for (const row of manifest.cases) {
    if (typeof row.id !== 'string' || !row.id.trim() || seen.has(row.id)) throw new Error('每个评测目标需要唯一 id');
    seen.add(row.id);
    if (row.imageCount != null && (!Number.isInteger(row.imageCount) || row.imageCount < 0)) throw new Error('imageCount 需要非负整数');
    const ref = row.reference ?? {};
    let raw = null;
    if (row.runFile) {
      try {
        raw = await readFile(path.resolve(path.dirname(manifestPath), row.runFile), 'utf8');
      } catch (error) {
        if (error.code !== 'ENOENT') throw error;
      }
    }
    if (raw === null) {
      cases.push({id:row.id, imageCount:row.imageCount ?? null, status:null, levels:scoreAdministrativeArea(null, ref.administrativeArea)});
      continue;
    }
    const run = JSON.parse(raw);
    if (!run.id || usedRuns.has(run.id)) throw new Error(`重复或缺少 run.id：${row.id}`);
    usedRuns.add(run.id);
    if (run.mode !== 'live') throw new Error(`评测需要真实运行记录：${row.id}`);
    const evidence = evaluateEvidence(run, ref);
    if (row.imageHashes && (!Array.isArray(run.imageHashes) || JSON.stringify(row.imageHashes) !== JSON.stringify(run.imageHashes))) {
      throw new Error(`输入图像与清单不一致：${row.id}`);
    }
    if (row.imageCount != null && row.imageCount !== evidence.imageCount) throw new Error(`图片数与记录不符：${row.id}`);
    cases.push({id:row.id, runId:run.id, status:run.status, protocol:run.guidance?.protocol || 'no_case_guide', ...evidence});
  }
  const screened = cases.filter(row => row.protocol === 'no_case_guide' && row.audit?.status === 'no_known_match_in_observed_results');
  const report = {coverage:summarizeCoverage(cases), screenedSubset:summarizeCoverage(screened), cases};
  const out = arg('out');
  if (out) {
    await mkdir(path.dirname(path.resolve(out)),{recursive:true});
    await writeFile(out,JSON.stringify(report,null,2),{flag:'wx'});
    console.log(JSON.stringify(report.coverage,null,2));
  } else console.log(JSON.stringify(report,null,2));
}

async function evaluateRun() {
  const reference = arg('reference') ? JSON.parse(await readFile(arg('reference'),'utf8')) : {};
  const id=arg('run');
  const lat=arg('expected-lat') === undefined ? (reference.lat ?? reference.latitude) : Number(arg('expected-lat'));
  const lon=arg('expected-lon') === undefined ? (reference.lon ?? reference.longitude) : Number(arg('expected-lon'));
  const hasPoint = lat != null || lon != null;
  const toleranceMetres=arg('tolerance-m')===undefined?100:Number(arg('tolerance-m'));
  if(!Number.isFinite(toleranceMetres)||toleranceMetres<=0)throw new Error('tolerance-m 必须为正数；默认100米仅为本地评价阈值，并非行业标准');
  if(!/^[a-f0-9-]{36}$/.test(id || '') || (hasPoint && (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat)>90 || Math.abs(lon)>180))) throw new Error('需要有效的 --run，参考坐标须成对给出');
  const base=process.env.GEOAGENT_URL || 'http://127.0.0.1:4318';
  const response=await fetch(`${base}/api/runs/${id}`);if(!response.ok)throw new Error('找不到调查');
  const run=await response.json();if(run.status!=='completed')throw new Error('仅比较已完成且已固定的结果');
  const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
  const resultSha256=sha(JSON.stringify(run.result));
  const imageCount = run.imageCount ?? (run.imageUrl ? 1 : 0);
  if (!Number.isInteger(imageCount) || imageCount < 0 || imageCount > 8) throw new Error('无效的图片数量');
  if (run.imageHashes && run.imageHashes.length !== imageCount) throw new Error('图片校验记录不完整');
  const imageHashes = [];
  for (let i = 0; i < imageCount; i++) {
    const route = `/api/runs/${id}/${i ? 'images/' + (i + 1) : 'image'}`;
    const response = await fetch(base + route);
    if (!response.ok) throw new Error(`无法取得第 ${i + 1} 张输入图`);
    const hash = sha(Buffer.from(await response.arrayBuffer()));
    if (run.imageHashes && hash !== run.imageHashes[i]) throw new Error(`第 ${i + 1} 张图片校验失败`);
    imageHashes.push(hash);
  }
  const imageSha256 = imageHashes[0] || null;
  const tools=new Map();for(const e of run.events || [])if(e.type==='tool')tools.set(e.id,e);
  const cliPoint = arg('expected-lat') !== undefined && arg('expected-lon') !== undefined;
  const pointPrecision = reference.precision ?? (cliPoint ? 'camera_point' : undefined);
  const evidence = evaluateEvidence(run, {...reference,lat,lon,precision:pointPrecision}, toleranceMetres);
  const {hasVerifiedPrediction, exactReproduction, distanceMetres} = evidence.point;
  const evaluation={runId:id,protocol:'答案已知条件下的隔离复现；非严格盲测',evaluatedAt:new Date().toISOString(),
    reference:{...reference,lat,lon,source:'用户提供的验收参考，未独立核验'},
    referenceAbsentFromPrompt:hasPoint ? !run.prompt.includes(String(lat))&&!run.prompt.includes(String(lon)) : null,
    evaluationEvidence:evidence,
    resultSha256,imageSha256,imageHashes,imageCount,engine:run.engine,createdAt:run.createdAt,finishedAt:run.finishedAt,elapsedMs:run.elapsedMs,
    tools:[...tools.values()],toolCounts:{total:tools.size,completed:[...tools.values()].filter(t=>t.status==='completed').length,failed:[...tools.values()].filter(t=>t.status==='failed').length},
    result:run.result,hasVerifiedPrediction,toleranceMetres,exactReproduction,distanceMetres,
    distanceMethod:distanceMetres === null ? null : '平均地球半径的大圆距离近似',
    usage:run.usage?.tokens || null,sourceUrls:run.sourceUrls || [],
    streaming:{commentaryChunks:run.events.filter(e=>e.type==='delta').length,answerChunks:run.events.filter(e=>e.type==='answer_delta').length}};
  const out=path.resolve(arg('out') || `web_demo/test-results/case-${id}-evaluation.json`);await mkdir(path.dirname(out),{recursive:true});
  await writeFile(out,JSON.stringify(evaluation,null,2),{flag:'wx'});
  console.log(JSON.stringify({file:out,runId:id,resultSha256,elapsedMs:run.elapsedMs,toolCounts:evaluation.toolCounts,exactReproduction:evaluation.exactReproduction,distanceMetres:evaluation.distanceMetres,referenceAbsentFromPrompt:evaluation.referenceAbsentFromPrompt},null,2));
}

if (manifestPath) await evaluateManifest(manifestPath);
else await evaluateRun();
