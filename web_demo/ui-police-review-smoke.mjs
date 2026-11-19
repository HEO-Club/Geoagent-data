// Read-only QA of an actual completed run; no model calls or synthetic success screenshots.
import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
const {chromium}=await import(process.env.GEOAGENT_PLAYWRIGHT?pathToFileURL(process.env.GEOAGENT_PLAYWRIGHT).href:'playwright');
const base=process.env.GEOAGENT_URL||'http://127.0.0.1:4318',id=process.argv.find(a=>a.startsWith('--run='))?.slice(6);
assert.match(id||'',/^[a-f0-9-]{36}$/);
const out=path.resolve('web_demo/test-results');await mkdir(out,{recursive:true});
const browser=await chromium.launch({headless:true,channel:'msedge'}),page=await browser.newPage({viewport:{width:1920,height:1300}}),errors=[],checks=[];
page.on('pageerror',e=>errors.push(e.message));
try{
  const run=await(await page.request.get(`${base}/api/runs/${id}`)).json(),hash=createHash('sha256').update(JSON.stringify(run.result)).digest('hex');
  assert.equal(run.status,'completed');assert.equal(run.engine.model,'gpt-6.1-sol');assert.equal(run.engine.effort,'xhigh');
  assert.ok(run.result.approximatePosition);assert.equal(run.result.coordinates,null);
  const evaluation=await(await page.request.get(`${base}/api/runs/${id}/evaluation`)).json();
  assert.ok(evaluation.reference);assert.match(evaluation.comparisonLabel,/非拍摄点误差/);
  assert.doesNotMatch(run.prompt,/11\.610999|102\.980165/);
  await page.goto(`${base}/presentation.html?run=${id}`);
  await page.waitForFunction(()=>document.querySelector('#board').getAttribute('aria-busy')==='false');
  assert.match(await page.locator('#engine-label').innerText(),/Extra High/);
  assert.match(await page.locator('#point').innerText(),/10\.50.*106\.00/);
  assert.match(await page.locator('#reference-point').innerText(),/11\.610999.*102\.980165/);
  assert.match(await page.locator('#distance-value').innerText(),/351\.9/);
  assert.match(await page.locator('#position-note').innerText(),/模型粗估/);
  assert.match(await page.locator('#distance-label').innerText(),/非拍摄点误差/);
  assert.doesNotMatch(await page.locator('#board').innerText(),/X%|X小时|成功率提升|成本降低/);
  checks.push('real xhigh run with independent reference, approximate candidate, measured distance and no fabricated efficiency claims');
  const sizes={};for(const [selector,min]of [['#state-tag',17],['#precision',16],['#position-note',16],['#outcome',17],['#public-steps p',16],['footer',14]]){
    const size=await page.locator(selector).first().evaluate(el=>parseFloat(getComputedStyle(el).fontSize));assert.ok(size>=min,`${selector}=${size}`);sizes[selector]=size;
  }
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await page.locator('#board').screenshot({path:path.join(out,'16-xhigh-police-case.png')});
  checks.push('large-type desktop presentation, no horizontal overflow');
  await page.locator('.evidence-details summary').click();assert.equal(await page.locator('#evidence-items li').count(),evaluation.clueCount);
  const download=page.waitForEvent('download');await page.locator('#evaluation-download').click();assert.match((await download).suggestedFilename(),/evaluation.*\.json$/);
  await page.reload();await page.waitForFunction(()=>document.querySelector('#reference-point').textContent.includes('11.610999'));
  checks.push('reviewable clues, evaluation download and persisted reference after reload');
  await page.goto(`${base}/presentation.html?run=${id}&format=strip`);await page.waitForFunction(()=>document.querySelector('#board').getAttribute('aria-busy')==='false');
  await page.locator('#board').screenshot({path:path.join(out,'17-xhigh-police-compact.png')});
  await page.setViewportSize({width:390,height:844});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await page.screenshot({path:path.join(out,'18-xhigh-police-mobile.png'),fullPage:true});checks.push('compact layout and mobile no overflow');
  await page.goto(`${base}/?run=${id}`);await page.locator('#result-content').waitFor({state:'visible'});
  assert.match(await page.locator('#coordinates').innerText(),/10\.50.*106\.00/);assert.match(await page.locator('#coordinate-label').innerText(),/非拍摄点/);
  checks.push('workbench also labels approximate coordinates separately');
  const after=await(await page.request.get(`${base}/api/runs/${id}`)).json();assert.equal(createHash('sha256').update(JSON.stringify(after.result)).digest('hex'),hash);
  assert.deepEqual(errors,[]);const report={runId:id,checks,errors,fontSizes:sizes,resultSha256:hash,evaluation};
  await writeFile(path.join(out,'police-review-checks.json'),JSON.stringify(report,null,2));console.log(JSON.stringify({runId:id,checks,errors,fontSizes:sizes,distanceKm:evaluation.comparison.distanceKm,resultSha256:hash},null,2));
}finally{await browser.close();}
