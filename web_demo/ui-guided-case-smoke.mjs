// Validate a real assisted run, without creating another paid/model turn.
import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {buildModelInput,textSha256} from './lib/case-guide.mjs';
const {chromium}=await import(process.env.GEOAGENT_PLAYWRIGHT?pathToFileURL(process.env.GEOAGENT_PLAYWRIGHT).href:'playwright');
const base=process.env.GEOAGENT_URL||'http://127.0.0.1:4318',id=process.argv.find(a=>a.startsWith('--run='))?.slice(6);
assert.match(id||'',/^[a-f0-9-]{36}$/);
const browser=await chromium.launch({headless:true,channel:'msedge'}),page=await browser.newPage({viewport:{width:1920,height:1200}}),errors=[],checks=[];
page.on('pageerror',e=>errors.push(e.message));
const out=path.resolve('web_demo/test-results');await mkdir(out,{recursive:true});
try{
  const r=await(await page.request.get(`${base}/api/runs/${id}`)).json();
  assert.equal(r.status,'completed');assert.equal(r.guidance.protocol,'hint_assisted');assert.equal(r.guidance.clueCount,8);
  assert.equal(r.engine.model,'gpt-6.1-sol');assert.equal(r.engine.effort,'xhigh');
  assert.equal(textSha256(buildModelInput(r)),r.modelInputSha256);assert.doesNotMatch(buildModelInput(r),/11\.610999|102\.980165|Koh Kong|国公市/);
  const resultHash=textSha256(JSON.stringify(r.result));checks.push('real xhigh turn includes eight external hypotheses, preserved provenance and no answer coordinates');
  await page.goto(`${base}/?run=${id}`);await page.locator('#result-content').waitFor({state:'visible',timeout:30000});
  assert.match(await page.locator('#run-mode-badge').innerText(),/线索辅助/);
  assert.doesNotMatch(await page.locator('#engine-detail').innerText(),/8条|八条|收到.*提示/);
  assert.doesNotMatch(await page.locator('#timeline').innerText(),/你提供的八条|加载8条|收到8个提示/);
  await page.locator('#about-button').click();await page.locator('#engine-technical summary').click();
  assert.match(await page.locator('#engine-tech-data').innerText(),/8条外部待核验假设/);
  assert.match(await page.locator('#engine-tech-data').innerText(),/你提供的八条线索/);
  await page.locator('[data-close="about-dialog"]').click();
  assert.match(await page.locator('#result-location').innerText(),/柬埔寨/);assert.match(await page.locator('#coordinates').innerText(),/12\.70.*104\.90/);
  assert.ok(await page.locator('.timeline-item[data-kind="tool"]').count()>=18);
  await page.screenshot({path:path.join(out,'19-guided-street-workbench.png')});
  await page.locator('#codex-response').screenshot({path:path.join(out,'20-guided-street-answer.png')});
  const mdDownload=page.waitForEvent('download');await page.locator('#export-button').click();
  const mdStream=await(await mdDownload).createReadStream();let markdown='';for await(const chunk of mdStream)markdown+=chunk.toString('utf8');
  assert.match(markdown,/外部线索辅助核验/);assert.match(markdown,/外部待核验线索/);
  checks.push('workbench restores actual answer, eighteen tool activities and assisted-mode badge');
  await page.goto(`${base}/presentation.html?run=${id}`);await page.waitForFunction(()=>document.querySelector('#board').getAttribute('aria-busy')==='false');
  assert.match(await page.locator('#state-tag').innerText(),/辅助核验/);assert.match(await page.locator('.findings-panel .eyebrow').innerText(),/非独立盲测/);
  assert.match(await page.locator('#distance-value').innerText(),/241\.3/);
  await page.locator('#board').screenshot({path:path.join(out,'21-guided-street-presentation.png')});checks.push('assisted presentation and honest post-run distance comparison');
  // Form opt-out is checked without submitting a model request: intercept POST only.
  await page.goto(base);await page.locator('.skill-chip').first().waitFor({timeout:30000});
  await page.locator('#new-session').click();await page.locator('#prompt').fill('仅检查辅助线索关闭开关，不运行模型');
  await page.locator('#use-case-guide').uncheck();await page.locator('#consent').check();
  let captured=null;await page.route('**/api/runs',route=>{if(route.request().method()!=='POST')return route.continue();captured=route.request().postDataJSON();return route.fulfill({status:400,json:{error:'浏览器测试已拦截请求，未调用模型'}});});
  await page.locator('#submit-button').click();await page.waitForFunction(()=>document.querySelector('#form-error').textContent.includes('浏览器测试已拦截'));
  assert.equal(captured.useCaseGuide,false);checks.push('explicit opt-out is sent by UI; intercepted QA did not create another run');
  const after=await(await page.request.get(`${base}/api/runs/${id}`)).json();assert.equal(textSha256(JSON.stringify(after.result)),resultHash);
  assert.deepEqual(errors,[]);const report={runId:id,checks,errors,resultSha256:resultHash,modelInputSha256:r.modelInputSha256,elapsedMs:r.elapsedMs};
  await writeFile(path.join(out,'guided-case-checks.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report,null,2));
}finally{await browser.close();}
