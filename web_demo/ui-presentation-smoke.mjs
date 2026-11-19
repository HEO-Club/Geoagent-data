// The real case is read-only. Synthetic precision tests are intercepted in-browser,
// never saved as runs and never used as presentation evidence.
import assert from 'node:assert/strict';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { mkdir, writeFile } from 'node:fs/promises';
import { randomUUID } from 'node:crypto';
const {chromium}=await import(process.env.GEOAGENT_PLAYWRIGHT?pathToFileURL(process.env.GEOAGENT_PLAYWRIGHT).href:'playwright');
const base=process.env.GEOAGENT_URL||'http://127.0.0.1:4318';
const id=process.argv.find(a=>a.startsWith('--run='))?.slice(6);
assert.match(id || '',/^[a-f0-9-]{36}$/);
const output=path.resolve('web_demo/test-results');await mkdir(output,{recursive:true});
const browser=await chromium.launch({headless:true,channel:process.env.GEOAGENT_BROWSER_CHANNEL||'msedge'});
const page=await browser.newPage({viewport:{width:1600,height:1000}});
const errors=[],checks=[];page.on('pageerror',e=>errors.push(e.message));
try {
  await page.goto(base);
  await page.locator('.skill-chip').first().waitFor({timeout:20000});
  await page.goto(`${base}/?run=${id}`);
  await page.locator('#result-content').waitFor({state:'visible'});
  const run=await(await page.request.get(`${base}/api/runs/${id}`)).json();
  assert.equal(run.engine.effort,'high');assert.ok(run.elapsedMs>0);
  assert.match(await page.locator('#elapsed-time').innerText(),/分.*秒/);
  assert.match(await page.locator('#presentation-link').getAttribute('href'),new RegExp(id));
  if(!run.result.coordinates){assert.ok(await page.locator('#map-marker').isHidden());assert.match(await page.locator('#coordinates').innerText(),/未核实|暂不展示/);}
  const firstClock=await page.locator('#elapsed-time').innerText();
  await page.waitForTimeout(1200);assert.equal(await page.locator('#elapsed-time').innerText(),firstClock);
  checks.push('actual high run, frozen elapsed, coordinate gating and real history restoration');
  await page.screenshot({path:path.join(output,'12-high-workbench.png'),fullPage:true});
  await page.goto(`${base}/presentation.html?run=${id}`);
  await page.waitForFunction(()=>document.querySelector('#board').getAttribute('aria-busy')==='false');
  assert.equal(await page.locator('#case-image').evaluate(img=>img.naturalWidth),431);
  assert.ok((await page.locator('#location').innerText()).includes(run.result.location) || run.result.positioning.detailedAddress);
  assert.equal(await page.locator('#public-steps li').count(),3);
  assert.doesNotMatch(await page.locator('#board').innerText(),/11\.610999|102\.980165/);
  await page.locator('#board').screenshot({path:path.join(output,'13-xunjing-case-presentation.png')});
  checks.push('real image, result, public progress and elapsed in PPT view; no target-coordinate contamination');
  await page.reload();await page.waitForFunction(()=>document.querySelector('#board').getAttribute('aria-busy')==='false');
  assert.match(await page.locator('#point').innerText(),/暂未确认|尚未形成/);
  await page.goto(`${base}/presentation.html?run=${id}&format=strip`);
  await page.waitForFunction(()=>document.querySelector('#board').getAttribute('aria-busy')==='false');
  await page.locator('#board').screenshot({path:path.join(output,'14-xunjing-case-banner.png')});
  checks.push('reload and compact PPT banner');
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await page.screenshot({path:path.join(output,'15-xunjing-presentation-mobile.png'),fullPage:true});
  checks.push('mobile presentation has no horizontal overflow');
  // Explicitly synthetic source-linked UI states: not real results and not screenshot assets.
  const fixtureId=randomUUID(),fixture={...run,id:fixtureId,imageUrl:null,elapsedMs:1000,events:[],result:{...run.result,location:'自动化测试夹具（非实际定位）',confidence:'high',coordinates:{lat:0,lon:0},positioning:{precision:'camera_point',detailedAddress:'自动化测试夹具，非实际地点',coordinateStatus:'verified',verificationSummary:'仅用于检查展示状态，不代表事实',sources:['https://example.org/test']}},map:{referenceOnly:false,coordinates:{lat:0,lon:0}}};
  await page.route(`**/api/runs/${fixtureId}`,route=>route.fulfill({json:fixture}));
  await page.goto(`${base}/presentation.html?run=${fixtureId}`);
  await page.waitForFunction(()=>document.querySelector('#point').textContent.includes('0.000000'));
  assert.match(await page.locator('#coordinate-kind').innerText(),/拍摄点/);
  fixture.result.positioning.precision='city';fixture.result.positioning.coordinateStatus='reference';
  await page.reload();await page.waitForFunction(()=>/暂未确认|尚未形成/.test(document.querySelector('#point').textContent));
  fixture.result.location='<img src=x onerror="window.injected=1">';
  await page.reload();await page.waitForFunction(()=>document.querySelector('#board').getAttribute('aria-busy')==='false');
  assert.equal(await page.evaluate(()=>window.injected),undefined);
  checks.push('synthetic only: verified zero coordinates, city-center suppression and inert untrusted text');
  assert.deepEqual(errors,[]);
  const report={runId:id,checks,errors,elapsedMs:run.elapsedMs,engine:run.engine};
  await writeFile(path.join(output,'presentation-checks.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report,null,2));
} finally {await browser.close();}
