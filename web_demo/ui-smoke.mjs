// Browser QA. --live consumes Codex usage and sends a test image to its model.
import assert from 'node:assert/strict';
import path from 'node:path';
import { mkdir, writeFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { existsSync } from 'node:fs';
import { randomUUID } from 'node:crypto';
import { exec, pythonPath } from './lib/codex.mjs';
const { chromium } = await import(process.env.GEOAGENT_PLAYWRIGHT ? pathToFileURL(process.env.GEOAGENT_PLAYWRIGHT).href : 'playwright');
const base = process.env.GEOAGENT_URL || 'http://127.0.0.1:4318';
const restoreId=process.argv.find(a=>a.startsWith('--restore-run='))?.split('=')[1];
const output = path.resolve('web_demo/test-results'); await mkdir(output,{recursive:true});
const browser = await chromium.launch({headless:true,channel:process.env.GEOAGENT_BROWSER_CHANNEL || 'msedge'});
const page = await browser.newPage({viewport:{width:1512,height:1100}});
const errors=[]; page.on('pageerror',e=>errors.push(e.message));
await page.addInitScript(() => {
  window.capturedPublicEvents=[];
  const Original=window.EventSource;
  window.EventSource=class extends Original {
    constructor(...args) { super(...args); this.addEventListener('message', e=>{ try { window.capturedPublicEvents.push(JSON.parse(e.data)); } catch {} }); }
  };
});
const checks=[]; let run; let nonce;
try {
  await page.goto(base);
  await page.locator('.skill-chip').first().waitFor({timeout:20000});
  assert.equal(await page.locator('#mode-demo').isVisible(),false);
  assert.equal(await page.locator('#mode-live').getAttribute('aria-pressed'),'true');
  assert.equal(await page.locator('#consent-wrap').isVisible(),true);
  const status=await(await page.request.get(base+'/api/status')).json();
  assert.equal(status.demoAvailable,false);
  const replay=await page.request.post(base+'/api/runs',{headers:{'X-GeoAgent-Client':'web'},data:{mode:'demo',prompt:'do not replay'}});
  assert.equal(replay.status(),400);
  checks.push('live-only UI and server reject fixed replay');
  await page.locator('.sample-chip').first().click();
  assert.doesNotMatch(await page.locator('#prompt').inputValue(),/模拟/);
  assert.equal(await page.locator('#submit-button').isEnabled(),false);
  checks.push('templates stay live and require explicit consent');
  await page.screenshot({path:path.join(output,'05-live-only-home.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await page.screenshot({path:path.join(output,'06-live-only-mobile.png'),fullPage:true});
  await page.setViewportSize({width:1512,height:1100}); checks.push('responsive layout');
  if (process.argv.includes('--live') || restoreId) {
    if (!restoreId) {
    let fixture=path.resolve('docs/reviews/assets/geoagent_pipeline_workflow.png');
    if (!existsSync(fixture)) {
      fixture=path.join(output,'generated-fixture.png');
      await exec(pythonPath(process.cwd()),['-c','from PIL import Image; import sys; Image.new("RGB",(1672,941),(120,160,180)).save(sys.argv[1])',fixture]);
    }
    nonce='GEO-LIVE-'+randomUUID().slice(0,8);
    await page.locator('#image-input').setInputFiles(fixture);
    await page.locator('#prompt').fill(`这是网页与真实 Codex 的集成自检，不是定位题，不要联网。校验串 ${nonce}，请在最终完整回答中原样保留。先给一条公开进度，然后用 GeoAgent MCP 读取本次图片的尺寸和格式，再计算矩形 [0,0,100,50] 的像素面积，不猜物理尺寸或地点。最终 location 写“图片工具集成自检”，coordinates 为 null。最终 summary 用至少120字中文说明刚才真实获得的结果、单位、校验串与限制，让网页能看到逐步生成的完整回答。`);
    await page.locator('.skill-chip').filter({hasText:'视觉线索提取'}).click();
    await page.locator('#consent').check();
    await page.locator('#submit-button').click();
    await page.locator('#run-meta').waitFor({state:'visible'});
    await page.waitForFunction(()=>window.capturedPublicEvents.some(e=>e.type==='answer_delta'&&e.text),null,{timeout:300000});
    const early=await page.evaluate(()=>({events:window.capturedPublicEvents,text:document.querySelector('#answer-text').textContent}));
    assert.ok(early.events.some(e=>e.type==='answer_delta'&&e.provisional));
    assert.ok(early.text.length>0);
    const first=early.events.findIndex(e=>e.type==='answer_delta'&&e.text);
    const result=early.events.findIndex(e=>e.type==='result');
    assert.ok(result<0||first<result);
    await page.locator('#codex-response').screenshot({path:path.join(output,'07-real-answer-streaming.png')});
    checks.push('real final-answer text arrives before final result, no artificial typewriter');
    } else {
      const archived=await(await page.request.get(base+'/api/runs/'+restoreId)).json();
      nonce=/GEO-LIVE-[a-f0-9]{8}/.exec(archived.prompt)?.[0];assert.ok(nonce);
      const early=archived.events.findIndex(e=>e.type==='answer_delta'&&e.text),final=archived.events.findIndex(e=>e.type==='result');
      assert.ok(early>=0 && final>early);
      await page.evaluate(id=>localStorage.setItem('geoagent.selectedRun',id),restoreId);
      checks.push('archived real answer deltas precede final result; no new model call in restoration QA');
    }
    await page.reload();
    await page.locator('#result-content').waitFor({state:'visible',timeout:180000});
    // A result may precede quota/map postprocessing and the terminal done event.
    await page.waitForFunction(()=>document.querySelector('#run-status').textContent.includes('调查已完成'),null,{timeout:45000});
    const id=await page.evaluate(()=>localStorage.getItem('geoagent.selectedRun'));
    run=await(await page.request.get(base+'/api/runs/'+id)).json();
    assert.equal(run.status,'completed');
    assert.equal(run.engine.provider,'codex-app-server');
    if(restoreId)assert.ok(['high','xhigh'].includes(run.engine.effort));else assert.equal(run.engine.effort,'xhigh');
    assert.ok(run.engine.threadId&&run.engine.turnId&&run.engine.imageAttached);
    assert.match(run.result.summary,new RegExp(nonce));
    assert.match(run.result.summary,/1672|941/);
    assert.match(run.result.summary,/5000|5,000/);
    assert.equal(await page.locator('#answer-text').innerText(),run.result.summary);
    assert.ok(run.events.filter(e=>e.type==='tool'&&e.status==='completed').length>=2);
    assert.ok(run.events.filter(e=>e.type==='answer_delta'&&e.text).length>3);
    checks.push('new image + nonce answered by real Codex and actual MCP tools');
    checks.push('refresh restores stream without duplication, authoritative answer matches backend');
    await page.locator('#codex-response').scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(output,'08-real-codex-answer.png'),fullPage:true});
    await page.locator('#tab-evidence').click(); assert.ok(await page.locator('#evidence-list').innerText());
    const downloadPromise=page.waitForEvent('download'); await page.locator('#export-button').click();
    assert.match((await downloadPromise).suggestedFilename(),/\.md$/); checks.push('evidence and report download');
  }
  assert.deepEqual(errors,[]);
  const report={checks,errors,nonce,runId:run?.id,engine:run?.engine,answerEvents:run?.events.filter(e=>e.type==='answer_delta').length,
    tools:run?.events.filter(e=>e.type==='tool'&&e.status==='completed').map(e=>e.name)};
  await writeFile(path.join(output,'live-only-checks.json'),JSON.stringify(report,null,2)); console.log(JSON.stringify(report,null,2));
} finally { await browser.close(); }
