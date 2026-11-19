import assert from 'node:assert/strict';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {mkdir,writeFile} from 'node:fs/promises';
const {chromium}=await import(process.env.GEOAGENT_PLAYWRIGHT?pathToFileURL(process.env.GEOAGENT_PLAYWRIGHT).href:'playwright');
const browser=await chromium.launch({headless:true,channel:process.env.GEOAGENT_BROWSER_CHANNEL||'msedge'});
const page=await browser.newPage({viewport:{width:1512,height:1100}});
const base=process.env.GEOAGENT_URL||'http://127.0.0.1:4318';
const output=path.resolve('web_demo/test-results');await mkdir(output,{recursive:true});
const restoreId=process.argv.find(a=>a.startsWith('--restore-run='))?.split('=')[1];
const errors=[];page.on('pageerror',e=>errors.push(e.message));const checks=[];let run;
try{
 await page.goto(base);await page.locator('.skill-chip').first().waitFor({timeout:20000});
 assert.doesNotMatch(await page.locator('#workspace').innerText(),/Codex|GPT-6|App Server/);
 assert.match(await page.locator('#engine-title').innerText(),/GeoAgent/);
 await page.waitForFunction(()=>document.querySelector('#continents').getAttribute('d').length>10000);
 checks.push('GeoAgent-branded primary UI with accurate offline land geometry');
 await page.locator('#about-button').click();
 assert.match(await page.locator('#about-dialog').innerText(),/OpenAI Codex/);
 await page.locator('#engine-technical summary').click();
 assert.match(await page.locator('#engine-tech-data').innerText(),/high/);
 await page.locator('[data-close="about-dialog"]').click();
 checks.push('provider disclosure and technical details remain accessible');
 await page.screenshot({path:path.join(output,'09-branded-home.png'),fullPage:true});
 if(process.argv.includes('--live')||restoreId){
   if(restoreId){await page.evaluate(id=>localStorage.setItem('geoagent.selectedRun',id),restoreId);await page.reload();}
   else {
   await page.locator('#prompt').fill('已知地点的产品界面自检，不是盲测：地点为北京市天安门。请用公开检索核验这一具体地标的地址并记录实际来源 URL。不要定位未知照片。最终 confidence 写 high，coordinates 写 null，positioning.precision 为 landmark，detailedAddress 写核验后的地址，coordinateStatus 为 reference，sources 写本次真实工具返回的 URL。允许后台对该详细地点做地理编码，作为地标参考点而非拍摄点。summary 必须说明这是已知地点的界面验证。');
   await page.locator('#consent').check();await page.locator('#submit-button').click();
   }
   await page.locator('#result-content').waitFor({state:'visible',timeout:300000});
   const preliminaryId=await page.evaluate(()=>localStorage.getItem('geoagent.selectedRun'));
   const preliminary=await(await page.request.get(base+'/api/runs/'+preliminaryId)).json();
   if(!preliminary.result.positioning){
     assert.ok(restoreId,'new tasks must record precision metadata');
     assert.ok(await page.locator('#map-marker').isHidden());
     checks.push('legacy coordinates without precision metadata are intentionally suppressed');
     assert.deepEqual(errors,[]);console.log(JSON.stringify({checks,runId:preliminary.id},null,2));process.exitCode=0;
   } else {
   await page.waitForFunction(()=>!document.querySelector('#map-marker').hasAttribute('hidden'),null,{timeout:45000});
   await page.waitForFunction(()=>document.querySelector('#run-status').textContent.includes('完成'),null,{timeout:45000});
   const id=await page.evaluate(()=>localStorage.getItem('geoagent.selectedRun'));
   run=await(await page.request.get(base+'/api/runs/'+id)).json();
   assert.equal(run.map.status,'ready');assert.equal(run.map.source,'geocode');assert.equal(run.map.referenceOnly,true);
   assert.ok(run.map.coordinates.lat>39&&run.map.coordinates.lat<41&&run.map.coordinates.lon>115&&run.map.coordinates.lon<118);
   if(!restoreId)assert.equal(run.engine.effort,'xhigh');assert.ok(run.usage?.tokens?.total?.totalTokens>0);
   checks.push('real model result with null coordinates triggers actual configured geocoder and automatic pin');
   checks.push('task token usage and actual requested effort recorded');
   const bounds=await page.locator('.world-map').getAttribute('viewBox');assert.notEqual(bounds,'0 0 720 360');
   await page.locator('#map-world').click();assert.equal(await page.locator('.world-map').getAttribute('viewBox'),'0 0 720 360');
   await page.locator('#map-focus').click();assert.notEqual(await page.locator('.world-map').getAttribute('viewBox'),'0 0 720 360');
   assert.equal(await page.locator('.map-latitude').isVisible(),false);
   await page.locator('.map-card').screenshot({path:path.join(output,'10-auto-map-pin.png')});
   checks.push('automatic focus, world reset and focus controls');
   await page.locator('#about-button').click();await page.locator('#engine-technical summary').click();
   // Details may already be open from the initial inspection; ensure it is expanded.
   if((await page.locator('#engine-technical').getAttribute('open'))===null) await page.locator('#engine-technical summary').click();
   assert.match(await page.locator('#engine-tech-data').innerText(),new RegExp(String(run.usage.tokens.total.totalTokens)));
   await page.locator('#about-dialog').screenshot({path:path.join(output,'11-usage-details.png')});
   await page.locator('[data-close="about-dialog"]').click();
   await page.reload();await page.locator('#result-content').waitFor({state:'visible'});
   assert.equal(await page.locator('#map-marker').getAttribute('hidden'),null);
   checks.push('map and usage survive refresh');
   }
 }
 await page.setViewportSize({width:390,height:844});
 assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));checks.push('mobile no overflow');
 assert.deepEqual(errors,[]);
 const report={checks,errors,runId:run?.id,engine:run?.engine,usage:run?.usage,map:run?.map};
 await writeFile(path.join(output,'brand-map-checks.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report,null,2));
}finally{await browser.close()}
