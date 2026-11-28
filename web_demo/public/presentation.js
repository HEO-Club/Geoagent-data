import {caseMetrics,selectCandidate,validPoint} from './case-metrics.mjs';
(() => {
  'use strict';
  const $=id=>document.getElementById(id), params=new URLSearchParams(location.search), id=params.get('run');
  const strip=params.get('format')==='strip';document.body.classList.toggle('strip',strip);
  if (/^[a-f0-9-]{36}$/.test(id || '')) $('desk-link').href=`/?run=${id}`;
  $('format-link').href=`?run=${encodeURIComponent(id || '')}${strip?'':'&format=strip'}`;
  $('format-link').textContent=strip?'切换完整展示':'切换 PPT 横幅';
  $('print-button').addEventListener('click',()=>window.print());
  const terminal=new Set(['completed','cancelled','error','interrupted']);
  const labels={unknown:'尚未定位',country:'国家级',region:'区域级',city:'城市级',street:'道路级',landmark:'具体地标',camera_point:'拍摄点'};
  let run=null, timer=null, polling=false,assessment=null;
  const clean=value=>String(value || '').replace(/https?:\/\/\S+/g,'').replace(/[*#`]/g,'').replace(/\s+/g,' ').trim();
  const short=(text,n)=>{const s=clean(text);return s.length>n?s.slice(0,n-1)+'…':s;};
  function elapsed() {
    if(!run)return;
    const ms=Number.isFinite(run.elapsedMs)?run.elapsedMs:(run.finishedAt?Date.parse(run.finishedAt):Date.now())-Date.parse(run.createdAt);
    if(!Number.isFinite(ms)){ $('elapsed').textContent='未记录';return; }
    const s=Math.max(0,terminal.has(run.status)?Math.round(ms/1000):Math.floor(ms/1000));$('elapsed').textContent=`${Math.floor(s/60)}分${String(s%60).padStart(2,'0')}秒`;
  }
  function pointText(p,exact=false){if(!validPoint(p))return '尚未形成点位';const digits=exact?6:['country','region'].includes(p.precision)?2:p.precision==='city'?3:4;return `${Math.abs(p.lat).toFixed(digits)}° ${p.lat<0?'S':'N'}, ${Math.abs(p.lon).toFixed(digits)}° ${p.lon<0?'W':'E'}`;}
  function renderComparison(){
    const ref=assessment.reference,candidate=assessment.candidate,c=assessment.comparison,precise=candidate?.kind==='camera_point';
    $('reference-point').textContent=ref?pointText(ref,true):'等待提供原始坐标';
    $('reference-place').textContent=ref?`${ref.label} · 用户提供，未独立核验`:'调查结束后填写，仅用于事后验收';
    $('candidate-caption').textContent=precise?'寻境拍摄点候选':'寻境候选代表点（非拍摄点）';
    $('candidate-point').textContent=candidate?pointText(candidate,precise):'未输出可比较点位';
    $('candidate-place').textContent=short(candidate?.basis||run.result?.limitations?.[0]||'不以原始参考点代填答案。',70);
    $('distance-label').textContent=assessment.comparisonLabel;
    $('distance-value').textContent=c?c.distanceKm<1?`约 ${(c.distanceKm*1000).toFixed(0)} m`:`约 ${c.distanceKm.toLocaleString('zh-CN',{maximumFractionDigits:1})} km`:'暂无法计算';
    $('bearing-value').textContent=c?c.bearingDeg===null?'两点重合':`候选在参考点${c.direction}侧 · 真北方位 ${c.bearingDeg.toFixed(0)}°`:'需同时具备参考点与模型候选点';
    $('comparison-note').textContent=candidate&&!precise?'距离仅比较区域／地点代表点，不是精确定位误差或成功率；方位不是相机朝向。':'原始坐标独立保存，不作为 Agent 输入。距离采用球面大圆近似，不替代实地复核。';
    if(c&&candidate?.uncertaintyKm&&c.distanceKm>candidate.uncertaintyKm)$('comparison-note').textContent+=' 参考点已超出模型自报的粗略搜索尺度，当前未复刻成功。';
    $('evidence-items').replaceChildren();for(const text of assessment.evidence){const li=document.createElement('li');li.textContent=text;$('evidence-items').append(li);}
    $('source-items').replaceChildren();for(const url of assessment.sources){try{const u=new URL(url);if(!['http:','https:'].includes(u.protocol))continue;const a=document.createElement('a');a.href=u.href;a.textContent=u.hostname+u.pathname.slice(0,100);a.target='_blank';a.rel='noopener noreferrer';$('source-items').append(a);}catch{}}
    $('reference-save').disabled=!terminal.has(run.status);
    if(ref&&document.activeElement?.tagName!=='INPUT'){$('reference-lat').value=ref.lat;$('reference-lon').value=ref.lon;$('reference-label').value=ref.label;}
  }
  function render(r,a) {
    run=r;assessment=a||caseMetrics(r);const result=r.result,p=result?.positioning, done=terminal.has(r.status),candidate=selectCandidate(r);
    $('board').setAttribute('aria-busy',String(!done));
    $('state-tag').textContent=r.mode==='demo'?'模拟回放 · 非真实结果':r.status==='completed'?'调查已归档':done?'调查已结束':'调查进行中';
    if(r.guidance?.protocol==='hint_assisted'){
      $('state-tag').textContent=done?'辅助核验已归档':'辅助核验进行中';
      document.querySelector('.findings-panel .eyebrow').textContent='线索辅助定位 / 非独立盲测';
    }
    const effort={xhigh:'Extra High',high:'High',medium:'Medium'}[r.engine?.effort]||r.engine?.effort||'准备中';
    const modelLabel=({'gpt-6.1-sol':'GPT-6.1 Sol','gpt-6.2-sol':'GPT-6.2 Sol'})[r.engine?.model]||r.engine?.model;
    $('engine-label').textContent=r.engine?`${modelLabel} · ${effort}`:'深度调查';
    $('record-meta').textContent=`#${r.id.slice(0,8)} · ${new Date(r.createdAt).toLocaleDateString('zh-CN')}`;
    const urls=(r.imageUrls || [r.imageUrl]).filter((url,i)=>url===`/api/runs/${r.id}/${i?'images/'+(i+1):'image'}`);
    const picker=$('case-image-select');
    if(picker.dataset.run!==r.id){
      picker.dataset.run=r.id;
      picker.replaceChildren(...urls.map((_,i)=>new Option(`图 ${i+1} / ${urls.length}`,i)));
    }
    picker.hidden=urls.length<2;
    picker.onchange=()=>{$('case-image').src=urls[picker.selectedIndex];};
    const image=urls[picker.selectedIndex];
    $('case-image').hidden=!image;$('image-placeholder').hidden=!!image;if(image)$('case-image').src=image;
    const precise=candidate?.kind==='camera_point';
    $('case-title').textContent=precise?'从图像线索，抵达候选位点。':candidate?'先给出候选方位，再核验精确位置。':result?'线索已梳理，定位边界如实保留。':'沿着线索，逐步缩小范围。';
    $('location').textContent=candidate?.label || p?.detailedAddress || result?.location || '观察环境特征，用公开资料交叉核验。';
    const point=candidate;
    const valid=point&&Number.isFinite(point.lat)&&Number.isFinite(point.lon)&&Math.abs(point.lat)<=90&&Math.abs(point.lon)<=180;
    $('precision').textContent=(labels[candidate?.precision||p?.precision] || (result?'旧记录未分级':'正在核验'))+(!precise&&candidate?'候选':'');
    if(candidate&&result?.confidence==='low')$('precision').textContent+=' · 低置信';
    $('coordinate-kind').textContent=precise?'拍摄点坐标候选 · WGS84':valid?'寻境大概方位 · 非精确拍摄点':'位置核验';
    $('point').textContent=valid?pointText(point,precise):'尚未形成可解释的候选坐标';
    document.querySelector('.position-card').classList.toggle('approximate',valid&&!precise);
    const method=candidate?.method==='model_estimate'?'模型粗估，未经地理编码核验':valid?'地点参考坐标，尚需实景核验':'不填入参考答案，不把未知包装成精确定位';
    $('position-note').textContent=(precise?'已有公开实景核验依据；仍需独立复核。':method)+(candidate?.uncertaintyKm?`；候选尺度约 ${candidate.uncertaintyKm} km（模型估计，非置信区间）`:'');
    const tools=new Map();for(const e of r.events || [])if(e.type==='tool')tools.set(e.id,e);
    const completed=[...tools.values()].filter(t=>t.status==='completed'),failed=[...tools.values()].filter(t=>t.status==='failed');
    $('tool-count').textContent=`${tools.size}次`;
    $('tool-note').textContent=`${failed.length}次失败 · 如实记录`;
    $('clue-count').textContent=`${assessment.clueCount}条`;$('source-note').textContent=`${assessment.sourceCount}个来源 · 待复核`;
    $('token-count').textContent=Number.isFinite(assessment.totalTokens)?assessment.totalTokens.toLocaleString('zh-CN'):'未记录';
    $('outcome').textContent=short(result?.summary || (done?'本次没有形成可核验的定位结论，请查看记录。':'公开分析与工具进展正在持续同步。'),strip?110:145);
    const blocks=[];let current='';let previous=null;
    for(const e of r.events || []) {
      if(e.type==='analysis')blocks.push(e.text);
      if(e.type==='delta'){if(previous!==e.id){if(current)blocks.push(current);current='';}current+=e.text || '';previous=e.id;}
    }
    if(current)blocks.push(current);
    const observation=assessment.evidence.slice(0,2).join('；') || blocks.find(x=>clean(x).length>25 && /图中|可见/.test(x)) || '从道路、建筑、文字和环境特征建立候选，不将印象当作定论。';
    const verification=completed.length?`${completed.slice(0,3).map(t=>t.purpose).filter(Boolean).join('；')}。${failed.length?`另有 ${failed.length} 次调用失败，未作为成功证据。`:''}`:failed.length?`${failed.length} 次工具调用失败，未将失败结果当作事实依据。`:'等待实际工具返回；不编造检索成功或验证结果。';
    const conclusion=candidate?.basis || p?.verificationSummary || result?.limitations?.[0] || '尚缺位点核验依据，保留不确定性。';
    $('public-steps').replaceChildren();
    for(const [i,[title,text]] of [['提取 · 图像线索',observation],['推断 · 公开核验',verification],['复核 · 定位边界',conclusion]].entries()) {
      const li=document.createElement('li'),b=document.createElement('b'),div=document.createElement('div'),h=document.createElement('h2'),p=document.createElement('p');
      b.textContent=String(i+1).padStart(2,'0');h.textContent=title;p.textContent=short(text,strip?88:110);div.append(h,p);li.append(b,div);$('public-steps').append(li);
    }
    renderComparison();elapsed();
    if(done&&timer){clearInterval(timer);timer=null;}
  }
  async function refresh(){
    if(polling)return;polling=true;
    try {
      if(!/^[a-f0-9-]{36}$/.test(id || ''))throw new Error('请先在工作台选择一条调查，再点击“展示视图”。');
      const [response,evaluation]=await Promise.all([fetch(`/api/runs/${id}`,{cache:'no-store'}),fetch(`/api/runs/${id}/evaluation`,{cache:'no-store'})]);if(!response.ok)throw new Error('调查记录不存在或本地服务未就绪。');
      render(await response.json(),evaluation.ok?await evaluation.json():null);$('view-error').hidden=true;
    }catch(e){$('view-error').textContent=e.message;$('view-error').hidden=false;}
    finally{polling=false;}
  }
  $('reference-button').addEventListener('click',()=>{$('reference-editor').hidden=!$('reference-editor').hidden;});
  $('reference-editor').addEventListener('submit',async event=>{event.preventDefault();$('reference-save').disabled=true;try{
    const reference={lat:Number($('reference-lat').value),lon:Number($('reference-lon').value),label:$('reference-label').value};
    const response=await fetch(`/api/runs/${id}/evaluation`,{method:'POST',headers:{'Content-Type':'application/json','X-GeoAgent-Client':'web'},body:JSON.stringify({reference})}),data=await response.json();if(!response.ok)throw new Error(data.error||'保存失败');
    render(run,data);$('reference-message').textContent='已独立保存并计算；未改动模型结果，也未向模型发送参考坐标。';
  }catch(e){$('reference-message').textContent=e.message;}finally{$('reference-save').disabled=!terminal.has(run?.status);}});
  $('evaluation-download').addEventListener('click',()=>{if(!assessment)return;const url=URL.createObjectURL(new Blob([JSON.stringify({...assessment,engine:run.engine},null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download=`xunjing-evaluation-${id}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
  refresh();timer=setInterval(()=>{if(!run||!terminal.has(run.status))refresh();},2500);const clock=setInterval(elapsed,1000);
  window.addEventListener('beforeunload',()=>{clearInterval(timer);clearInterval(clock);});
})();
