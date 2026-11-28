/* GeoAgent local investigation desk. No third-party assets or dependencies. */
import {isGuidanceSetupPhase,isGuidancePreamble} from './run-display.mjs';
(() => {
  'use strict';

  const $ = id => document.getElementById(id);
  const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
  const IMAGE_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp']);
  const TERMINAL = new Set(['completed', 'complete', 'succeeded', 'success', 'done', 'failed', 'error', 'cancelled', 'canceled', 'interrupted']);
  const FAILURE = new Set(['failed', 'error', 'interrupted']);
  const STORAGE_KEY = 'geoagent.selectedRun';
  const STATUS_LABELS = {queued:'排队中', pending:'准备中', running:'调查进行中', starting:'正在启动', cancelling:'正在停止', completed:'调查已完成', complete:'调查已完成', succeeded:'调查已完成', success:'调查已完成', done:'调查已完成', failed:'调查失败', error:'调查出错', cancelled:'已取消', canceled:'已取消', interrupted:'调查已中断'};
  const samples = {
    street: '请定位我上传的城市街景，核对道路标识、建筑与空间关系。保留我提供的原题前提，不读取数据集答案，证据不足时请明确说明。',
    landscape: '请根据我上传的照片调查地貌、植被和地形线索，自主调用合适的工具核验候选。不要猜造坐标、日期或拍摄高度。',
    architecture: '请根据我上传的照片提取建筑特征，再通过公开资料核验候选地点。给出实际证据来源与不确定性；没有图片时先说明还缺什么。'
  };
  const state = {
    mode: 'live', status: null, statusError: '', checking: false, checkedAt: null,
    skills: new Set(), skillSignature: '', images: [], imageBusy: false, imageVersion: 0,
    run: null, loading: false, submitting: false, cancelling: false, epoch: 0,
    source: null, streamConnected: false, syncBusy: false, seen: new Set(), anonymous: new Set(),
    events: [], toolNodes: new Map(), deltaNode: null, history: [], historyVersion: 0,
    toastTimer: null, runError: '', streamWarning: '', disposed: false, lastSync: 0, answerDraft: null,
    mapKey:'', mapZoom:1, mapPoint:null, openingMessage:null, setupNotes:[]
  };

  function el(tag, className, content) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (content !== undefined) node.textContent = String(content);
    return node;
  }
  function icon(name) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    node.setAttribute('class', 'icon');
    node.setAttribute('aria-hidden', 'true');
    const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
    use.setAttribute('href', `#i-${name}`);
    node.append(use);
    return node;
  }
  const str = value => typeof value === 'string' ? value : '';
  const textValue = value => typeof value === 'string' || typeof value === 'number' ? String(value) : '';
  const terminal = run => !!run && TERMINAL.has(run.status);
  const running = () => !!state.run && !terminal(state.run);
  const locked = () => !!state.run || state.submitting || state.loading;
  const runPath = id => `/api/runs/${encodeURIComponent(id)}`;
  const statusLabel = status => STATUS_LABELS[status] || '等待状态更新';
  function appendOverpassAttempts(body, diagnostics) {
    if (!Number.isSafeInteger(diagnostics?.endpointAttemptCount)) return;
    const details = document.createElement('details');
    const summary = document.createElement('summary');
    const retried = Number.isSafeInteger(diagnostics.callRetryCount) ? `，整次补查 ${diagnostics.callRetryCount} 次` : '';
    summary.textContent = `Overpass 端点请求 ${diagnostics.endpointAttemptCount} 次${retried}`;
    details.append(summary);
    const records = document.createElement('ul');
    for (const item of diagnostics.attempts || []) {
      if (!item.endpointHost || !item.callAttempt) continue;
      const status = item.outcome === 'success' ? '成功' : item.errorCode || (item.outcome === 'error' ? '失败' : '');
      const facts = [`第 ${item.callAttempt} 次调用`, item.queryIndex ? `查询 ${item.queryIndex}` : '',
        item.mirrorRound ? `镜像轮次 ${item.mirrorRound}` : '', item.endpointHost,
        Number.isSafeInteger(item.elapsedMs) ? `${item.elapsedMs} ms` : '',
        item.httpStatus ? `HTTP ${item.httpStatus}` : '', status];
      const row = document.createElement('li');
      row.textContent = facts.filter(Boolean).join(' · ');
      records.append(row);
    }
    if (records.children.length) {
      if (records.children.length < diagnostics.endpointAttemptCount) {
        summary.textContent += `，附 ${records.children.length} 条记录`;
      }
      details.append(records);
      body.append(details);
    } else {
      body.append(el('div', '', summary.textContent));
    }
  }
  const date = value => {
    const parsed = new Date(value);
    return Number.isNaN(parsed.getTime()) ? '时间未提供' : new Intl.DateTimeFormat('zh-CN', {month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',hour12:false}).format(parsed);
  };
  function persist(id) {
    try { id ? localStorage.setItem(STORAGE_KEY, id) : localStorage.removeItem(STORAGE_KEY); } catch { /* Storage may be disabled. */ }
  }
  function toast(message, duration = 4200) {
    clearTimeout(state.toastTimer);
    $('toast').textContent = message;
    $('toast').hidden = false;
    state.toastTimer = setTimeout(() => { $('toast').hidden = true; }, duration);
  }
  function formError(message = '') {
    $('form-error').textContent = message;
    $('form-error').hidden = !message;
  }
  function streamNotice(message = '') {
    state.streamWarning = message;
    $('stream-notice').textContent = message;
    $('stream-notice').hidden = !message;
  }
  function errorMessage(body, fallback) {
    if (typeof body?.error === 'string') return body.error;
    if (typeof body?.error?.message === 'string') return body.error.message;
    if (typeof body?.message === 'string') return body.message;
    if (typeof body?.detail === 'string') return body.detail;
    return fallback;
  }
  async function request(path, {method = 'GET', body, timeout = 15000} = {}) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeout);
    const headers = {Accept: 'application/json'};
    if (method === 'POST') {
      headers['X-GeoAgent-Client'] = 'web';
      headers['Content-Type'] = 'application/json';
    }
    try {
      const response = await fetch(path, {method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal:controller.signal, cache:'no-store', credentials:'same-origin'});
      const raw = await response.text();
      let data;
      try { data = raw ? JSON.parse(raw) : null; }
      catch { throw new Error(response.ok ? '服务返回了无法识别的响应，请检查 API 路由。' : `请求失败（HTTP ${response.status}），请检查本地服务。`); }
      if (!response.ok) {
        const error = new Error(errorMessage(data, `请求失败（HTTP ${response.status}）`));
        error.status = response.status;
        throw error;
      }
      return data;
    } catch (error) {
      if (error.name === 'AbortError') throw new Error('连接超时。请求可能仍在服务端处理，请先检查运行记录，避免重复提交。');
      if (error instanceof TypeError) throw new Error('无法连接本地服务。请确认服务正在运行，并通过同源 HTTP 地址打开工作台。');
      throw error;
    } finally { clearTimeout(timer); }
  }

  // Minimal inline Markdown: text, emphasis and safe links only. Never parse HTML.
  function safeURL(value) {
    try {
      const url = new URL(value);
      return ['http:', 'https:'].includes(url.protocol) && !url.username && !url.password ? url.href : null;
    } catch { return null; }
  }
  function markdown(target, value) {
    target.replaceChildren();
    const text = str(value);
    const pattern = /\[([^\]\n]{1,300})\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>]+)|\*\*([^*\n]+)\*\*/g;
    let cursor = 0;
    for (const match of text.matchAll(pattern)) {
      target.append(document.createTextNode(text.slice(cursor, match.index)));
      if (match[4]) target.append(el('strong', '', match[4]));
      else {
        const address = safeURL(match[2] || match[3]);
        if (address) {
          const link = el('a', '', match[1] || match[3]);
          link.href = address;
          link.target = '_blank';
          link.rel = 'noopener noreferrer';
          target.append(link);
        } else target.append(document.createTextNode(match[0]));
      }
      cursor = match.index + match[0].length;
    }
    target.append(document.createTextNode(text.slice(cursor)));
  }
  // Suppress structured output if an upstream server accidentally emits it as commentary.
  function publicCommentary(value) {
    const text = str(value);
    const trimmed = text.trim();
    if (/^(?:```\s*(?:json)?\s*)?[\[{]/i.test(trimmed)) return '';
    if (/"(?:location|coordinates|evidence|limitations|confidence)"\s*:/.test(trimmed)) return '';
    return text;
  }

  function modeReady() {
    const status = state.status;
    if (!status) return false;
    return state.mode === 'demo' ? status.demoAvailable === true : !!(status.codex?.available && status.codex?.authenticated && status.python?.available && status.mcp?.available);
  }
  function updateForm() {
    const isLocked = locked();
    $('prompt').disabled = isLocked;
    $('image-input').disabled = isLocked || state.imageBusy;
    $('remove-image').disabled = isLocked || state.imageBusy;
    $('consent').disabled = isLocked;
    $('use-case-guide').disabled = isLocked;
    $('mode-demo').disabled = true;
    $('mode-live').disabled = isLocked;
    document.querySelectorAll('.skill-chip').forEach(button => { button.disabled = isLocked; });
    document.querySelectorAll('.sample-chip').forEach(button => { button.disabled = state.submitting || state.loading; });
    $('new-session').disabled = state.submitting || state.loading;
    $('new-nav').disabled = state.submitting || state.loading;
    const hasInput = !!($('prompt').value.trim() || state.images.length);
    $('submit-button').disabled = isLocked || state.imageBusy || !hasInput || !modeReady() || (state.mode === 'live' && !$('consent').checked);
    $('submit-label').textContent = state.submitting ? '正在提交…' : state.loading ? '载入记录…' : state.run ? (terminal(state.run) ? '请新建调查' : '正在调查') : '开始调查';
    $('submit-button').title = state.run ? '请新建调查以提交新的线索' : !state.status ? '等待本地服务连接' : !modeReady() ? (state.mode === 'demo' ? '当前服务未启用演示' : '实时环境未就绪，查看右上角连接状态') : state.mode === 'live' && !$('consent').checked ? '请先阅读并勾选本次授权' : '';
    $('cancel-button').hidden = !running();
    $('cancel-button').disabled = state.cancelling;
    $('cancel-button').textContent = state.cancelling ? '正在停止…' : '停止调查';
    $('privacy-note').textContent = state.run ? '记录只读 · 新建后可再次调查' : !state.status ? '服务未连接 · 可先准备线索' : state.mode === 'demo' ? '模拟体验 · 不执行真实查询' : '仅在授权后提交本次线索';
  }
  function setMode(mode) {
    // Replay is only meaningful when explicitly viewing a historical record.
    state.mode = state.run?.mode === 'demo' && mode === 'demo' ? 'demo' : 'live';
    $('mode-demo').setAttribute('aria-pressed', String(state.mode === 'demo'));
    $('mode-live').setAttribute('aria-pressed', String(state.mode === 'live'));
    $('consent-wrap').hidden = state.mode !== 'live';
    $('consent').checked = false;
    $('mode-note').classList.toggle('live', state.mode === 'live');
    $('mode-note').lastElementChild.textContent = state.mode === 'demo' ? '旧版模拟历史 · 非真实调查结果' : '以图为引，循迹而行。';
    formError();
    updateForm();
  }
  function renderSkills(skills = []) {
    const valid = skills.filter(skill => skill && typeof skill.id === 'string' && typeof skill.name === 'string');
    const signature = JSON.stringify(valid);
    if (state.skillSignature === signature) return;
    state.skillSignature = signature;
    const available = new Set(valid.map(skill => skill.id));
    state.skills = new Set([...state.skills].filter(id => available.has(id)));
    $('skill-chips').replaceChildren();
    $('skill-descriptions').replaceChildren();
    $('skill-details').hidden = !valid.length;
    if (!valid.length) {
      $('skill-chips').append(el('span', 'skills-placeholder', state.status ? '当前服务未提供技能；可直接提交调查。' : '服务未连接，暂无法获取技能'));
      return;
    }
    for (const skill of valid) {
      const button = el('button', 'skill-chip');
      button.type = 'button';
      button.title = str(skill.description) || skill.name;
      button.setAttribute('aria-pressed', String(state.skills.has(skill.id)));
      const check = el('span', 'skill-check');
      check.append(icon('check'));
      button.append(check, document.createTextNode(skill.name));
      if (skill.description) {
        const description = el('span', 'visually-hidden', `：${skill.description}`);
        button.append(description);
      }
      button.addEventListener('click', () => {
        if (locked()) return;
        state.skills.has(skill.id) ? state.skills.delete(skill.id) : state.skills.add(skill.id);
        button.setAttribute('aria-pressed', String(state.skills.has(skill.id)));
      });
      $('skill-chips').append(button);
      const description = el('div', 'skill-description');
      description.append(el('h3', '', skill.name), el('p', '', str(skill.description) || '该工作流暂未提供说明。'));
      $('skill-descriptions').append(description);
    }
    updateForm();
  }
  function renderStatus() {
    const status = state.status;
    const live = !!(status?.codex?.available && status.codex?.authenticated && status.python?.available && status.mcp?.available);
    $('connection-dot').className = `status-dot ${state.checking && !state.checkedAt ? 'checking' : live ? 'ready' : 'offline'}`;
    $('connection-label').textContent = state.checking && !state.checkedAt ? '正在连接' : !status ? '本地服务离线' : live ? '本地服务已连接' : status.demoAvailable ? '已连接 · 演示可用' : '实时环境未就绪';
    $('status-summary').textContent = !status ? state.statusError || '正在检查本地服务…' : live ? '本机 Codex 已登录。每次提交会建立真实模型会话，并实时同步公开回答；不是当前桌面聊天的镜像。' : '真实 Codex 环境尚未就绪；不会自动退回固定演示或伪造回答。';
    $('last-checked').textContent = state.checkedAt ? `检查于 ${date(state.checkedAt)}` : '尚未检查';
    $('refresh-status').disabled = state.checking;
    $('status-services').replaceChildren();
    const services = [
      ['本地 API', !!status, status ? '已连接' : '未连接'],
      ['Codex', !!status?.codex?.available, status?.codex?.available ? str(status.codex.version) || '可用' : '不可用'],
      ['Codex 身份认证', !!status?.codex?.authenticated, status?.codex?.authenticated ? '已认证' : '未就绪'],
      ['Python', !!status?.python?.available, status?.python?.available ? '可用' : '不可用'],
      ['地理工具 / MCP', !!status?.mcp?.available, status?.mcp?.available ? `${Number.isFinite(status.mcp.toolCount) ? status.mcp.toolCount : '—'} 个可用操作` : '不可用'],
      ['固定演示', true, '已关闭 · 仅真实运行']
    ];
    for (const [name, ready, value] of services) {
      const row = el('div', 'service-item');
      const detail = el('span', 'service-value');
      detail.append(el('span', `status-dot ${ready ? 'ready' : 'offline'}`), document.createTextNode(value));
      row.append(el('span', 'service-name', name), detail);
      $('status-services').append(row);
    }
    renderEngine();
    updateForm();
  }
  async function checkStatus() {
    if (state.checking || state.disposed) return;
    state.checking = true;
    renderStatus();
    try {
      const status = await request('/api/status', {timeout:7000});
      if (!status || typeof status !== 'object' || !status.codex || !status.python || !status.mcp) throw new Error('本地服务响应与状态接口约定不一致。');
      state.status = status;
      state.statusError = '';
      renderSkills(Array.isArray(status.skills) ? status.skills : []);
    } catch (error) {
      state.status = null;
      state.statusError = error.message;
      // Preserve already loaded skills through transient disconnects.
      if (!state.skillSignature) renderSkills([]);
    } finally {
      state.checking = false;
      state.checkedAt = new Date().toISOString();
      renderStatus();
    }
  }

  function clearImage() {
    state.imageVersion++;
    state.imageBusy = false;
    state.images = [];
    $('image-input').value = '';
    $('preview-image').removeAttribute('src');
    $('image-preview').hidden = true;
    $('image-controls').hidden = true;
    $('upload-empty').hidden = false;
    updateForm();
  }
  function refreshPreview(index = 0) {
    if (!state.images.length) { clearImage(); return; }
    const select = $('preview-select');
    select.replaceChildren(...state.images.map((image, i) => new Option(`图 ${i + 1} · ${image.name}`, i)));
    select.selectedIndex = Math.min(index, state.images.length - 1);
    const current = state.images[select.selectedIndex];
    $('preview-image').src = current.dataUrl;
    $('image-name').textContent = current.name;
    $('image-size').textContent = `${Math.ceil(current.size / 1024)} KB`;
    $('upload-empty').hidden = true;
    $('image-controls').hidden = false;
    $('image-preview').hidden = false;
    updateForm();
  }
  async function readImages(files) {
    if (locked()) { toast('当前为运行记录，请新建调查后添加图片。'); return; }
    if (state.imageBusy || !files.length) return;
    formError();
    if (files.some(file => !file || !IMAGE_TYPES.has(file.type) || !file.size)) { formError('请添加有效的 PNG、JPEG 或 WebP 图片。'); return; }
    if (state.images.length + files.length > 8 || [...state.images, ...files].reduce((sum, file) => sum + file.size, 0) > MAX_IMAGE_BYTES) {
      formError('同一地点最多 8 张照片，总大小限 10 MB。'); return;
    }
    const version = ++state.imageVersion;
    state.imageBusy = true;
    updateForm();
    try {
      const additions = [];
      for (const file of files) {
        const dataUrl = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(reader.result);
          reader.onerror = () => reject(new Error('无法读取图片，请重新选择。'));
          reader.onabort = () => reject(new Error('图片读取已取消。'));
          reader.readAsDataURL(file);
        });
        await new Promise((resolve, reject) => {
          const image = new Image();
          image.onload = () => image.naturalWidth && image.naturalHeight ? resolve() : reject(new Error('图片内容无效。'));
          image.onerror = () => reject(new Error('浏览器无法解码这张图片，请确认格式与内容有效。'));
          image.src = dataUrl;
        });
        if (version !== state.imageVersion || locked()) return;
        additions.push({name:file.name || '粘贴图片', dataUrl, size:file.size});
      }
      const previousCount = state.images.length;
      state.images.push(...additions);
      refreshPreview(previousCount);
    } catch (error) { if (version === state.imageVersion) formError(error.message); }
    finally { if (version === state.imageVersion) { state.imageBusy = false; updateForm(); } }
  }
  function safeRunImage(value) {
    if (typeof value !== 'string' || !value) return null;
    if (/^data:image\/(?:png|jpeg|webp);base64,/i.test(value)) return value;
    try {
      const url = new URL(value, location.href);
      return url.origin === location.origin && ['http:', 'https:'].includes(url.protocol) ? url.href : null;
    } catch { return null; }
  }

  function resetFindings() {
    state.mapKey=''; state.mapZoom=1; state.mapPoint=null;
    document.querySelector('.world-map').setAttribute('viewBox','0 0 720 360');
    $('map-caption').hidden=true;
    $('map-candidates').replaceChildren();
    $('codex-response').hidden = true;
    $('result-empty').hidden = false;
    $('result-content').hidden = true;
    $('export-button').disabled = true;
    $('evidence-count').textContent = '0';
    $('evidence-list').replaceChildren();
    $('evidence-empty').hidden = false;
    $('map-marker').setAttribute('hidden', '');
    $('map-status').textContent = '等待地理线索';
    $('coordinates').replaceChildren(document.createTextNode('尚未定位'), el('span', 'coordinate-placeholder', '— — . — — —'));
    $('osm-link').hidden = true;
    $('osm-link').removeAttribute('href');
    selectTab('result');
  }
  function selectTab(name, focus = false) {
    for (const tab of ['result','evidence']) {
      const active = tab === name;
      $(`tab-${tab}`).setAttribute('aria-selected', String(active));
      $(`tab-${tab}`).tabIndex = active ? 0 : -1;
      $(`panel-${tab}`).hidden = !active;
    }
    if (focus) $(`tab-${name}`).focus();
  }
  function renderResult(result) {
    if (!result || typeof result !== 'object') return;
    $('result-empty').hidden = true;
    $('result-content').hidden = false;
    $('export-button').disabled = false;
    $('result-location').textContent = str(result.location) || '未能确定地点';
    $('result-mode').textContent = state.run?.mode === 'demo' ? '模拟结果 · 非事实依据' : '实时调查结果';
    $('result-mode').classList.toggle('live', state.run?.mode === 'live');
    markdown($('result-summary'), str(result.summary) || '服务未提供结果摘要。');
    const confidence = textValue(result.confidence);
    $('confidence').hidden = !confidence;
    $('confidence').textContent = confidence ? `后端置信度标记：${confidence}（非校准精度）` : '';
    const limitations = Array.isArray(result.limitations) ? result.limitations.filter(item => typeof item === 'string') : [];
    $('limitations-list').replaceChildren();
    for (const item of limitations.length ? limitations : ['后端未提供不确定性说明；这不代表结论已被证实，请独立核验。']) {
      const li = el('li');
      markdown(li, item);
      $('limitations-list').append(li);
    }
    const evidence = Array.isArray(result.evidence) ? result.evidence.filter(item => typeof item === 'string') : [];
    $('evidence-count').textContent = String(evidence.length);
    $('evidence-empty').hidden = !!evidence.length;
    $('evidence-list').replaceChildren();
    for (const item of evidence) {
      const li = el('li');
      const body = el('div', 'safe-markdown');
      markdown(body, item);
      li.append(body);
      $('evidence-list').append(li);
    }
    renderMap(result);
  }
  function renderMap(result) {
    const map=state.run?.map;
    const precision=result?.positioning?.precision;
    const detailed=['street','landmark','camera_point'].includes(precision) && result?.positioning?.detailedAddress;
    const rough=result?.positioning?.coordinateStatus==='verified'?null:result?.approximatePosition;
    const point=rough || (detailed ? map?.coordinates || result?.coordinates : null);
    const lat=point?.lat; const lon=point?.lon;
    const valid = typeof lat === 'number' && typeof lon === 'number' && Number.isFinite(lat) && Number.isFinite(lon) && Math.abs(lat) <= 90 && Math.abs(lon) <= 180;
    const key=valid?`${lat},${lon}`:`${map?.status || 'none'}:${map?.label || ''}`;
    if (key!==state.mapKey) { state.mapKey=key; state.mapPoint=valid?{lat,lon}:null; state.mapZoom=valid?2:1; }
    const verified=valid && result?.positioning?.coordinateStatus==='verified' && precision==='camera_point' && map?.referenceOnly===false;
    $('map-status').textContent = valid ? (rough?'大概候选方位 · 尚未实景核验':verified?'拍摄点 · 已有核验依据':'详细地点 · 参考位置') : map?.status==='loading'?'正在匹配地图位置…':map?.status==='ambiguous'?'多个地点候选 · 尚未唯一确定':'等待可解释的候选方位';
    $('coordinate-label').textContent=rough?'区域代表点 · 非拍摄点':verified?'拍摄点坐标 · WGS84':valid?'详细地点参考坐标 · 非拍摄点':'位置核验';
    $('map-marker').toggleAttribute('hidden', !valid);
    $('map-marker').classList.toggle('approximate',!!rough);
    $('osm-link').hidden = !valid;
    $('map-caption').hidden=!result;
    $('map-place').textContent=map?.label || result?.location || '';
    $('map-note').textContent=rough?`${rough.method==='model_estimate'?'模型粗估，未核验':'工具取得的区域参考点'}。${rough.basis}`:map?.note || (valid?'坐标为结论参考点，并非已经确认的精确拍摄点。':'没有可靠坐标时，不会猜测精确位置。');
    $('map-candidates').replaceChildren();
    for (const candidate of detailed ? map?.candidates || [] : []) {
      const p=candidate.coordinates;
      if (!p || !Number.isFinite(p.lat) || !Number.isFinite(p.lon)) continue;
      const circle=document.createElementNS('http://www.w3.org/2000/svg','circle');
      circle.setAttribute('cx',(p.lon+180)*2);circle.setAttribute('cy',(90-p.lat)*2);circle.setAttribute('r','4');circle.setAttribute('fill','#b18e53');
      const title=document.createElementNS('http://www.w3.org/2000/svg','title');title.textContent=candidate.label;circle.append(title);$('map-candidates').append(circle);
    }
    if (valid) {
      $('map-marker').setAttribute('transform', `translate(${(lon + 180) * 2} ${(90 - lat) * 2})`);
      const digits=rough?(['country','region'].includes(rough.precision)?2:3):6;
      $('coordinates').textContent = `${Math.abs(lat).toFixed(digits)}° ${lat < 0 ? 'S' : 'N'}  /  ${Math.abs(lon).toFixed(digits)}° ${lon < 0 ? 'W' : 'E'}`;
      $('osm-link').href = `https://www.openstreetmap.org/?mlat=${lat}&mlon=${lon}#map=12/${lat}/${lon}`;
      $('osm-link').setAttribute('aria-label', '在外部 OpenStreetMap 打开参考坐标');
    } else {
      $('coordinates').textContent = map?.status==='loading'?'正在匹配…':'详细地点未核实 · 暂不展示坐标';
      $('osm-link').removeAttribute('href');
    }
    updateMapView();
  }
  function updateMapView() {
    const p=state.mapPoint; const zoom=p?state.mapZoom:1;
    const width=720/zoom,height=360/zoom;
    const x=p?Math.max(0,Math.min(720-width,(p.lon+180)*2-width/2)):0;
    const y=p?Math.max(0,Math.min(360-height,(90-p.lat)*2-height/2)):0;
    document.querySelector('.world-map').setAttribute('viewBox',`${x} ${y} ${width} ${height}`);
    document.querySelector('.map-latitude').hidden=zoom!==1;
    $('map-focus').disabled=!p;
  }
  async function loadWorldMap() {
    const land=document.getElementById('continents');land.setAttribute('d','');
    try {
      const data=await(await fetch('/world-land.geojson',{cache:'force-cache'})).json();
      const paths=[];
      for (const feature of data.features || []) {
        const g=feature.geometry;
        const polygons=g?.type==='Polygon'?[g.coordinates]:g?.type==='MultiPolygon'?g.coordinates:[];
        for (const polygon of polygons) for (const ring of polygon) {
          paths.push(ring.map(([lon,lat],i)=>`${i?'L':'M'}${((lon+180)*2).toFixed(3)},${((90-lat)*2).toFixed(3)}`).join('')+'Z');
        }
      }
      land.setAttribute('d',paths.join(''));land.setAttribute('fill-rule','evenodd');
    } catch { $('map-status').textContent='陆地底图暂不可用 · 参考位置仍可显示'; }
  }
  function renderRunState() {
    const run = state.run;
    $('progress-empty').hidden = !!run || state.loading;
    $('run-meta').hidden = !run;
    $('run-brief').hidden = !run;
    $('run-metrics').hidden = !run;
    if (run) {
      renderElapsed();
      const labels={unknown:'尚未定位',country:'国家级',region:'区域级',city:'城市级',street:'道路级',landmark:'具体地标',camera_point:'拍摄点'};
      $('precision-level').textContent=run.result ? labels[run.result.positioning?.precision] || '旧记录未标注' : '正在核验';
      $('presentation-link').href=`/presentation.html?run=${encodeURIComponent(run.id)}`;
    }
    $('timeline').setAttribute('aria-busy', String(!!run && !terminal(run)));
    $('run-status').textContent = state.loading ? '载入中' : run ? statusLabel(run.status) : '尚未开始';
    $('run-status').className = `run-status ${run ? FAILURE.has(run.status) ? 'failed' : terminal(run) ? 'completed' : 'running' : ''}`;
    if (run) {
      $('run-mode-badge').textContent = run.mode === 'demo' ? '模拟演示 · 非真实查询' : run.guidance?.protocol==='hint_assisted'?'线索辅助核验':'实时调查';
      $('run-mode-badge').classList.toggle('live', run.mode === 'live');
      $('run-time').textContent = date(run.createdAt);
      $('run-id').textContent = `#${String(run.id).slice(0, 20)}`;
      $('run-id').title = String(run.id);
      $('run-prompt').textContent = str(run.prompt) || '图片调查（未附加文字）';
      const urls = (run.imageUrls || [run.imageUrl]).map(safeRunImage).filter(Boolean);
      const select = $('run-image-select');
      if (select.dataset.run !== run.id) {
        select.dataset.run = run.id;
        select.replaceChildren(...urls.map((_, i) => new Option(`图 ${i + 1} / ${urls.length}`, i)));
      }
      select.hidden = urls.length < 2;
      select.onchange = () => { $('run-image').src = urls[select.selectedIndex]; };
      const image = urls[select.selectedIndex];
      $('run-image').hidden = !image;
      if (image && $('run-image').getAttribute('src') !== image) $('run-image').src = image;
      if (!image) $('run-image').removeAttribute('src');
    }
    const failure = run && FAILURE.has(run.status);
    $('run-error').hidden = !(failure || state.runError);
    $('run-error-message').textContent = state.runError || (run?.status === 'interrupted' ? '运行被中断，可能与服务重启或连接终止有关。请核查已有证据后再尝试。' : '服务未提供详细错误。请检查连接与运行环境。');
    if (run?.result) renderResult(run.result);
    renderAnswer();
    renderEngine();
    updateForm();
  }
  function renderEngine() {
    const run = state.run; const engine = run?.engine;
    const environmentReady = !!(state.status?.codex?.authenticated && state.status?.mcp?.available);
    $('engine-dot').className = `status-dot ${engine?.status === 'error' ? 'offline' : engine ? 'ready' : environmentReady ? 'ready' : 'checking'}`;
    if (run?.mode === 'demo') {
      $('engine-title').textContent = '旧版模拟记录 · 没有真实模型连接';
      $('engine-detail').textContent = '仅供查看历史，新建调查会发送给真实 Codex。';
    } else if (engine) {
      const labels = { ready:'已建立真实会话', running:'真实模型运行中', completed:'真实回答已完成', error:'模型连接失败', cancelled:'本次已停止', interrupted:'上次任务已中断' };
      const status = terminal(run) ? run.status : engine.status;
      $('engine-title').textContent = `GeoAgent 智能引擎 · ${labels[status] || '准备中'}`;
      $('engine-detail').textContent = `${engine.imageAttached?'图像线索已载入 · ':''}视觉理解 · 地理检索 · 证据交叉核验`;
      $('engine-detail').removeAttribute('title');
    } else {
      $('engine-title').textContent = run && !terminal(run) ? '智能引擎启动中…' : environmentReady ? 'GeoAgent 智能引擎 · 已就绪' : 'GeoAgent 智能引擎 · 准备中';
      $('engine-detail').textContent = '视觉理解 · 地理检索 · 证据交叉核验';
    }
    const usage=run?.usage;
    const totals=usage?.tokens?.total;
    const lines=[`运行时：OpenAI Codex App Server`,`模型：${engine?.model || 'gpt-6.1-sol（任务开始后核验）'}`,`推理强度：${engine?.effort || '旧任务未记录；新任务使用 xhigh（Extra High）'}`,`Thread：${engine?.threadId || '—'}`,`Turn：${engine?.turnId || '—'}`];
    if(run?.guidance)lines.push(`测试条件：${run.guidance.title}（${run.guidance.clueCount}条外部待核验假设，非盲测）`,`输入指纹：${run.modelInputSha256}`);
    if(state.setupNotes.length)lines.push('启动说明原文（收纳于详情，未改写原始记录）：',...state.setupNotes);
    if (totals && Number.isFinite(totals.totalTokens)) lines.push(`本次累计 token：${totals.totalTokens}`,`输入：${totals.inputTokens}；缓存输入：${totals.cachedInputTokens}`,`输出：${totals.outputTokens}；其中推理输出：${totals.reasoningOutputTokens}`);
    else lines.push('本次 token：未记录，不代表未消耗。');
    for (const [name,value] of [['调用前',usage?.before],['调用后',usage?.after]]) {
      if (value) lines.push(`${name}账号总窗口：${[value.primary,value.secondary].filter(Boolean).map(v=>`${v.windowDurationMins}分钟 已用${v.usedPercent}%`).join(' / ')}`);
    }
    $('engine-tech-data').textContent=lines.join('\n');
  }
  function renderAnswer() {
    const answer = state.run?.result || state.answerDraft;
    const text = answer?.summary ?? answer?.text ?? '';
    $('codex-response').hidden = !text && !answer?.location;
    $('answer-text').textContent = text;
    $('answer-location').textContent = str(answer?.location);
    $('answer-status').textContent = state.run?.result ? '回答已完成' : running() ? '真实流式生成中…' : '未完成内容';
    $('answer-text').classList.toggle('streaming', running() && !state.run?.result);
  }
  function appendTimeline(type, heading, text, status = 'completed') {
    const item = el('li', `timeline-item ${status}`);
    item.dataset.kind = type;
    const badge = el('span', 'timeline-icon');
    badge.append(icon(status === 'failed' ? 'close' : type === 'tool' ? 'layers' : type === 'analysis' ? 'spark' : 'check'));
    const title = el('div', 'timeline-heading');
    title.append(el('span', 'timeline-title', heading), el('span', 'time-label'));
    const body = el('div', 'timeline-body safe-markdown');
    markdown(body, text);
    body.hidden = !text;
    item.append(badge, title, body);
    $('timeline').append(item);
    return item;
  }
  function retainSetupNote(text){
    if(text&&!state.setupNotes.includes(text))state.setupNotes.push(text);
  }
  function finishOpeningMessage(){
    const opening=state.openingMessage;
    if(!opening||opening.completed)return;
    opening.completed=true;
    const text=publicCommentary(opening.text);
    if(isGuidancePreamble(text))retainSetupNote(text);
    else if(text)appendTimeline('analysis','公开调查摘要',text);
  }
  function applyEvent(event) {
    if (!event || typeof event !== 'object' || typeof event.type !== 'string' || !state.run) return;
    if (event.seq !== undefined && event.seq !== null) {
      const seq = String(event.seq);
      if (state.seen.has(seq)) return;
      state.seen.add(seq);
    } else {
      const key = JSON.stringify(event);
      if (state.anonymous.has(key)) return;
      state.anonymous.add(key);
    }
    state.events.push(event);
    if (event.type !== 'delta') state.deltaNode = null;
    switch (event.type) {
      case 'connection':
        if (event.engine && typeof event.engine === 'object') state.run.engine = event.engine;
        break;
      case 'usage':
        state.run.usage=event.usage;
        break;
      case 'map':
        state.run.map=event.map;
        break;
      case 'answer_delta': {
        const prior = state.answerDraft;
        const text = event.replace || prior?.id !== event.id ? str(event.text) : (prior?.text || '') + str(event.text);
        state.answerDraft = { id: event.id, text, location: str(event.location) || prior?.location || '' };
        break;
      }
      case 'message_done':
        if(state.openingMessage?.id===event.id)finishOpeningMessage();
        state.deltaNode = null;
        break;
      case 'phase':
        if(isGuidanceSetupPhase(event,state.run.guidance?.protocol==='hint_assisted'))retainSetupNote(str(event.detail));
        else appendTimeline('phase', str(event.label) || '调查阶段', publicCommentary(event.detail));
        break;
      case 'analysis': {
        const text = publicCommentary(event.text);
        if(state.run.guidance?.protocol==='hint_assisted'&&!state.openingMessage&&!state.toolNodes.size){
          state.openingMessage={id:event.id,text,completed:false};finishOpeningMessage();
        }else if (text) appendTimeline('analysis', '分析摘要', text);
        break;
      }
      case 'delta': {
        const text = str(event.text);
        if (!text) break;
        if(state.run.guidance?.protocol==='hint_assisted'){
          if(!state.openingMessage&&!state.toolNodes.size)state.openingMessage={id:event.id,text:'',completed:false};
          if(state.openingMessage&&!state.openingMessage.completed&&state.openingMessage.id===event.id){
            state.openingMessage.text+=text;break;
          }
          finishOpeningMessage();
        }
        if (!state.deltaNode) {
          state.deltaNode = appendTimeline('analysis', '公开调查摘要', '', 'running');
          state.deltaNode.publicText = '';
        }
        state.deltaNode.publicText += text;
        const body = state.deltaNode.querySelector('.timeline-body');
        const visible = publicCommentary(state.deltaNode.publicText);
        state.deltaNode.hidden = !visible;
        body.hidden = !visible;
        // Commentary is literal text while streaming; it is never interpreted as HTML.
        body.textContent = visible;
        break;
      }
      case 'tool': {
        finishOpeningMessage();
        const id = textValue(event.id) || str(event.name) || `tool-${event.seq}`;
        let node = state.toolNodes.get(id);
        const status = ['running','completed','failed'].includes(event.status) ? event.status : 'running';
        if (!node) {
          node = appendTimeline('tool', str(event.name) || '地理工具', '', status);
          node.toolData = {};
          state.toolNodes.set(id, node);
        }
        Object.assign(node.toolData, event);
        const data = node.toolData;
        node.className = `timeline-item ${status}`;
        node.querySelector('.timeline-title').textContent = str(data.name) || '地理工具';
        node.querySelector('.timeline-icon').replaceChildren(icon(status === 'failed' ? 'close' : status === 'running' ? 'layers' : 'check'));
        const duration = Number.isFinite(data.durationMs) ? ` · ${(data.durationMs / 1000).toFixed(1)}s` : '';
        node.querySelector('.time-label').textContent = `${status === 'running' ? '进行中' : status === 'failed' ? '失败' : '完成'}${duration}`;
        const text = [publicCommentary(data.purpose), publicCommentary(data.summary)].filter(Boolean).join('\n');
        const body = node.querySelector('.timeline-body');
        markdown(body, text);
        appendOverpassAttempts(body, data.diagnostics);
        body.hidden = !text;
        break;
      }
      case 'result':
        if (event.result && typeof event.result === 'object') {
          state.run.result = event.result;
          renderResult(event.result);
          appendTimeline('result', '调查结论已整理', '定位结论、证据与不确定性已归档至右侧结果面板。');
        }
        break;
      case 'error':
        state.runError = str(event.message) || '服务返回错误，未提供详细说明。';
        break;
      case 'done':
        finishOpeningMessage();
        state.run.status = typeof event.status === 'string' ? event.status : state.runError ? 'error' : 'completed';
        state.run.finishedAt=event.at || state.run.finishedAt;
        if (Number.isFinite(event.elapsedMs)) state.run.elapsedMs=event.elapsedMs;
        if (terminal(state.run)) {
          finishTimeline();
          closeStream();
          streamNotice();
          refreshHistory(false);
        }
        break;
      default: break; // Never render arbitrary or internal event payloads.
    }
    renderRunState();
  }
  function finishTimeline() {
    const failed = FAILURE.has(state.run?.status);
    $('timeline').querySelectorAll('.timeline-item.running').forEach(node => {
      node.classList.remove('running');
      // A terminal snapshot is not proof that an unfinished tool succeeded.
      node.classList.add(failed ? 'failed' : 'ended');
      if (node.dataset.kind === 'tool') node.querySelector('.time-label').textContent = '已结束 · 未收到完成状态';
    });
    state.deltaNode = null;
  }
  function closeStream() {
    if (state.source) { state.source.close(); state.source = null; }
    state.streamConnected = false;
  }
  function resetRunView() {
    closeStream();
    state.seen = new Set();
    state.anonymous = new Set();
    state.events = [];
    state.toolNodes = new Map();
    state.deltaNode = null;
    state.runError = '';
    state.answerDraft = null;
    state.openingMessage=null;state.setupNotes=[];
    $('timeline').replaceChildren();
    $('run-image').removeAttribute('src');
    streamNotice();
    resetFindings();
  }
  function mergeSnapshot(snapshot) {
    if (!snapshot || typeof snapshot !== 'object' || snapshot.id !== state.run?.id) return;
    const priorResult = state.run.result;
    state.run = {...state.run, ...snapshot};
    // Replaying events may contain older done states; the full snapshot wins afterwards.
    const snapshotStatus = snapshot.status;
    if (Array.isArray(snapshot.events)) snapshot.events.forEach(applyEvent);
    if (typeof snapshotStatus === 'string') state.run.status = snapshotStatus;
    state.run.result = snapshot.result || state.run.result || priorResult;
    if (terminal(state.run)) { finishTimeline(); closeStream(); streamNotice(); }
    renderRunState();
  }
  async function syncRun() {
    if (!state.run || state.syncBusy || state.loading || state.disposed) return;
    const id = state.run.id;
    const epoch = state.epoch;
    state.syncBusy = true;
    try {
      const snapshot = await request(runPath(id), {timeout:10000});
      if (epoch !== state.epoch || state.run?.id !== id) return;
      mergeSnapshot(snapshot);
      state.lastSync = Date.now();
      if (!state.streamConnected && running()) streamNotice('流连接正在恢复；已同步服务端记录，页面将继续自动重连。');
    } catch (error) {
      if (epoch === state.epoch) streamNotice(`暂时无法同步运行记录：${error.message} 正在自动重试；不要重复提交。`);
    } finally { state.syncBusy = false; }
  }
  function connectStream() {
    closeStream();
    if (!running()) return;
    if (!('EventSource' in window)) { streamNotice('浏览器不支持流式连接，已使用定期快照同步进度。'); return; }
    const id = state.run.id;
    const epoch = state.epoch;
    const source = new EventSource(`${runPath(id)}/events`);
    state.source = source;
    source.onopen = () => {
      if (epoch !== state.epoch) return;
      state.streamConnected = true;
      streamNotice();
      syncRun();
    };
    // The API uses default SSE messages, not named event listeners.
    source.onmessage = message => {
      if (epoch !== state.epoch || state.run?.id !== id) return;
      try { applyEvent(JSON.parse(message.data)); }
      catch { streamNotice('收到无法识别的进度事件，正在从服务端快照恢复。'); syncRun(); }
    };
    source.onerror = () => {
      if (epoch !== state.epoch || !running()) return;
      state.streamConnected = false;
      streamNotice('进度流暂时断开，正在自动重连。运行可能仍在后台继续，请勿重复提交。');
      if (source.readyState === EventSource.CLOSED) {
        closeStream(); // Snapshot polling continues even if the server closes the stream.
      }
      syncRun();
    };
  }
  async function selectRun(id, {created = false, restoring = false} = {}) {
    if (typeof id !== 'string' || !id) return;
    const epoch = ++state.epoch;
    const continuing = running() && state.run.id !== id;
    state.loading = true;
    state.run = null;
    resetRunView();
    clearImage();
    persist(id);
    $('consent').checked = false;
    $('history-dialog').close();
    renderRunState();
    try {
      const snapshot = await request(runPath(id));
      if (epoch !== state.epoch) return;
      if (!snapshot || snapshot.id !== id) throw new Error('运行快照无效，请从历史记录重新选择。');
      if (restoring && snapshot.mode === 'demo') {
        persist(null); setMode('live');
        toast('已准备好新的智能调查。', 6000);
        return;
      }
      state.run = {...snapshot, events:[]};
      setMode(snapshot.mode);
      $('prompt').value = str(snapshot.prompt);
      mergeSnapshot(snapshot);
      if (!terminal(state.run)) connectStream();
      formError();
      if (continuing) toast('先前的调查仍在后台运行，可在运行记录中返回。', 6000);
    } catch (error) {
      if (epoch !== state.epoch) return;
      formError(`${created ? '调查已创建，但暂时无法载入。请从运行记录恢复，不要重复提交。' : '无法载入选中的运行。'} ${error.message}`);
      if (error.status === 404) persist(null);
    } finally {
      if (epoch === state.epoch) { state.loading = false; renderRunState(); }
    }
  }
  function newSession({prompt = '', mode = 'live', quiet = false} = {}) {
    if (state.submitting || state.loading) return;
    const prior = state.run;
    const wasRunning = running();
    state.epoch++;
    state.run = null;
    state.cancelling = false;
    resetRunView();
    clearImage();
    persist(null);
    $('prompt').value = prompt;
    setMode(mode);
    formError();
    renderRunState();
    if (wasRunning) {
      const notice = `先前的调查 #${String(prior.id).slice(0, 8)} 仍在后台运行。新建不会取消它，可从左侧运行记录返回。`;
      streamNotice(notice);
      toast(notice, 7500);
    } else if (!quiet) toast('已开启一份新的调查。');
    $('prompt').focus({preventScroll:true});
  }
  async function submit(event) {
    event.preventDefault();
    if (locked()) return;
    const prompt = $('prompt').value.trim();
    formError();
    if (!prompt && !state.images.length) { formError('请添加图片或填写调查线索。'); return; }
    if (state.imageBusy) { formError('图片正在读取，请稍候。'); return; }
    if (!modeReady()) { formError('当前模式尚未就绪，请点击右上角检查本地服务连接。'); checkStatus(); return; }
    if (state.mode === 'live' && !$('consent').checked) { formError('实时调查需要你明确同意本次图片分析与外部公开查询。'); return; }
    const body = {prompt, skills:[...state.skills], mode:'live', useCaseGuide:$('use-case-guide').checked};
    if (state.images.length) body.images = state.images.map(({dataUrl}) => ({dataUrl}));
    if (state.mode === 'live') body.consent = true;
    state.submitting = true;
    updateForm();
    try {
      const result = await request('/api/runs', {method:'POST', body, timeout:30000});
      if (!result || typeof result.id !== 'string' || !result.id) throw new Error('提交响应缺少运行 ID。请先检查运行记录，避免重复提交。');
      await selectRun(result.id, {created:true});
      refreshHistory(false);
    } catch (error) { formError(error.message); refreshHistory(false); }
    finally { state.submitting = false; $('consent').checked = false; updateForm(); }
  }
  async function cancelRun() {
    if (!running() || state.cancelling) return;
    const id = state.run.id;
    const epoch = state.epoch;
    state.cancelling = true;
    updateForm();
    try {
      await request(`${runPath(id)}/cancel`, {method:'POST', body:{}});
      if (epoch === state.epoch) {
        streamNotice('停止请求已发送，正在等待服务端确认。已有结果不会被删除。');
        await syncRun();
      }
    } catch (error) { if (epoch === state.epoch) toast(`停止请求未确认：${error.message}`, 6500); }
    finally { if (epoch === state.epoch) { state.cancelling = false; updateForm(); } }
  }
  function renderHistory() {
    $('history-list').replaceChildren();
    $('history-count').textContent = String(state.history.length);
    $('history-count').hidden = !state.history.length;
    if (!state.history.length) {
      $('history-list').append(el('p', 'history-empty', '还没有调查记录。从一个线索开始吧。'));
      return;
    }
    for (const run of state.history) {
      const button = el('button', `history-item${state.run?.id === run.id ? ' selected' : ''}`);
      button.disabled = state.submitting || state.loading;
      button.append(el('h3', '', str(run.prompt) || '图片线索调查'));
      const meta = el('div', 'history-item-meta');
      const mode = el('span', `mode-badge${run.mode === 'live' ? ' live' : ''}`, run.mode === 'demo' ? '模拟演示' : run.guidance?.protocol==='hint_assisted'?'线索辅助':'实时');
      meta.append(mode, el('span', '', date(run.createdAt)), el('span', `run-status ${FAILURE.has(run.status) ? 'failed' : terminal(run) ? 'completed' : 'running'}`, statusLabel(run.status)));
      button.append(meta);
      button.addEventListener('click', () => selectRun(run.id));
      $('history-list').append(button);
    }
  }
  async function refreshHistory(showLoading = true) {
    const version = ++state.historyVersion;
    $('refresh-history').disabled = true;
    if (showLoading) $('history-description').textContent = '正在同步记录…';
    try {
      const data = await request('/api/runs');
      if (version !== state.historyVersion) return;
      const runs = Array.isArray(data) ? data : data?.runs;
      if (!Array.isArray(runs)) throw new Error('运行记录响应格式无效。');
      state.history = runs.filter(run => run && typeof run.id === 'string').sort((a,b) => (Date.parse(b.createdAt) || 0) - (Date.parse(a.createdAt) || 0));
      $('history-description').textContent = `${state.history.length} 份调查 · 来自本地服务`;
      renderHistory();
    } catch (error) {
      if (version !== state.historyVersion) return;
      $('history-description').textContent = '记录暂未同步';
      if (showLoading) {
        $('history-list').replaceChildren(el('p', 'history-empty', error.message));
      }
    } finally { if (version === state.historyVersion) $('refresh-history').disabled = false; }
  }
  function exportReport() {
    const run = state.run;
    if (!run?.result) return;
    const result = run.result;
    // Treat backend values as report text, not executable HTML/Markdown directives.
    const literal = value => textValue(value).replace(/\\/g, '\\\\').replace(/[<>&]/g, c => ({'<':'&lt;','>':'&gt;','&':'&amp;'}[c])).replace(/([`*_{}\[\]()#!|])/g, '\\$1');
    const evidence = Array.isArray(result.evidence) ? result.evidence.filter(x => typeof x === 'string') : [];
    const limitations = Array.isArray(result.limitations) ? result.limitations.filter(x => typeof x === 'string') : [];
    const content = [
      '# GeoAgent 地理调查报告', '',
      run.mode === 'demo' ? '> 模拟演示：本报告为模拟结果，不构成事实依据。' : '> 实时调查：结果需独立核验，不代表确定定位或校准精度。', '',
      `- 运行 ID：${literal(run.id)}`, `- 创建时间：${literal(run.createdAt)}`, `- 状态：${literal(statusLabel(run.status))}`, '',
      `- 实际耗时：${Number.isFinite(run.elapsedMs)?(run.elapsedMs/1000).toFixed(3)+' 秒':'旧记录未保存'}`,
      `- 推理强度：${literal(run.engine?.effort || '旧记录未保存')}`,
      `- 测试条件：${run.guidance?'外部线索辅助核验（非无提示盲测）':'未加载已保存的案例辅助线索'}`,
      `- 定位层级：${literal(result.positioning?.precision || '旧记录未保存')}`, '',
      '## 调查线索', '', literal(run.prompt) || '仅图片线索（报告不嵌入原图）', '',
      ...(run.guidance?['### 外部待核验线索', '', ...run.guidance.clues.map((clue,index)=>`${index+1}. ${literal(clue)}`),'']:[]),
      '## 调查结论', '', literal(result.location) || '未能确定地点', '', literal(result.summary), '',
      `参考坐标：${result.coordinates && Number.isFinite(result.coordinates.lat) && Number.isFinite(result.coordinates.lon) ? `${result.coordinates.lat}, ${result.coordinates.lon}` : '未提供'}`,
      `地图参考点：${run.map?.coordinates ? `${run.map.coordinates.lat}, ${run.map.coordinates.lon}` : '未确定'}（不等于精确拍摄点）`,
      `详细地址：${literal(result.positioning?.detailedAddress || '未确认')}`,
      `坐标状态：${literal(result.positioning?.coordinateStatus || 'unknown')}`,
      `大概方位（非拍摄点）：${result.approximatePosition?`${result.approximatePosition.lat}, ${result.approximatePosition.lon}；${literal(result.approximatePosition.method)}；${literal(result.approximatePosition.basis)}`:'未形成'}`,
      `地图说明：${literal(run.map?.note || '')}`,
      `后端置信度标记：${literal(result.confidence) || '未提供'}（非校准精度）`, '',
      '## 证据', '', ...(evidence.length ? evidence.map((item,index) => `${index + 1}. ${literal(item)}`) : ['未提供证据。']), '',
      '## 边界与不确定性', '', ...(limitations.length ? limitations.map(item => `- ${literal(item)}`) : ['后端未提供，请独立核验。']), '',
      '---', '地图仅为示意，不代表精确边界或实际定位范围。报告不包含模型内部推理。', ''
    ].join('\n');
    const url = URL.createObjectURL(new Blob(['\uFEFF', content], {type:'text/markdown;charset=utf-8'}));
    const anchor = el('a');
    anchor.href = url;
    anchor.download = `GeoAgent-${run.mode}-${String(run.id).replace(/[^a-zA-Z0-9_-]/g, '_').slice(0,64)}.md`;
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    toast('Markdown 报告已导出。');
  }
  function openDialog(id) {
    const dialog = $(id);
    if (!dialog.open) dialog.showModal();
  }

  $('investigation-form').addEventListener('submit', submit);
  $('prompt').addEventListener('input', () => { formError(); updateForm(); });
  $('consent').addEventListener('change', () => { formError(); updateForm(); });
  $('mode-demo').addEventListener('click', () => setMode('demo'));
  $('mode-live').addEventListener('click', () => setMode('live'));
  $('image-input').addEventListener('change', event => { readImages(Array.from(event.target.files || [])); event.target.value = ''; });
  $('preview-select').addEventListener('change', () => refreshPreview($('preview-select').selectedIndex));
  $('remove-image').addEventListener('click', () => {
    const index = $('preview-select').selectedIndex;
    state.images.splice(index, 1);
    refreshPreview(index);
    formError();
  });
  $('run-image').addEventListener('error', () => { $('run-image').hidden = true; });
  let dragDepth = 0;
  $('drop-zone').addEventListener('dragenter', event => { event.preventDefault(); if (!locked()) { dragDepth++; $('drop-zone').classList.add('drag-over'); } });
  $('drop-zone').addEventListener('dragover', event => { event.preventDefault(); if (event.dataTransfer) event.dataTransfer.dropEffect = locked() ? 'none' : 'copy'; });
  $('drop-zone').addEventListener('dragleave', event => { event.preventDefault(); if (--dragDepth <= 0) { dragDepth = 0; $('drop-zone').classList.remove('drag-over'); } });
  $('drop-zone').addEventListener('drop', event => {
    event.preventDefault(); dragDepth = 0; $('drop-zone').classList.remove('drag-over');
    const files = [...(event.dataTransfer?.files || [])];
    readImages(files);
  });
  // Prevent accidental navigation when a file is dropped outside the upload target.
  window.addEventListener('dragover', event => { if ([...(event.dataTransfer?.types || [])].includes('Files')) event.preventDefault(); });
  window.addEventListener('drop', event => { if (event.dataTransfer?.files?.length) event.preventDefault(); });
  document.addEventListener('paste', event => {
    if (document.querySelector('dialog[open]')) return;
    const files = [...(event.clipboardData?.items || [])].filter(entry => entry.kind === 'file' && entry.type.startsWith('image/')).map(item => item.getAsFile());
    if (files.length) { event.preventDefault(); readImages(files); }
  });
  document.querySelectorAll('.sample-chip').forEach(button => button.addEventListener('click', () => {
    newSession({prompt:samples[button.dataset.sample], mode:'live', quiet:true});
    toast('已载入提问模板；上传图片，开启一次调查。');
  }));
  $('new-session').addEventListener('click', () => newSession());
  $('new-nav').addEventListener('click', () => newSession());
  $('desk-nav').addEventListener('click', () => { $('workspace').scrollIntoView({behavior:'smooth'}); $('prompt').focus({preventScroll:true}); });
  $('cancel-button').addEventListener('click', cancelRun);
  $('retry-run').addEventListener('click', () => newSession({prompt:str(state.run?.prompt), mode:'live'}));
  $('history-nav').addEventListener('click', () => { openDialog('history-dialog'); refreshHistory(); });
  $('refresh-history').addEventListener('click', () => refreshHistory());
  $('connection-button').addEventListener('click', () => { openDialog('status-dialog'); renderStatus(); });
  $('refresh-status').addEventListener('click', checkStatus);
  $('about-button').addEventListener('click', () => openDialog('about-dialog'));
  document.querySelectorAll('[data-close]').forEach(button => button.addEventListener('click', () => $(button.dataset.close).close()));
  document.querySelectorAll('dialog').forEach(dialog => dialog.addEventListener('click', event => {
    const rect = dialog.getBoundingClientRect();
    if (event.target === dialog && (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom)) dialog.close();
  }));
  for (const tab of ['result','evidence']) {
    $(`tab-${tab}`).addEventListener('click', () => selectTab(tab));
    $(`tab-${tab}`).addEventListener('keydown', event => {
      if (['ArrowLeft','ArrowRight','Home','End'].includes(event.key)) { event.preventDefault(); selectTab(event.key === 'Home' ? 'result' : event.key === 'End' ? 'evidence' : tab === 'result' ? 'evidence' : 'result', true); }
    });
  }
  $('export-button').addEventListener('click', exportReport);
  $('map-focus').addEventListener('click',()=>{state.mapZoom=state.mapZoom===2?4:2;updateMapView();});
  $('map-world').addEventListener('click',()=>{state.mapZoom=1;updateMapView();});
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) { checkStatus(); if (state.run) { syncRun(); if (running() && !state.source) connectStream(); } }
  });
  window.addEventListener('online', () => { checkStatus(); if (running()) { syncRun(); if (!state.source) connectStream(); } });
  const statusTimer = setInterval(() => { if (!document.hidden) checkStatus(); }, 20000);
  function renderElapsed() {
    const r=state.run;if (!r) return;
    const ms=Number.isFinite(r.elapsedMs)?r.elapsedMs:Math.max(0,(r.finishedAt?Date.parse(r.finishedAt):Date.now())-Date.parse(r.createdAt));
    if (!Number.isFinite(ms)) { $('elapsed-time').textContent='未记录';return; }
    const sec=terminal(r)?Math.round(ms/1000):Math.floor(ms/1000);
    $('elapsed-time').textContent=`${Math.floor(sec/60)}分 ${String(sec%60).padStart(2,'0')}秒${terminal(r)?'':' · 进行中'}`;
  }
  const elapsedTimer=setInterval(()=>{if (!document.hidden) renderElapsed();},1000);
  const snapshotTimer = setInterval(() => {
    if (running()) {
      syncRun();
      if (!state.source && 'EventSource' in window) connectStream();
    }
  }, 8000);
  window.addEventListener('pagehide', () => { closeStream(); });
  window.addEventListener('pageshow', event => { if (event.persisted) { checkStatus(); if (running()) { syncRun(); connectStream(); } } });
  window.addEventListener('beforeunload', () => { state.disposed = true; clearInterval(statusTimer); clearInterval(snapshotTimer); clearInterval(elapsedTimer); });

  setMode('live');
  loadWorldMap();
  resetFindings();
  renderRunState();
  checkStatus();
  refreshHistory(false);
  try {
    const explicit=new URLSearchParams(location.search).get('run');
    const selected=/^[a-f0-9-]{36}$/.test(explicit || '')?explicit:localStorage.getItem(STORAGE_KEY);
    if (selected) selectRun(selected, {restoring:true});
  } catch { /* Optional persistence. */ }
})();
