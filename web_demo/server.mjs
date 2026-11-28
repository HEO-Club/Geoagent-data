import http from 'node:http';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { readFile, writeFile, mkdir, readdir, rename, unlink, rmdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { RpcClient, discoverCodex, pythonPath, exec, RESULT_SCHEMA, buildInstructions, toPublicTool, selectExtraHighEffort } from './lib/codex.mjs';
import { addSpatialEvidenceLimitations, publicSourceUrls, applyCoordinatePolicy } from './lib/positioning.mjs';
import { makeRedactor, decodeImage, validateRequest, normalizeResult } from './lib/security.mjs';
import { CodexMessageStream } from './lib/streaming.mjs';
import { mapFromAnswer, needsMapLookup, mapFromGeocode } from './lib/map-reference.mjs';
import { publicTokenUsage, publicRateLimits } from './lib/usage.mjs';
import { caseMetrics, normalizeReference } from './public/case-metrics.mjs';
import { matchCaseGuide, buildModelInput, textSha256 } from './lib/case-guide.mjs';
import { createFinalizationReminder } from './lib/budget.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.dirname(HERE);
const ACTIVE = new Set(['queued', 'running']);
function attachImagePaths(run, extensions) {
  if (!Array.isArray(extensions) || extensions.length > 8 || extensions.some(ext => !['png', 'jpg', 'webp'].includes(ext))) {
    throw new Error('图片记录格式无效');
  }
  run.imageExtensions = extensions;
  run.imageExtension = extensions[0];
  run.imagePaths = extensions.map((ext, i) => path.join(run.dir, `${i ? 'input-' + (i + 1) : 'input'}.${ext}`));
  run.imagePath = run.imagePaths[0];
  run.imageCount = extensions.length;
  run.imageUrls = extensions.map((_, i) => `/api/runs/${run.id}/${i ? 'images/' + (i + 1) : 'image'}`);
  run.imageUrl = run.imageUrls[0] || null;
}
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs':'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp', '.geojson':'application/geo+json; charset=utf-8' };

async function readSkills() {
  const skills = [];
  for (const name of await readdir(path.join(HERE, 'skills'))) {
    const file = path.join(HERE, 'skills', name, 'SKILL.md');
    if (!existsSync(file)) continue;
    const content = await readFile(file, 'utf8');
    skills.push({ id: name, name: ({ 'visual-investigation': '视觉线索提取', 'geo-verification': '地理交叉核验', 'terrain-context': '地形与环境约束' })[name] || name,
      description: /^description:\s*(.+)$/m.exec(content)?.[1] || '', content, path: file });
  }
  return skills;
}

export async function createApp({ store = process.env.GEOAGENT_WEB_DATA || path.join(ROOT, '.cache', 'geoagent-web-demo'), referenceStore = path.resolve(store)+'-references', liveRunner = null, probeOverride = null, demoSpeed = 1, allowReplay = false, mapGeocoder = null } = {}) {
  await mkdir(store, { recursive: true });
  // MCP and the post-run geocoder run in separate Python processes.
  const budgetEnvironment = {GEOAGENT_DEFAULT_SERPAPI_BUDGET_DB:path.resolve(store, 'serpapi-' + randomUUID() + '.sqlite')};
  if (process.env.SERPAPI_BUDGET_DB) budgetEnvironment.SERPAPI_BUDGET_DB = path.resolve(process.env.SERPAPI_BUDGET_DB);
  const skills = await readSkills();
  const redact = makeRedactor(path.join(ROOT, '.env'));
  const python = pythonPath(ROOT);
  const runs = new Map(); const listeners = new Map(); const controls = new Map(); const saves = new Map();
  const references=new Map();
  if(existsSync(referenceStore))for(const file of await readdir(referenceStore)){
    if(!/^[a-f0-9-]{36}\.json$/.test(file))continue;
    try{references.set(file.slice(0,-5),normalizeReference(JSON.parse(await readFile(path.join(referenceStore,file),'utf8'))));}catch{}
  }
  let creating = false;
  let probeCache = null; let probeAt = 0; let probePending = null;
  const publicRun = run => {
    const { dir, imagePath, imagePaths, rpc, ...rest } = run;
    return rest;
  };
  for (const id of await readdir(store)) {
    if (!/^[a-f0-9-]{36}$/.test(id)) continue;
    try {
      const run = JSON.parse(await readFile(path.join(store, id, 'run.json'), 'utf8'));
      run.dir = path.join(store, id);
      attachImagePaths(run, run.imageExtensions ?? (run.imageExtension ? [run.imageExtension] : []));
      if (ACTIVE.has(run.status)) {
        run.status = 'interrupted';
        run.finishedAt = run.events.at(-1)?.at || run.createdAt;
        run.elapsedMs = Math.max(0, Date.parse(run.finishedAt) - Date.parse(run.createdAt));
        run.events.push({ seq: run.events.length + 1, at: run.finishedAt, type: 'error', message: '上次本地服务已退出，此任务已中断，请重新运行。' }, { seq: run.events.length + 2, at: run.finishedAt, elapsedMs: run.elapsedMs, type: 'done', status: 'interrupted' });
      }
      runs.set(id, run);
    } catch {}
  }
  async function persist(run) {
    const prev = saves.get(run.id) || Promise.resolve();
    const operation = prev.catch(() => {}).then(async () => {
      await writeFile(path.join(run.dir, 'run.json.tmp'), JSON.stringify(publicRun(run)), { mode: 0o600 });
      await rename(path.join(run.dir, 'run.json.tmp'), path.join(run.dir, 'run.json'));
    });
    saves.set(run.id, operation);
    await operation;
  }
  function emit(run, type, data = {}) {
    const clean = JSON.parse(redact(JSON.stringify(data)));
    const event = { ...clean, type, seq: run.events.length + 1, at: new Date().toISOString() };
    run.events.push(event);
    if (type === 'result') run.result = clean.result;
    if (type === 'connection') run.engine = clean.engine;
    if (type === 'usage') run.usage = clean.usage;
    if (type === 'map') run.map = clean.map;
    if (type === 'done') { run.status = data.status; run.finishedAt = event.at; run.elapsedMs = Math.max(0, Date.parse(event.at) - Date.parse(run.createdAt)); event.elapsedMs = run.elapsedMs; }
    const wire = `id: ${event.seq}\ndata: ${JSON.stringify(event)}\n\n`;
    for (const res of listeners.get(run.id) || []) {
      // Disconnect slow consumers; they can replay from the persisted sequence.
      if (res.writableLength > 1024 * 1024) res.destroy(); else res.write(wire);
    }
    persist(run).catch(() => {});
  }
  async function probe() {
    if (probeOverride) return { ...probeOverride, skills: skills.map(({ content, path: p, ...s }) => s), demoAvailable: allowReplay, defaultMode: 'live' };
    if (probeCache && Date.now() - probeAt < 30000) return probeCache;
    if (probePending) return probePending;
    probePending = (async () => {
      const bin = await discoverCodex();
      const [v, login, py] = await Promise.allSettled([
        exec(bin, ['--version'], { windowsHide: true, timeout: 10000 }),
        exec(bin, ['login', 'status'], { windowsHide: true, timeout: 10000 }),
        exec(python, [path.join(HERE, 'mcp_bridge.py'), '--probe'], { cwd: ROOT, windowsHide: true, timeout: 20000, env: { ...process.env, PYTHONUTF8: '1' } })
      ]);
      const mcp = py.status === 'fulfilled' ? JSON.parse(py.value.stdout) : { available: false, toolCount: 0 };
      const loginText = login.status === 'fulfilled' ? login.value.stdout + login.value.stderr : '';
      probeCache = { codex: { available: v.status === 'fulfilled', version: v.status === 'fulfilled' ? v.value.stdout.trim() : null,
        authenticated: /logged in|已登录/i.test(loginText) }, python: { available: py.status === 'fulfilled' },
        mcp: { available: mcp.available, toolCount: mcp.toolCount, realToolApi: mcp.realToolApi, blockedTools: mcp.blockedTools || [] },
        skills: skills.map(({ content, path: p, ...s }) => s), demoAvailable: allowReplay, defaultMode: 'live' };
      probeAt = Date.now(); return probeCache;
    })();
    try { return await probePending; } finally { probePending = null; }
  }
  function end(run, status, message) {
    if (!ACTIVE.has(run.status)) return;
    if (message) emit(run, 'error', { message });
    if (run.engine && run.engine.status !== status) emit(run, 'connection', { engine: { ...run.engine, status } });
    emit(run, 'done', { status });
  }

  async function runLive(run) {
    if (!ACTIVE.has(run.status)) return;
    const control = { cancelled: false, rpc: null, abort: new AbortController() }; controls.set(run.id, control);
    let watchdog, finalizationTimer;
    try {
      emit(run, 'phase', { label: '启动智能调查', detail: '正在建立独立调查会话，准备图片与地理工具。' });
      const status = await probe();
      if (control.cancelled) return;
      if (!status.codex.available || !status.codex.authenticated) throw new Error('本机 Codex 未安装或未登录。请在终端执行 codex login 后重试。');
      if (!status.mcp.available) throw new Error('项目 Python/MCP 依赖不可用。请配置 GEOAGENT_PYTHON 或安装 requirements.txt。');
      const bridgeInfo = JSON.parse((await exec(python, [path.join(HERE, 'mcp_bridge.py'), '--probe'], { cwd: ROOT, windowsHide: true, timeout: 20000, signal: control.abort.signal, env: { ...process.env, PYTHONUTF8: '1' } })).stdout);
      const args = ['app-server', '-c', 'web_search="disabled"'];
      for (const name of ['shell_tool', 'multi_agent', 'apps', 'plugins', 'computer_use', 'browser_use', 'image_generation', 'code_mode', 'memories']) args.push('-c', `features.${name}=false`);
      // Do not mutate ~/.codex/config.toml or reuse unrelated user MCP servers.
      for (const name of bridgeInfo.existingMcpNames || []) {
        if (!/^[A-Za-z0-9_-]+$/.test(name)) throw new Error('本机 MCP 配置含非标准服务名；请为演示使用仅含字母、数字、下划线或连字符的服务名。');
        args.push('-c', `mcp_servers.${name}.enabled=false`);
      }
      const binary = await discoverCodex();
      if (control.cancelled) return;
      const rpc = new RpcClient(binary, args, { cwd: run.dir, env: { ...process.env } });
      control.rpc = rpc;
      let threadId; let turnId; let toolCalls = 0; const sources = new Set();
      const deliveredImages = new Set();
      let searchCount = 0, spatialCheckStarted = false, verificationPromptSent = false;
      run.searchAuditVersion = 1;
      const remind = createFinalizationReminder({
        active:()=>ACTIVE.has(run.status)&&!!threadId&&!!turnId&&!control.cancelled,
        send:text=>rpc.request('turn/steer',{threadId,expectedTurnId:turnId,input:[{type:'text',text}]},10000),
        onAccepted:()=>emit(run,'phase',{label:'整理调查结论',detail:'正在收拢已取得的证据，并明确尚未核实的部分。'}),
      });
      const messages = new CodexMessageStream((type, data) => emit(run, type, data));
      let finishResolve; let finishReject;
      const finished = new Promise((resolve, reject) => { finishResolve = resolve; finishReject = reject; });
      // Mark handled immediately, including early connection failures before await.
      finished.catch(() => {});
      control.abort.signal.addEventListener('abort', () => finishReject(new Error('任务已停止')), { once: true });
      rpc.onClose = error => { if (ACTIVE.has(run.status)) finishReject(error); };
      rpc.onNotification = (method, params) => {
        if (!ACTIVE.has(run.status)) return;
        if (params.threadId && threadId && params.threadId !== threadId) return;
        const item = params.item;
        if (method === 'thread/tokenUsage/updated') emit(run, 'usage', { usage: { ...run.usage, tokens: publicTokenUsage(params.tokenUsage) } });
        messages.onNotification(method, params);
        if (['item/started', 'item/completed'].includes(method) && item?.type === 'mcpToolCall' && item.server === 'geoagent') {
          if (method === 'item/completed') for (const url of publicSourceUrls(item)) sources.add(redact(url));
          const receipt = toPublicTool(item, method === 'item/completed', redact);
          emit(run, 'tool', receipt);
          if (receipt.comparisonImageId) deliveredImages.add(receipt.comparisonImageId);
          if (/^(map_layer_query|streetview_query|osm_query)__/.test(item.tool)) spatialCheckStarted = true;
          if (method === 'item/completed' && item.tool.startsWith('web_search__')) {
            searchCount++;
            if (searchCount >= 3 && run.imagePath && !spatialCheckStarted && !verificationPromptSent && turnId && toolCalls < 12) {
              verificationPromptSent = true;
              void rpc.request('turn/steer', {threadId, expectedTurnId:turnId, input:[{type:'text',
                text:'已进行多轮网页检索。若已有具体公共地点候选，请用地图或街景对照一处能排除候选的空间关系。若线索仅到国家级，说明缺少哪项证据，勿随机取点。'}]}, 10000).catch(()=>{});
            }
          }
          if(method==='item/completed'&&toolCalls>=12)void remind('已完成至少12次工具调用，需要为最终回答保留预算');
          if (method === 'item/started' && ++toolCalls > 20) { rpc.request('turn/interrupt', { threadId, turnId }).catch(() => {}); finishReject(new Error('已达到本次 20 次工具调用上限，请补充线索后再试。')); }
        }
        // Deliberately ignore item/reasoning/*, command output, raw response and credentials.
        if (method === 'turn/completed') {
          if (params.turn?.status === 'completed') finishResolve(messages.finalText);
          else finishReject(new Error(params.turn?.error?.message || (control.cancelled ? '任务已停止' : 'Codex 本轮未成功完成')));
        }
        if (method === 'error' && !params.willRetry) finishReject(new Error(params.error?.message || 'Codex 服务错误'));
      };
      watchdog = setTimeout(() => {
        if (threadId && turnId) rpc.request('turn/interrupt', { threadId, turnId }, 3000).catch(() => {});
        finishReject(new Error('本次调查超过 15 分钟，已停止；可补充线索后重试。'));
        rpc.close();
      }, 15 * 60 * 1000);
      await rpc.initialize();
      if (control.cancelled) return;
      const models = await rpc.request('model/list', {});
      const { model, effort } = selectExtraHighEffort(models);
      try { const limits = await rpc.request('account/rateLimits/read', {}, 6000); emit(run, 'usage', { usage: { ...run.usage, before: publicRateLimits(limits) } }); } catch {}
      const selected = skills.filter(s => run.skills.includes(s.id));
      const mcpConfig = { command: python, args: [path.join(HERE, 'mcp_bridge.py')], cwd: ROOT, enabled: true, required: true,
        // The user explicitly consents before a live run. Only this privacy-filtered
        // GeoAgent server is preapproved; all other MCPs and permission requests are denied.
        default_tools_approval_mode: 'approve', supports_parallel_tool_calls: false,
        startup_timeout_sec: 45, tool_timeout_sec: 130,
        env: { ...budgetEnvironment, ...Object.fromEntries(['SERPAPI_MAX_REQUESTS','SERPAPI_MAX_WEB_REQUESTS','POI_DEFAULT_PROVIDER','WEB_SEARCH_PROVIDER','GEOCODE_PROVIDER',
            'WEB_PAGE_READ_JS_ENGINE','WEB_PAGE_READ_BROWSER_CHANNEL']
            .filter(key => process.env[key]).map(key => [key, process.env[key]])),
          GEOAGENT_MCP_WORKSPACE: path.join(run.dir, 'tools'), GEOAGENT_MCP_FILE_ROOTS: run.dir,
          GEOAGENT_MCP_IMAGES: run.imagePaths.join(';'), PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' } };
      const started = await rpc.request('thread/start', { cwd: run.dir, model, ephemeral: true, approvalPolicy: 'never', sandbox: 'read-only',
        developerInstructions: buildInstructions(selected), config: { 'mcp_servers.geoagent': mcpConfig } });
      threadId = started.thread.id; control.threadId = threadId;
      if (control.cancelled) return;
      emit(run, 'connection', { engine: { provider: 'codex-app-server', model, effort, threadId, status: 'ready', imageAttached: !!run.imagePath, imageCount: run.imageCount } });
      emit(run, 'phase', { label: '调查开始', detail: `${selected.length} 项调查技能已加载 · 地理工具已就绪` });
      const input = [{ type: 'text', text: buildModelInput(run) }];
      for (const imagePath of run.imagePaths) input.push({ type: 'localImage', path: imagePath });
      // Skills are actually loaded via trusted full-text developer instructions, not cosmetic tags.
      const turn = await rpc.request('turn/start', { threadId, input, effort, outputSchema: RESULT_SCHEMA });
      turnId = turn.turn.id; control.turnId = turnId;
      if (control.cancelled) return;
      finalizationTimer=setTimeout(()=>void remind('已运行8分钟，需要为最终回答保留时间'),8*60*1000);
      emit(run, 'connection', { engine: { ...run.engine, turnId, status: 'running' } });
      const output = await finished;
      if (!ACTIVE.has(run.status)) return;
      let parsed;
      try {
        const answer = applyCoordinatePolicy(normalizeResult(JSON.parse(output)), [...sources], [...deliveredImages]);
        const receipts = run.events.filter(event => event.type === 'tool' && event.status !== 'running');
        parsed = addSpatialEvidenceLimitations(answer, receipts);
      } catch {
        throw new Error('本次未得到有效结构化结论；已保留调查过程，请补充线索重试。');
      }
      run.sourceUrls = [...sources];
      run.resultAt = new Date().toISOString();
      emit(run, 'result', { result: parsed });
      emit(run, 'connection', { engine: { ...run.engine, status: 'completed' } });
      try { const limits = await rpc.request('account/rateLimits/read', {}, 6000); emit(run, 'usage', { usage: { ...run.usage, after: publicRateLimits(limits) } }); } catch {}
      let map = mapFromAnswer(parsed);
      if (!map && needsMapLookup(parsed, run.prompt) && !control.cancelled) {
        emit(run, 'map', { map: { status:'loading',label:parsed.location,note:'正在根据结论核验地图参考点…' } });
        try {
          let payload;
          if (mapGeocoder) payload = await mapGeocoder(parsed.location);
          else {
            const pending = exec(python, [path.join(HERE,'mcp_bridge.py'),'--geocode-result'], {cwd:ROOT,windowsHide:true,timeout:35000,signal:control.abort.signal,env:{...process.env,...budgetEnvironment,PYTHONUTF8:'1'}});
            pending.child.stdin.end(JSON.stringify({query:parsed.location}));
            payload=JSON.parse((await pending).stdout);
          }
          map=mapFromGeocode(parsed,payload);
        } catch { map={status:'unavailable',label:parsed.location,note:'地图定位暂未成功，保留文字结论，不猜测坐标。'}; }
      }
      if (!control.cancelled) emit(run, 'map', { map: map || {status:'not_applicable',label:parsed.location,note:'本次没有适合标注的地点，或用户要求仅本地处理。'} });
      end(run, 'completed');
    } catch (error) {
      if (!control.cancelled) {
        if (run.engine) emit(run, 'connection', { engine: { ...run.engine, status: 'error' } });
        end(run, 'error', redact(error.message));
      }
    } finally {
      clearTimeout(watchdog); clearTimeout(finalizationTimer); control.rpc?.close(); controls.delete(run.id);
    }
  }

  async function runDemo(run) {
    if (!ACTIVE.has(run.status)) return;
    const control = { cancelled: false }; controls.set(run.id, control);
    const tick = async (type, data, ms = 650) => { await delay(ms * demoSpeed); if (control.cancelled) return false; emit(run, type, data); return true; };
    try {
      const scenario = [
        ['phase', { label: '演示回放 · 非真实调查', detail: '以下是固定示例，不分析上传图片，不调用模型和外部 API。' }],
        ['analysis', { text: '这是一段交互演示。示例任务是核验“巴黎埃菲尔铁塔”的公开地理信息；本次输入和图片不会参与计算。' }],
        ['phase', { label: '加载技能', detail: run.skills.length ? skills.filter(s => run.skills.includes(s.id)).map(s => s.name).join(' · ') : '基础证据核验流程' }],
        ['tool', { id: 'demo-search', name: 'web_search__search', status: 'running', purpose: '演示：检索示例地标的公开信息', summary: '模拟工具事件，不会实际发起请求' }],
        ['tool', { id: 'demo-search', name: 'web_search__search', status: 'completed', purpose: '演示：检索示例地标的公开信息', summary: '固定回放示例', durationMs: 850 }],
        ['analysis', { text: '演示证据卡将展示来源、地点与不确定性。真实运行时，这里会随着 Codex 的公开进度消息实时更新。' }],
        ['tool', { id: 'demo-geo', name: 'geocode__lookup', status: 'running', purpose: '演示：核验地图坐标', summary: '模拟工具事件' }],
        ['tool', { id: 'demo-geo', name: 'geocode__lookup', status: 'completed', purpose: '演示：核验地图坐标', summary: '固定回放示例', durationMs: 620 }]
      ];
      for (const [type, data] of scenario) if (!await tick(type, data)) return;
      const text = '示例调查已完成。地图、证据和最终结果会自动更新，无需刷新页面。';
      for (const part of text.match(/.{1,5}/gu)) if (!await tick('delta', { text: part }, 60)) return;
      if (!control.cancelled) {
        emit(run, 'result', { result: { location: '演示示例 · 法国巴黎 · 埃菲尔铁塔', summary: '固定演示结果，用于展示产品交互，不是对本次图片或问题的定位结论。', coordinates: { lat: 48.85837, lon: 2.294481 }, confidence: 'unknown',
          evidence: ['固定示例地标：埃菲尔铁塔（未发起实时检索）', '示例公开网站：https://www.toureiffel.paris/'], limitations: ['演示回放：没有使用 Codex，也没有分析本次上传内容。', '需切换“真实运行”并授权，才会执行真实调查。'] } });
        end(run, 'completed');
      }
    } finally { controls.delete(run.id); }
  }
  async function startRun(body) {
    if (body?.mode === 'demo' && !allowReplay) throw new Error('当前应用只运行真实 Codex，固定演示已禁用；不会用模拟答案替代真实调用。');
    if (creating || [...runs.values()].some(r => ACTIVE.has(r.status))) throw Object.assign(new Error('已有调查正在运行，请先等待或停止。'), { statusCode: 409 });
    creating = true;
    try {
    const valid = validateRequest(body, skills);
    const decoded = (body.images ?? (body.image ? [body.image] : [])).map(decodeImage);
    if (decoded.reduce((sum, image) => sum + image.bytes.length, 0) > 10 * 1024 * 1024) {
      throw new Error('本题图片合计不得超过 10 MB');
    }
    const id = randomUUID(); const dir = path.join(store, id);
    await mkdir(dir);
    const run = { ...valid, id, dir, createdAt: new Date().toISOString(), status: 'running', events: [] };
    attachImagePaths(run, decoded.map(image => image.extension));
    run.imageHashes = decoded.map(image => textSha256(image.bytes));
    let pixelSha256;
    try {
      for (const [i, image] of decoded.entries()) {
        await writeFile(run.imagePaths[i], image.bytes, { mode: 0o600 });
        const validation = await exec(python, [path.join(HERE, 'mcp_bridge.py'), '--validate-image', run.imagePaths[i]],
          { windowsHide: true, timeout: 10000, env: { ...process.env, PYTHONUTF8: '1' } });
        const metadata = JSON.parse(validation.stdout);
        if (!metadata.valid || !/^[0-9a-f]{64}$/.test(metadata.pixelSha256)) throw new Error('invalid image');
        if (i === 0) pixelSha256 = metadata.pixelSha256;
      }
    } catch {
      await Promise.allSettled(run.imagePaths.map(file => unlink(file)));
      await rmdir(dir);
      throw new Error('图片无法解码、尺寸过大或本机缺少 Pillow；请检查本题的所有图片。');
    }
    const guidance=valid.mode==='live'&&decoded.length===1?matchCaseGuide({prompt:valid.prompt,imageSha256:run.imageHashes[0],pixelSha256,enabled:body.useCaseGuide!==false}):null;
    if(guidance){run.guidance=guidance;run.modelInputSha256=textSha256(buildModelInput(run));}
    runs.set(id, run); await persist(run);
    emit(run, 'phase', { label: valid.mode === 'demo' ? '演示准备' : '准备真实调查', detail: '输入已保存在本机。刷新网页不会丢失任务。' });
    const runner = valid.mode === 'demo' ? runDemo : liveRunner ? r => liveRunner(r, (type, data) => emit(r, type, data)) : runLive;
    setImmediate(() => runner(run).catch(error => end(run, 'error', redact(error.message))));
    return { id };
    } finally { creating = false; }
  }
  function cancel(run) {
    if (!ACTIVE.has(run.status)) return;
    const c = controls.get(run.id); if (c) { c.cancelled = true; c.abort?.abort(); if (c.threadId && c.turnId) c.rpc?.request('turn/interrupt', { threadId: c.threadId, turnId: c.turnId }, 3000).catch(() => {}); c.rpc?.close(); }
    end(run, 'cancelled');
  }
  async function jsonBody(req) {
    const chunks = []; let size = 0;
    for await (const chunk of req) { size += chunk.length; if (size > 15 * 1024 * 1024) throw Object.assign(new Error('上传内容超过限制'), { statusCode: 413 }); chunks.push(chunk); }
    try { return JSON.parse(Buffer.concat(chunks).toString('utf8')); } catch { throw new Error('请求 JSON 无效'); }
  }
  const server = http.createServer(async (req, res) => {
    const address = server.address(); const allowedHosts = [`127.0.0.1:${address.port}`, `localhost:${address.port}`];
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'no-referrer');
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; font-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'");
    const send = (code, data) => { res.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8' }); res.end(JSON.stringify(data)); };
    try {
      if (!allowedHosts.includes(req.headers.host)) return send(403, { error: '仅允许本机访问' });
      if (req.headers.origin && !allowedHosts.some(host => req.headers.origin === `http://${host}`)) return send(403, { error: '拒绝跨站请求' });
      if (req.method === 'POST' && (req.headers['x-geoagent-client'] !== 'web' || !req.headers['content-type']?.startsWith('application/json'))) return send(403, { error: '需要本机应用请求标识' });
      const url = new URL(req.url, 'http://localhost');
      if (req.method === 'GET' && url.pathname === '/api/status') return send(200, await probe());
      if (req.method === 'GET' && url.pathname === '/api/runs') return send(200, { runs: [...runs.values()].sort((a, b) => b.createdAt.localeCompare(a.createdAt)).map(r => { const p = publicRun(r); return { ...p, events: [] }; }) });
      if (req.method === 'POST' && url.pathname === '/api/runs') return send(201, await startRun(await jsonBody(req)));
      const match = /^\/api\/runs\/([a-f0-9-]{36})(?:\/(events|image|images\/([1-8])|cancel|report|evaluation))?$/.exec(url.pathname);
      if (match) {
        const run = runs.get(match[1]); if (!run) return send(404, { error: '调查不存在' });
        if(match[2]==='evaluation'){
          if(req.method==='POST'){
            if(ACTIVE.has(run.status))return send(409,{error:'请等待调查结束后再填写验收坐标，避免答案泄露'});
            const reference=normalizeReference((await jsonBody(req)).reference);
            await mkdir(referenceStore,{recursive:true});
            const temporary=path.join(referenceStore,`${run.id}.${randomUUID()}.tmp`);
            await writeFile(temporary,JSON.stringify(reference),{mode:0o600});
            await rename(temporary,path.join(referenceStore,`${run.id}.json`));
            references.set(run.id,reference);
          }else if(req.method!=='GET')return send(405,{error:'不支持的请求方法'});
          return send(200,caseMetrics(publicRun(run),references.get(run.id)||null));
        }
        if (req.method === 'POST' && match[2] === 'cancel') { cancel(run); return send(200, { status: run.status }); }
        if (req.method !== 'GET') return send(405, { error: '不支持的请求方法' });
        if (!match[2]) return send(200, publicRun(run));
        if (match[2] === 'report') { res.setHeader('Content-Disposition', `attachment; filename="geoagent-${run.id}.json"`); return send(200, publicRun(run)); }
        if (match[2] === 'image' || match[3]) {
          const file = run.imagePaths[Number(match[3] || 1) - 1];
          if (!file || !existsSync(file)) return send(404, {error:'图片不存在'});
          const bytes = await readFile(file);
          res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] });
          return res.end(bytes);
        }
        if (match[2] === 'events') {
          res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8', Connection: 'keep-alive', 'X-Accel-Buffering': 'no' });
          const after = Math.max(0, Number(req.headers['last-event-id'] || url.searchParams.get('after')) || 0);
          for (const e of run.events) if (e.seq > after) res.write(`id: ${e.seq}\ndata: ${JSON.stringify(e)}\n\n`);
          const group = listeners.get(run.id) || new Set(); group.add(res); listeners.set(run.id, group);
          const heartbeat = setInterval(() => res.write(': heartbeat\n\n'), 15000);
          req.on('close', () => { clearInterval(heartbeat); group.delete(res); }); return;
        }
        return send(404, { error: '资源不存在' });
      }
      if (req.method !== 'GET') return send(405, { error: '不支持的请求方法' });
      const files = { '/': 'index.html', '/index.html': 'index.html', '/app.js': 'app.js', '/styles.css': 'styles.css', '/results.css': 'results.css', '/favicon.svg': 'favicon.svg', '/world-land.geojson':'world-land.geojson', '/presentation.html': 'presentation.html', '/presentation.js': 'presentation.js', '/presentation.css': 'presentation.css', '/case-metrics.mjs':'case-metrics.mjs' };
      files['/presentation-police.css']='presentation-police.css';
      files['/run-display.mjs']='run-display.mjs';
      const file = files[url.pathname]; if (!file) return send(404, { error: '资源不存在' });
      const body = await readFile(path.join(HERE, 'public', file));
      res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] }); res.end(body);
    } catch (error) { if (!res.headersSent) send(error.statusCode || 400, { error: redact(error.message) }); else res.end(); }
  });
  server.requestTimeout = 30000;
  return { server, probe, runs, close: async () => { for (const run of runs.values()) cancel(run); for (const group of listeners.values()) for (const res of group) res.end(); await Promise.allSettled([...saves.values()]); await new Promise(resolve => server.close(resolve)); } };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const port = Number(process.env.PORT || 4318);
  const app = await createApp();
  app.server.on('error', error => { console.error(error.code === 'EADDRINUSE' ? `端口 ${port} 已占用。请设置 PORT 换一个本机端口。` : error.message); process.exitCode = 1; });
  app.server.listen(port, '127.0.0.1', () => console.log(`GeoAgent Workbench → http://127.0.0.1:${port}`));
  for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, async () => { await app.close(); process.exit(0); });
}
