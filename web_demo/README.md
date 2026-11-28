# GeoAgent Workbench · 本地展示版

2026-11-19 发布状态：按用户最新要求，新任务固定 **gpt-6.1-sol + xhigh（Extra High）**，不静默换模型。已修复的工程缺陷与仍未解决的接口、动态网页及评测问题见 [发布问题清单](../docs/ENGINEERING_STATUS_AND_DEVELOP_RELEASE_20261119.md)。本次先发布已验证的改动；20条分层数据集联网试验尚未启动，不宣称已获得批量定位准确率。

2026-11-18 模型更新：新任务固定使用 **gpt-6.2-sol + xhigh（Extra High）**，依据本机 `model/list` 检查支持情况；缺失目标模型或强度时明确失败，不静默切回6.1。旧运行保留真实模型记录。沿用案例线索与地图核验协议，不向模型注入旧答案或参考坐标。

2026-11-14 连通性修复：新增 `GEOCODE_PROVIDER=serpapi_maps` 全球地点代表点查询（复用 SerpAPI Key，仅正向查询）；网页可选 `WEB_PAGE_PUBLIC_DNS_FALLBACK=true`，在 Fake-IP DNS 下独立解析并固定公网 IP，仍保留 TLS 和私网拦截。搜索空结果不再误报接口失败，网络最多重试一次；网站拒绝/JS限制如实展示。地图图层图片可安全返回模型。调查增加预算收敛提醒，Overpass新增累计等待预算。详细结果见 `docs/TOOL_CONNECTIVITY_REPAIR_AND_CASE_RERUN_20261114.md`；工具变通不等于照片已精确定位。

2026-11-12 展示微调：开场不再清点“收到／加载8条提示”。旧记录中的启动说明原文收纳至“关于与隐私 → 技术详情与本次用量”，原始事件、结果及导出不改写。新案例规则 v2 让首条进度直接描述可见对象和核验动作；v1 历史输入仍可按原版本重建。辅助线索功能仍生效，测试模式标签及报告继续如实保留来源。

2026-11-11 辅助线索更新：仅当当前街景原图像素指纹和用户指定的完整问题同时匹配时，自动加载八条已授权的外部待核验假设，记录为 `guidance.protocol=hint_assisted`。其他照片、不同问题不会加载，旧运行记录不修改。界面可取消“启用已保存的案例线索”，API 可设 `useCaseGuide:false`。同图同题但带辅助线索的运行不属于无提示盲测；公开正文自然描述观察和核验，不伪称线索全部自主发现。未加入参考城市或验收坐标。实际模型输入有 SHA-256 留档，原始提示、八条线索、来源属性均可追溯。详见 `GUIDED_STREET_RUN_20261111.md`。

2026-11-10/11 更新：协查街景展示改为大字号，并加入原始参考点、寻境候选点、两点距离／方位、可复核线索数及 token。新任务固定 **gpt-6.1-sol + xhigh（Extra High）**，能力检查不通过则报错，不自动降级；本版本不使用 GEOAGENT_MODEL 覆盖这一指定目标，未修改本机环境配置。旧任务保留历史模型与强度。允许返回单独的 `approximatePosition`，区域／城市代表点用低位小数和明确的“模型粗估”标识，不可升级为精确拍摄点。详见 `XUNJING_CASE_REVIEW_20261110.md`。

原始参考坐标通过展示页“设置原始参考点”在调查结束后填写。它保存在运行目录之外的同级 `geoagent-web-demo-references/`，只用于 `/api/runs/:id/evaluation` 事后比对，不进入 Agent prompt、工具参数、run.json 或原始模型报告。距离是球面大圆近似；参考坐标由用户提供、未经独立核验。没有人工基线时不生成提效率、成功率或成本降低百分比。

2026-11-07 更新：产品展示名为 **寻境**。新任务保留所选模型，但显式使用 **high**（先检查该模型是否支持，不静默换模型或降级）。记录实际墙钟耗时、定位层级和坐标核验状态。工作台中点击“展示视图”进入深蓝／青色 PPT 视图，也可切换横幅。它实时读取同一调查结果，不维护另一份预设答案。详见 `XUNJING_HIGH_CASE_REPORT_20261107.md`。

2026-11-06 更新：正常应用已改为**仅真实 Codex 运行**，不再提供固定演示入口。最终回答与进度都接入真实流式事件。详见 `TEST_REPORT_20261106.md`。

11-06 的历史版本曾使用 `medium`；11-07 已升级为 `high`，不继承桌面界面所选的强度。供应商、模型、推理强度与 token 记录收进“关于与隐私 → 技术详情与本次用量”。地图使用本地 Natural Earth 陆地数据；现在只有具体道路／地标层级、详细地址和实际工具来源齐备时，才考虑展示参考坐标。只有具备实景空间对应说明、高置信度及本轮来源记录的 `camera_point` 才标为有核验依据的拍摄点。地理编码参考点仍不等于拍摄点。

一张图片、一段线索 → Codex 自主选用技能与地理工具 → 实时进度 → 地点、证据与不确定性。

这是**真实 Codex 内核的独立网页客户端**，不是静态聊天假页面。网页不会连接或操纵已经打开的这段 Codex 聊天；每次真实调查通过本机 `codex app-server` 创建独立临时任务，复用本机账号登录。原聊天历史、数据集答案和 Stage 轨迹不会被主动传入。

## 现在就用

在项目根目录执行：

```powershell
.\web_demo\start.ps1
```

也可以双击 `web_demo/start.cmd`，或执行 `node web_demo/server.mjs`。浏览器打开 <http://127.0.0.1:4318>。

- **真实运行**：选技能、上传图片或填写问题、勾选本次授权，点击“开始调查”。
- **不降级造假**：Codex 未登录、服务失败或额度不足时明确报错，不会转为固定演示答案。固定回放代码仅供离线自动化测试显式注入使用，正常服务 API 拒绝 `mode=demo`。
- **真实连接凭据（非密钥）**：提交后显示模型名、本次 thread ID / turn ID 和图片附加状态；展示的是本应用实际创建的会话，不是桌面当前聊天的镜像。
- **完整回答流**：页面“Codex 回答”区域同步显示模型正在生成的最终回答正文，不是完成后再播放打字动画。
- 左侧时间线展示公开分析摘要与真实 MCP 的进行中／完成／失败状态。
- 右侧自动汇总地点、坐标、证据与限制；无需手动刷新。地图是本地示意图，不加载第三方瓦片。
- 历史、停止、断线自动恢复、刷新恢复、Markdown 报告导出均已实现。
- “实际耗时”包含启动、模型、工具和结果后处理；结束后冻结，刷新保持。不是模型净推理时间。中断的旧任务冻结在最后有记录的活动，不把离线时段计入。
- `positioning` 记录定位层级、详细地址、坐标状态、公开核验摘要与来源。来源 URL 必须曾出现在本轮成功工具 observation 中；存在来源不意味着系统已独立证明内容，仍需人工复核。旧记录没有精度元数据，不再直接展示其坐标。
- 图片只接受 PNG/JPEG/WebP，≤10 MiB，解码像素上限 2500 万。

## 设计

采用暖白纸感与森林绿的“地理调查工作台”：任务输入与调查时间线居左，空间示意与结论／证据居右。导航、运行历史、连接状态集中收纳。手机端纵向排列。

不是把内部思维链直接显示出来：后台忽略 `item/reasoning/*` 事件。公开 commentary 作为调查摘要；最终回答的 `item/agentMessage/delta` 则增量解析为正文，直接推送到“Codex 回答”区域。命令、代码执行输出、文件修改和原始工具数据不转发网页；结构化最终 JSON 不会直接显示。生成途中明确标记未完成，最终完整消息作为权威版本校正，并更新证据与结果卡。

```text
浏览器图片／问题／所选技能
    → 本机 Node 服务（127.0.0.1）
    → 本机 Codex App Server（使用该电脑自己的登录）
    → GeoAgent MCP 隐私适配器 → 原有 Tool Runtime
    → App Server 公开事件 → SSE → 网页实时更新
```

## skills 和工具到底怎样加载

1. 服务启动时读取 `web_demo/skills/*/SKILL.md`，网页列出名称和说明。
2. 本次勾选技能的**全文**会注入该次 Codex 的开发者指令，不只是显示标签。
3. MCP 则实时加载 `canonical_tool_catalog_v2.json`，提供真实工具名、说明和输入 schema，执行仍走原有 `tool.execute`。
4. 新增 `SKILL.md` 后重启网页服务即可生效。仅安装自己信任的技能文件。

本次新增了三个通用工作流：视觉线索、地理交叉核验、地形／环境约束。它们是展示用的可信基础流程，**不是声称已经接入了全部蒸馏技能库**。现有 `pipeline/skill_distill` 产物是 `skill_bank.json`；审计未找到正式生产技能库，故没有把 pytest 合成样本冒充正式技能。后续可另做该格式的选择／导入适配。

本机原 MCP 有 53 个 operation；本展示版暴露 44 个。出于照片隐私，暂不开放 `reverse_image_search`、`ocr_read`、`llm_query`、`image_compare`、`satellite_imagery_compare`。Codex 仍可直接观察图片，其他服务仅用于公开地点与文字检索。工具可见不代表供应商凭证和额度都可用，失败会如实显示。

## 换另一台电脑

使用最新 `GeoAgent-Workbench-brand-map-20261106.zip`，或复制项目源代码。**不要复制本机 `.env`、`.codex`、`auth.json`、`.venv`、运行缓存或用户图片。**

1. 安装 Node.js 20+、Python 3.11+；本机测试使用 Node 24.12、项目 Python 环境。
2. 安装或更新 Codex CLI，执行 `codex --version`、`codex login`、`codex login status`。已安装桌面版且 CLI 可调用的电脑可直接复用登录。
3. 在解压根目录建立依赖环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

4. 仅需使用本地工具时不必配置第三方 API。要做公开网络检索，将根目录 `.env.example` 复制为 `.env`，填写**该电脑拥有者自己的凭证**，按需要设置 `ALLOW_REAL_TOOL_API=true`。免费／收费额度取决于各供应商配置，本网页不限制其账单金额。
5. 双击 `web_demo/start.cmd`，打开 <http://127.0.0.1:4318>。右上角检查 Codex 登录、Python 和 MCP 状态；上传图片／文字并授权后直接发送。

Node 前端服务没有 npm 运行依赖，无需 `npm install` 或前端构建。支持相对项目路径、Windows 空格路径；自动寻找项目 `.venv`、PATH 中的 CLI、Windows 桌面 CLI 与 npm 安装包内的原生可执行文件。

可选进程环境变量（不修改 Codex 全局配置）：

| 变量 | 用途 |
|---|---|
| `PORT` | 端口，默认 4318；仍只绑定 127.0.0.1 |
| `GEOAGENT_CODEX_BIN` | Codex 原生可执行文件的绝对路径 |
| `GEOAGENT_PYTHON` | 已安装项目依赖的 Python 绝对路径 |
| `GEOAGENT_MODEL` | 指定当前账号有权限的模型；默认从 `model/list` 选默认模型 |
| `GEOAGENT_WEB_DATA` | 本机运行文件存储目录 |

例如：

```powershell
$env:GEOAGENT_PYTHON = 'D:\YourProject\.venv\Scripts\python.exe'
$env:GEOAGENT_CODEX_BIN = 'C:\YourPath\codex.exe'
.\web_demo\start.ps1 -Port 4319
```

App Server 是演进中的接口。本次实测 CLI 为 `0.166.0-alpha.6`；未承诺任意旧版 CLI 或所有平台完全兼容。迁移时先检查登录／状态，遇审批配置或协议不兼容应更新 CLI，而不是修改自己的全局凭证。

### 启用动态网页读取

`web_page_read` 默认优先读取静态正文，动态渲染默认关闭。需要读取 JavaScript 加载的正文或获取页面截图时，在项目的 Python 环境安装 Playwright。

```powershell
.\.venv\Scripts\python.exe -m pip install playwright
```

若部署机已安装 Google Chrome，可在仓库根目录的 `.env` 加入下列配置并启动新调查。已安装 Microsoft Edge 的机器将 `chrome` 改为 `msedge`。

```dotenv
ALLOW_REAL_TOOL_API=true
WEB_PAGE_READ_JS_ENGINE=playwright
WEB_PAGE_READ_BROWSER_CHANNEL=chrome
```

若使用 Playwright 管理的 Chromium，省略 `WEB_PAGE_READ_BROWSER_CHANNEL`，并在同一个 Python 环境执行 `.\.venv\Scripts\python.exe -m playwright install chromium`。

读取器在等待正文后仍遇到空壳页面时会返回 `js_required`。诊断中的 `rendered_content_missing` 表示浏览器已渲染但未取到足够正文，`playwright_not_installed` 或 `browser_unavailable` 表示需要检查该部署的 Python 依赖或浏览器。页面出现登录、验证码或付费墙时，读取器保留相应限制。

### 原页读不到时核实线索

原页回执含 `diagnostics.next_action=try_alternate_html` 时，agent 可以从已有搜索结果中选一篇来自独立来源、涉及同一线索的网页。再次调用 `web_page_read.open_result`，用 `result_id` 指定备选页面，用 `fallback_for` 传回原页的 `diagnostics.read_ref`。每个引用最多补读一次。

`body_status=delivered` 表示工具已交付正文。核实线索时，引用实际读到的页面和支持该线索的段落。若只拿到搜索摘要，标注“仅搜索摘要，正文未核实”。

## 数据与权限

- 真实模式会把图片和问题发送给 Codex 所用模型，**不是完全离线推理**。网页提交前要求授权。
- 只监听 loopback，校验 Host／Origin／POST 标识，不启用 CORS；不支持局域网或公网部署。
- 每次创建独立任务；关闭 shell、其他 MCP、额外插件等能力，仅预授权本展示版过滤后的 GeoAgent 服务。未知授权请求拒绝。
- 这不是针对恶意本机用户或任意提示注入的完整操作系统隔离环境，不应部署为多租户 SaaS。
- 浏览器不接收后端凭证；公开输出进行最佳努力脱敏，不转发原始 observation。不要在输入框粘贴密钥。
- 输入图片、问题、公开事件和结果保存在 `.cache/geoagent-web-demo/<run-id>/`。Codex task 使用 ephemeral，但这不等于上游模型服务零留存。
- 刷新网页不停止任务；停止按钮只中断本应用创建的后台进程，不关闭桌面 Codex。
- 重启本地服务会将未完成任务标为中断，不假装自动续算。新任务预算 20 次工具调用，调查时限 15 分钟，单并发。
- 要清理历史，请先停止服务，备份后只删除指定 run-id 的目录；没有自动清理或自动删除原始数据。

## 测试与交接

### 按题复核地理答案

运行结束后，用本机导出的 `run.json` 和参考标签制作清单。每行对应一个定位目标。同一地点的多角度照片共用一行；一题含多个独立地点时为每个目标提供单独的运行记录。将抽样范围内未运行的目标也写入清单并省略 `runFile`，才能统计覆盖率。

```json
{
  "cases": [
    {
      "id": "case-01",
      "imageCount": 2,
      "runFile": "runs/case-01/run.json",
      "reference": {
        "administrativeArea": {"country": "JP", "city": ["东京", "Tokyo"]},
        "sourceVideo": "BV1CDtizwEhE"
      }
    },
    {"id": "case-02", "imageCount": 1, "reference": {"administrativeArea": {"country": "CN"}}}
  ]
}
```

```powershell
node web_demo/evaluate-case.mjs --manifest=cases.json --out=evaluation.json
```

`runFile` 相对于清单文件。可用 `imageHashes` 指定期望的有序 SHA-256 数组。参考标签仅在事后评分进程读取。国家可以用两位地区代码，省级行政区、城市、区县分别用 `region`、`city`、`district`。已核对的别名可以写成数组。缺标签与旧记录缺结构化预测均单独统计，已标注上级行政区不符时下级不得分。比较拍摄点时在参考标签中提供 `precision: "camera_point"`、`lat` 和 `lon`；区域代表点或标记 `needs_review` 的坐标不参与拍摄点误差统计。

`coverage` 分单图、多图统计已列入、完成、未运行及失败的目标，各层级另列有标签、可评分及匹配数。`screenedSubset` 仅统计无内置案例提示、搜索回执和源 BV 标识齐全、且未检出已知来源或待审视频链接的记录。逐题 `audit` 保存实际检索中的 BV 标识和视频域名。短链、转载、无标识的答案文本需要人工复核。多源题可用 `sourceVideos` 列出各个来源，未知来源填 null。

```powershell
node --test web_demo/test/*.test.mjs
.\.venv\Scripts\python.exe -m pytest web_demo/test/test_mcp_bridge.py -q
```

可选 UI 自动化：安装 Playwright 后 `node web_demo/ui-smoke.mjs`；加 `--live` 会使用当前 Codex 额度，把仓库的流程图作为图片输入做本地 MCP 集成自检。默认浏览器为 Edge，可通过 `GEOAGENT_BROWSER_CHANNEL` 改为 `chrome`。没有安装 Playwright 不影响应用使用。

完整实测、截图和已知限制见 `TEST_REPORT_20261106.md`（`20261105` 为历史版本报告）。打包脚本只纳入源代码和 `.env.example` 模板，拒绝覆盖已有 ZIP：

```powershell
python web_demo/package_demo.py --out handoff/GeoAgent-Workbench-source-20261106.zip
```

接入依据：[Codex App Server 官方文档](https://developers.openai.com/codex/app-server/)、[MCP 配置参考](https://developers.openai.com/codex/config-reference/)。实际协议字段也通过本机 CLI 生成的 JSON Schema 校验。
