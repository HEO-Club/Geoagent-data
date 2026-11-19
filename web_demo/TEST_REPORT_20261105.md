# GeoAgent Workbench 展示版 · 测试与交接报告

> 历史版本报告。2026-11-06 已关闭正常应用的固定演示入口并接入完整回答流式同步，当前行为和实测结果请看 `TEST_REPORT_20261106.md`。

日期：2026-11-05（Asia/Shanghai）。状态：本机可运行、真实 Codex + MCP 链路已实测。所有本次源代码改动均在 `web_demo/` 下；没有提交或推送远程分支，没有覆盖此前已有的 `requirements.txt`、`tool/mcp/session.py`、`tests/test_mcp_server.py` 未提交修改。

## 交付内容

- 自主设计的中文网页：暖白／森林绿调查工作台、图片拖拽／粘贴／选择、文字输入、技能选择、工具时间线、示意地图、最终结论和证据页签。
- 真正的本机 Codex App Server 接入：复用本机登录、按账号选择默认可用模型、独立临时任务、图片输入、公开 commentary 实时输出。
- 真正的 GeoAgent MCP 适配：沿用原 catalog 与 executor，44 个隐私过滤后的 operation；3 个本地可信 workflow skill 全文按选择注入。
- SSE 同步、刷新恢复、断线重连／快照降级、运行历史、任务停止、报告下载。
- 固定演示回放模式：无模型／外部 API 费用，显著标注模拟，不能当作本次图片的定位答案。
- 源码迁移包及启动脚本；无前端 npm 运行依赖。

## 自动化结果

| 测试 | 结果 | 内容 |
|---|---:|---|
| Node 内置测试（含子测试） | 74/74 通过 | 请求、图片、脱敏、坐标、工具状态、原生 CLI 查找、HTTP、SSE、历史、取消、并发 |
| Python 新增及关键回归 | 104/104 通过 | 4 项新增适配／打包／本地工具测试 + 100 项已有 MCP/Harness/引用/图片/测地测试 |
| 浏览器主流程 | 8/8 通过 | 桌面、演示、刷新恢复、证据、报告下载、历史、授权、手机、真实图片链路 |
| 浏览器补充检查 | 4/4 通过 | 真实历史恢复、停止真实 Codex、取消状态刷新、手机地图满宽 |
| 源码包新目录启动 | 通过 | 222 个源文件解压至新目录；4 项静态资源、Codex 登录探测、44 项 MCP、完整演示均成功；未复制 `.env`，网络工具开关默认为 false |

浏览器测试为真实 Edge headless，不是仅检查 HTML。无页面 JavaScript 异常。主流程日志中的两个 `net::ERR_ABORTED` 是刷新／关闭已完成 SSE 连接造成的预期取消，非接口失败。测试文件和截图位于 `web_demo/test-results/`（已忽略，不进迁移 ZIP）。

执行命令：

```powershell
node --test web_demo/test/*.test.mjs
.\.venv\Scripts\python.exe -m pytest web_demo/test/test_mcp_bridge.py tests/test_mcp_server.py tests/test_tool_harness.py tests/test_runtime_references.py tests/test_distance_bearing_calculator.py tests/test_image_edit.py tests/test_image_measure.py tests/test_media_metadata_read.py -q
```

本次不是对全仓库每一个供应商做联网验收，也没有把这些集成自检当作地理定位准确率评测。真正联网推理使用了 Codex 账号额度；测试要求地理工具只做本地计算，没有购买或新增第三方付费 API。

## 两组真实成功案例

### A. 文字 → Codex → 本地测地 MCP → 结果

输入：从经度 0／纬度 0 到经度 0／纬度 1，要求距离千米和初始方位角，不联网。

- `distance_bearing_calculator__distance`：成功。
- `distance_bearing_calculator__bearing`：成功。
- 最终距离：`110.57438855779878 km`；真北初始方位角：`0°`。
- 运行 ID：`e58c4db4-ab56-4fa4-bda0-12dcd8175677`。

### B. 网页上传图片 → Codex 视觉输入 → 图片 MCP → 结果

使用仓库流程图做功能自检，不使用数据集答案或 Stage 指导。

- `media_metadata_read__file`：PNG，宽 1672、高 941。
- `media_metadata_read__exif`：无 GPS，不伪造拍摄地点。
- `image_measure__measure`：矩形 `[0,0,100,50]` 面积 `5000 px²`。
- 浏览器看到公开摘要、3 个工具的真实完成状态和最终结果，刷新后能继续恢复。
- 运行 ID：`c71ade9c-317c-4038-b82f-4592375338f1`。

上述本机记录可从页面“运行记录”查看。迁移包故意不包含这些运行记录和图片。

## 实测发现并修复的问题

1. **CLI override 服务名语法**：带引号的 dotted key 被当前 CLI 当成了另一服务名，启动报 invalid transport。改为验证名称后使用标准 key；不修改用户全局配置。
2. **新版 MCP 审批导致本地工具也被拒绝**：首次真实测地调用收到 `MCP tool call requires approval`。改为网页显式授权后，仅给本展示版过滤后的 GeoAgent server 设置审批策略；其他请求拒绝。
3. **坐标 schema 缺少数组元素形状**：模型把 points 生成了字符串数组，执行器无法解析。只在演示适配器补充数字坐标对／lon-lat 对象结构，不静默重写用户参数，不改原工具算法。补充后真实距离与方位计算均成功，并新增回归。
4. **并发创建竞态**：写入图片前的 await 可能让两次创建同时通过检查。加入创建预约锁，冲突请求返回 409；重复竞态检查通过。
5. **图片支持范围不一致**：前端曾标注 GIF/AVIF，后端只允许 PNG/JPEG/WebP。统一声明与校验，并增加字节签名、真实解码、体积和像素限制。
6. **手机地图卡片未撑满**：截图发现 flex 交叉轴继承了 start，修成 stretch。390px 视口下地图与列宽均为 310px，无横向溢出。

## 边界与未做事项

- 不是当前桌面聊天的镜像，不能读取或同步这里的隐藏上下文；是同一个 Codex 产品运行时的新任务。
- 只显示公开分析摘要，不展示内部思维链、推理事件或代码日志。
- 本次添加的 3 个 skill 是通用基础工作流，不冒充历史蒸馏技能。正式 `skill_bank.json` 导入可作为下一步。
- 图片会发给 Codex 的模型，不能称为完全离线；额外图像上传工具被过滤。
- 地图仅为示意，不代表精确地图边界或候选区域；坐标缺失时不会画虚假定位点。
- 单本机、单并发、非多租户；没有账号系统、云部署、账单上限或对恶意用户的完整隔离。
- 兼容实测是 Windows + Codex CLI `0.166.0-alpha.6` + Node 24.12。本机 Python 使用项目 `.venv`。其他电脑需自己的登录／依赖／供应商凭证；未在第二台物理电脑实测。

## 建议展示话术

“这是我们的 GeoAgent 地理调查工作台。用户提交图片和线索后，系统按所选工作流调用地理工具，实时呈现调查摘要和证据，最终输出地点及不确定性。当前推理运行时由 Codex 驱动，我们实现了产品界面、技能注入、工具衔接和可追溯的运行体验；演示回放与实时调查会明确区分。”

不要声称底层模型为自研，不要把固定演示结果当作真实定位。
