# Geoagent-data

从地理定位讲解视频蒸馏**单一 agent** ReAct 轨迹 JSONL（SFT）的数据工程流水线。

规格见 [SPEC.md](SPEC.md)（v3）。历史规格归档：`SPEC_legacy_v2.md`。

## 数据生成流程

1. **阶段1**：视频 → 带时间戳字幕  
2. **阶段1.5**：识别/拆分独立定位题并选择待定位图
3. **阶段2**：视频 + 字幕 → 自由 TAO（无统一 tool schema）
4. **阶段3**：tool 树归并 → 标准 JSONL（`geolocate_agent.jsonl`）
5. **阶段4**：生成置信度、问题分类和人工审核说明

真实 Tool Runtime Harness 是 Stage 3 后的可选重放/复核层，不属于数据蒸馏 Stage，也不会改写 Stage 2/3 Observation。

本地寻境工作台的启动、真实 Codex 流式运行、MCP 图片交付和迁移说明见 [web_demo/README.md](web_demo/README.md)。当前修复状态、未解决问题及下一轮20条分层试验边界见 [2026-11-19 工程发布清单](docs/ENGINEERING_STATUS_AND_DEVELOP_RELEASE_20261119.md)。

## 地点、街景和网页搜索

- `geocode.geocode` 自动选源时优先使用国家码和坐标范围。只给地名或地址时，工具用本地大陆省市名称（含拼音）判断，识别到大陆地区走高德，其余默认走 OpenCage。例如 `{"query":"Brandenburg Gate Berlin"}` 即可正查，同名地点可加 `country_code` 或 `area` 缩小范围。海外逆查可传 `{"query":{"lat":35.6812,"lon":139.7671},"direction":"reverse"}`，坐标为 WGS84。海外正查和逆查共用项目 `.env` 中的 `OPENCAGE_API_KEY`。 [OpenCage API 文档](https://opencagedata.com/api)
- `poi_search.poi_search` 的 `provider` 可选 `auto`（默认）、`amap`、`overpass`。自动模式按地区选源，中国大陆使用高德，海外使用 Overpass。按名称在已知范围内查东京塔可传 `{"query":"Tokyo Tower","bbox":[139.741,35.656,139.750,35.662]}`。查东京站附近咖啡馆可传 `{"center":[35.6812,139.7671],"radius_m":300,"categories":"cafe"}`。这两种 Overpass 查询都免密钥。只有名称时可加 `country_code`，工具用已配置的 OpenCage 定位，再查询附近的 OSM 兴趣点。
- `streetview_query.open` 的 `coordinates` 使用 WGS84 数组 `[经度, 纬度]`。中国大陆默认百度，其余默认 Google。用地名打开时可传 `{"area":"Tokyo Station","country_code":"JP"}`。排查时可用同一地点的已知坐标再调用一次，区分地名解析和附近全景覆盖。
- 从不同方向核验一个已知坐标的目标时，从已核实的周边道路坐标中选 2–3 处，分别调用 `streetview_query.open`。按返回的实际 `viewpoint` 去重，再用 `distance_bearing_calculator.bearing` 计算从该视点指向目标的 `azimuth_deg`。将这个角度作为 `heading`，连同对应的 `session` 传给 `streetview_query.capture`。收到实际图像后再核验目标是否可见。
- 默认 Google 全景查询遇到暂时性网络错误或上游 502/503/504 时，搜索半径不超过 150 米的 `open` 会在原调用时限内尝试网页覆盖瓦片。回执的 `diagnostics.stage=coverage_lookup` 表示从瓦片找到了可截图的视点。拍摄日期和道路连接需等常规元数据可用。瓦片回退失败时保留原始查询错误。
- 部署已配置 `MAPILLARY_ACCESS_TOKEN` 时，Google 无覆盖或查询、截图失败后，可用同一坐标和 `provider="mapillary"` 重新打开，再用新回执的 `session` 截图。Agent 可直接复用本轮已收到的同源、同全景、同视角画面。
- 网页搜索默认走 SerpAPI。要切换到 DeepSeek，在项目根目录的 `.env` 设置 `WEB_SEARCH_PROVIDER=deepseek` 和 `DEEPSEEK_API_KEY`。两种后端都提供标题、链接和摘要。
- `reverse_image_search` 默认通过 SerpAPI 使用 Google Lens。使用百度千帆相似图搜索时，在 `.env` 设置 `REVERSE_IMAGE_SEARCH_PROVIDER=baidu_qianfan` 和 `BAIDU_IMAGE_SEARCH_API_KEY`。整图和局部裁剪都使用部署选定的后端，百度接口每次最多返回 50 个候选。百度请求遇到 TLS 或传输连接中断会自动重连一次，两次共用 `BAIDU_IMAGE_SEARCH_TIMEOUT_SEC` 设置的预算，默认 30 秒。 [百度千帆相似图搜索](https://cloud.baidu.com/doc/qianfan-api/s/dmwbl4qzz)
- `poi_search__poi_search` 自动选到高德或显式指定 `amap` 时，同一页遇到暂时性网络或服务故障会在高德重试一次。两次都失败后，工具按原始位置和条件改查 Overpass。空结果正常返回。认证、配额或输入错误会直接报告。高德专有分类若无法映射到 OSM，工具会提示改用适用的类别或名称。
- 道路查询和使用 Overpass 的地点搜索整次超时后，MCP 会在 Overpass 自动补查一次，包括从高德切入的查询。首轮按整次调用计算 60 秒预算，第二轮最多另用 60 秒。客户端可将单次等待时间设为 130 秒。`result.applied.provider` 给出实际结果来源。发生切换时回执另列 `fallback_from`、`amap_attempt_count` 和 `fallback_error_code`。

上述工具访问线上服务时需要 `ALLOW_REAL_TOOL_API=true`。配置样例见 [.env.example](.env.example)。

部署后，用运行 MCP 的 Python 和该部署的配置执行街景验收。以下命令使用 Windows 项目的虚拟环境。`--include-mapillary` 会在已有令牌时加入 Mapillary，`--repeat` 可填 1–5。报告分别统计全景查询和实际交付的可解码图片。

```powershell
.\.venv\Scripts\python.exe scripts\validate_search_maps.py --streetview-only --include-mapillary --repeat 1
```

## 快速开始

```bash
# 依赖
uv pip install -r requirements.txt   # 或 python -m pip install -r requirements.txt

# 配置：复制 .env.example → .env，填入密钥；真实 Tool 需单独设置 ALLOW_REAL_TOOL_API=true

# 单阶段
python run_stage1.py --video data/raw_videos/DEMO.mp4
python run_stage2.py --video data/raw_videos/DEMO.mp4 --transcript data/transcripts/DEMO.json
python run_stage3.py --freeform data/intermediate/DEMO/stage2_freeform_tao.json

# 全链路
python run_one_video.py --video data/raw_videos/DEMO.mp4

# 可选：关闭/配置真实 API 后，重放 Stage 3 Canonical Tool 调用
python run_tool_harness.py --trajectory data/intermediate/DEMO/tasks/TASK/stage3_trajectory.json

# 批量（jobs.json 为数组，每项含 video_path 等）
python batch_run.py --jobs jobs.json
```

## Skill 蒸馏

`run_skill_distill.py` 支持阶段3/4产物目录、导出的单个 JSONL、JSONL 分片目录，
以及包含这些分片的数据集 ZIP。JSONL 在内存中还原为轨迹，ZIP 只读、不解压图片。

```bash
# 离线预检：解析消息、配对工具回执、按质量筛选，不调用模型
python run_skill_distill.py --input DATASET.zip --output data/output/skill_preflight --dry-run

# 正式蒸馏：使用已配置的模型，输出技能库、补丁和合并报告
python run_skill_distill.py --input DATASET.zip --output data/skill_bank --min-quality 0.85
```

默认只准入 `quality_score >= 0.85` 的记录。原阶段3目录仍使用同目录阶段4文件，
并排除 `decision=reject`；JSONL 使用记录自身的 `quality_score`，如附有任务级
`decision=reject` 也会排除。JSONL 未导出的详细审核信息无法还原，视频级 receipts
不作为任务级审核依据。`--allow-unscored` 仅放行缺少评分的记录，无效分数仍跳过。

目录中存在 `stage3_trajectory.json` 时优先读取它们；否则读取 JSONL。
JSONL 目录或 ZIP 中同时存在 `shards` 和合并文件时只读分片；空行和空分片跳过，
格式损坏、低分或重复 ID 的记录会记入跳过列表。预检报告为 `admission_report.json`。

## 测试

```bash
uv run pytest tests -q
```

禁止测试中调用真实付费 API。

## 产物

- 字幕：`data/transcripts/{id}.json`
- 中间件：`data/intermediate/{id}/stage{1,2,3}_*.json`
- 分片：`data/output/shards/{id}.jsonl`
- 合并：`data/output/geolocate_agent.jsonl`
- Tool 目录：`canonical_tool_catalog_v2.json`
- Tool 真实执行报告：`data/tool_runs/{safe_trajectory_id}_{id_hash}/harness_report.json`

Harness 的引用、恢复、安全和失败语义见 [docs/TOOL_RUNTIME_HARNESS.md](docs/TOOL_RUNTIME_HARNESS.md)，最终设计与实测结论见 [docs/TOOL_RUNTIME_HARNESS_FINAL_AUDIT_20260910.md](docs/TOOL_RUNTIME_HARNESS_FINAL_AUDIT_20260910.md)。

最新的 31 类 Tool API/凭证需求、官方申请入口和交接模板见 [docs/API_CREDENTIAL_APPLICATION_GUIDE_20260911.md](docs/API_CREDENTIAL_APPLICATION_GUIDE_20260911.md)。

三个本地地理后处理 Tool 的合同、问题修复和完整 Harness 链测试见 [docs/LOCAL_GEO_POSTPROCESS_TOOLS_REPORT_20260911.md](docs/LOCAL_GEO_POSTPROCESS_TOOLS_REPORT_20260911.md)。
