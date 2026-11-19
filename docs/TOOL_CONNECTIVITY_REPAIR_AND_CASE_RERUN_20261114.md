# 寻境：工具连通性修复与公共道路照片重跑报告

日期：2026-11-14（北京时间）。本报告不包含 API Key。

## 一、结论

- 项目已在 `http://127.0.0.1:4318` 启动，后台服务独立运行。
- 网页正文的 Fake-IP DNS 拦截问题已找到并修复兼容路径；普通公开页面已真实读通。拒绝访问、登录、验证码和需要 JavaScript 的页面仍明确标记受限，未绕过网站限制。
- SerpAPI Google 搜索及 Google Maps 地点查询真实可用；不能把过去的空结果误认为密钥失效。仍可能发生网络/TLS 超时，已加入一次有界重试。
- 高德 Key 有效，但本机 v3 地理编码对柬埔寨和金边查询均返回 `30001`。新增 `serpapi_maps` 全球地点查询后端，已在本机启用，复用现有 SerpAPI 凭证，不需新申请 Key。
- 发现 Overpass 多端点/多轮重试会超出 MCP 单次调用时限，新增累计等待预算；公共服务拥堵本身尚未恢复。
- 最终离线回归：**Python 905 项通过，网页 Node 112 项通过**。这些测试不等于所有外部 API 已实测成功。
- 同图真实重跑完成：**7分7秒、13次调用、0次调用级报错**。但两次页面返回访问限制，不是13次都获得有效证据。结果仍只到国家候选，未复刻精确拍摄点。

结果页：<http://127.0.0.1:4318/?run=0f703791-02fe-42ff-96b5-2d54218e9988>

## 二、故障定位与改动

### 1. 网页正文：系统 DNS 返回了虚拟地址

实测 Smart 官网的系统 DNS 返回 `198.18.0.99`，商标历史站点返回 `198.18.0.100`；独立 HTTPS DNS 则分别返回真实公网地址。该地址段是非全球可达的测试地址，原有 SSRF 检查拒绝它是正确的。

这与代理/TUN Fake-IP 行为相符，但本次没有确认是哪一个客户端产生，也没有修改 Windows、VPN 或全局 DNS 设置。

实现方式：

1. 默认通用 URL 安全规则不变。
2. 只有开启 `WEB_PAGE_PUBLIC_DNS_FALLBACK=true`、输入为域名且系统解析全部落在 `198.18.0.0/15` 时，网页 HTTP 读取器才使用固定 Cloudflare HTTPS DNS。
3. 独立 DNS 的结果仍逐个检查公网属性；私网、回环、混合私网答案、IP 字面量不会得到这一例外。
4. 连接固定到验证后的 IP，同时保留原域名进行 TLS 证书校验及 SNI；避免“校验一次、再按被污染的域名连接”。
5. 每次 HTTP 重定向重新校验，不关闭 TLS 验证，也不白名单放行所有虚拟 IP。

真实验证：

| 页面 | 返回 | 能否用于核验 |
|---|---|---|
| Smart 2021 年可持续发展报告 About Us | 有标题及正文 | 可以，限已读取文字 |
| Wikipedia Smart Communications | 有标题及正文 | 可以，仍需核对来源质量 |
| 商标历史站点 logos.fandom.com | `restriction=denied` | 不可以，未绕过反自动化限制 |
| 重跑中 Smart 账号页 | `restriction=js_required` | 不可以，不能冒充已读 Logo |

当前 Python 环境未安装 Playwright，JS 渲染回退未配置；不将它描述为已修好。纯文字正文可读，也不意味着模型已经看到正文中的所有 Logo 图片。

依据：[Cloudflare DoH JSON](https://developers.cloudflare.com/1.1.1.1/encryption/dns-over-https/make-api-requests/dns-json/)、[IANA 特殊地址登记](https://www.iana.org/assignments/iana-ipv4-special-registry)。

### 2. SerpAPI：区分空结果、鉴权、额度和网络

独立真实检测取得：Google HTTP 200 / `Success`，9条普通检索结果；Google Maps HTTP 200 / `Success`，得到 Cambodia 地点代表点。账号检测时剩余143次搜索，属于检测时快照，不保证之后不变。

修复了顶层存在 `error` 就一律失败的问题：对于供应商明确的“没有搜索结果”且非 `status=Error` 的回执，返回正常空列表；未知错误仍失败。鉴权、额度和 HTTP 错误不盲目重试；仅传输异常最多重试一次，每次最长30秒。重试可能消耗供应商额度。

网页现在会显示“查询完成，但没有匹配结果”，不会把空列表当支持候选的证据。网站限制也显示具体 restriction，而不是笼统说已取得有效正文。

依据：[SerpAPI 错误与空结果说明](https://serpapi.com/api-status-and-error-codes)。

### 3. 高德：不是整枚 Key 失效

同一凭证、同一地理编码端点的真实对照：

| 查询 | 结果 |
|---|---|
| 北京市 | `status=1 / OK / 10000`，中国北京市 |
| 柬埔寨 | `status=0 / ENGINE_RESPONSE_DATA_ERROR / 30001` |
| Phnom Penh | 同上，`30001` |

这证明本次海外查询路径不可用，但不等于高德所有产品永远不支持海外。`30001` 是通用引擎响应错误，不能仅凭它进一步判定具体是覆盖、权限或查询粒度。错误提示现在保留 infocode，便于后续定位。

新增 `GEOCODE_PROVIDER=serpapi_maps`：

- 通过现有 SerpAPI `engine=google_maps` 查询全球地名/POI，处理单地点及多地点回执。
- 归一为 WGS84，返回名称、代表坐标、来源及地图查询链接；不是拍摄点核验。
- 当前仅支持正向地点查询。逆向坐标查地址会明确报告不支持，而非假装完成；需要逆编码时切换现有 Nominatim 或正式地理编码服务。
- 本机 `.env` 已设为此后端；模板默认仍为高德，其他电脑需自己选择后端。未新增/修改任何 API Key，未修改 Codex 全局配置。

独立验收取得的 Cambodia 代表点为 `12.565679, 104.990963`，仅是国家代表点，不是本题拍摄点。这是服务健康检查结果，不冒充照片重跑中的工具证据。

依据：[高德错误码](https://lbs.amap.com/api/webservice/guide/tools/info)、[SerpAPI Google Maps](https://serpapi.com/google-maps-api)。

### 4. 地图“能看到”分成三种能力

- 网页空间图：仍为本地 Natural Earth 示意图及候选点，不是 Google 街景或卫星实景。
- SerpAPI Google Maps：本次验证取得地点元数据、经纬度和地图链接，不是 Google 地图截图。
- `map_layer_query.load_layer`：Terrestris OSM 底图真实返回图片；补齐 MCP 图片内容转发后，模型可以收到1个真实图像块。图片必须已登记且处于本会话工作区，任意路径仍拒绝。没有把测试照片上传到地图供应商。

### 5. Overpass：累计重试超过上层时限

小范围柏林道路查询依次遇到公共实例繁忙、502、504和读超时。修复前整个调用耗时185.50秒，超过展示版单工具90秒时限。这是一个确实值得修复的运行控制问题。

新增单次查询累计60秒预算，覆盖端点切换、重试退避及每次 HTTP timeout。真实复测在61.56秒返回明确 `timeout`（含解析/异常处理附加开销），不再累计等待数分钟。不能宣称公共 Overpass 已恢复；稳定生产使用仍应考虑自建实例或受保障的数据服务。

### 6. Harness：必须为最终答案保留预算

第一轮修复后照片测试调用19次，17次完成、2次失败，但最终触发15分钟上限，未产生合格的最终结构化结果。保留为失败记录：

`ebc08c94-b028-4cc9-8316-0e2ffb2b07dc`

这说明除了外部工具问题，调查收敛控制本身也有问题。本次增加：

- 指令建议通常用8至12次调用完成调查，预留至少4分钟输出结论，避免商标历史等同义检索无限扩展。
- 第12次工具完成或8分钟时，通过 `turn/steer` 提醒收拢已有证据；不传入任何地点偏好或参考答案。
- 提醒最多发送一次；只有 App Server 接受后才显示“整理调查结论”。失败不伪报接受，结束时清理计时器。
- 20次调用与15分钟硬上限仍保留，原有模型和 xhigh 强度没有降级。

参考 OpenAI Docs 的 [App Server turn/steer 协议](https://learn.chatgpt.com/docs/app-server)。没有为了联网关闭整个 Agent 沙箱。

## 三、同图最终真实重跑

运行：`0f703791-02fe-42ff-96b5-2d54218e9988`。

- 模型：`gpt-6.1-sol`；强度：`xhigh`。
- 状态：`completed`；实际耗时427019毫秒，约7分7秒。
- 输入仅为原公共道路照片、本次问题、已授权的通用技能与八条待核验线索。本轮属于**线索辅助核验，不是无提示盲测**。
- 没有读取数据集答案、Stage、旧答案或验收坐标用于模型输入；八条假设也没有被强制当成事实。

| 操作 | 次数 | 返回情况 |
|---|---:|---|
| image_edit.zoom | 3 | 成功，提供真实局部像素 |
| web_search.keyword_search | 6 | 完成 |
| web_search.site_search | 1 | 完成 |
| web_page_read.open_result | 3 | 1处可读正文、1处js_required、1处denied |
| 合计 | 13 | 0次调用级报错，但受限页面不能算有效证据 |

最终结论：**柬埔寨为低置信优先候选，菲律宾和泰国仍保留；无法确定城市或道路。**

模型给出的 `12.6, 104.9` 是 `method=model_estimate` 的国家粗略代表点，精确 `coordinates=null`。本轮收敛后没有调用地理编码，不能将独立健康检查中的 Google Maps 坐标移花接木到本轮结果。两者都不是拍摄点。

改进的是工具可用性、错误可解释性及按时交付；**没有证据证明本题定位精度因此提高**。仍缺少可靠的招牌文字、实际 Logo 图像对照及街道实景空间对应。不能把“优先国家与参考国家相符”描述为案件地点已复刻。

## 四、额外工具抽查

独立抽查与本题证据隔离，输入为柏林公开坐标、北京公共地点及本地图像；未把抽查结果作为题目线索。

| 工具/操作 | 实测状态 | 注意事项 |
|---|---|---|
| media_metadata_read.file / exif | 通过 | EXIF/GPS缺失是数据缺失，不是定位证据 |
| image_edit.zoom | 通过 | 真实局部图像块返回模型 |
| image_measure.measure | 通过 | 像素面积，不是地面物理面积 |
| distance_bearing_calculator.distance / bearing | 通过 | WGS84测地计算 |
| solar_ephemeris.sun_position | 通过 | 需要已知坐标和日期时间 |
| shadow_analysis.shadow_model | 通过 | 不可据此逆推出未知拍摄日期/朝向 |
| poi_search.poi_search | 北京公共POI通过 | 本次不证明海外POI也适用高德 |
| map_layer_query.load_layer | 通过 | 真实底图+1个模型图像块 |
| streetview_query.open | 柏林范围有覆盖 | 返回google视点/会话；本次未测试capture画面 |
| weather_archive_query.weather | 通过 | 指定公开地点和历史日期 |
| osm_query.query | 未通过 | 公共服务拥堵，累计等待已限制 |
| administrative_registry.directory | 未通过 | HTTP401，账号未启用免费Web Services |

14个独立操作中12个返回成功，2个失败。另有搜索、正文和地理编码专项真实检测。其余工具只具备本次全量离线回归证据，**不宣称53个operation都进行了真实外部调用**。未主动调用可能把照片额外上传的OCR、反搜或外部视觉模型。

GeoNames需要账号持有人登录 <https://www.geonames.org/manageaccount>，启用 Free Web Services，再核对 `.env` 中的 `GEONAMES_USERNAME`。本次返回的是“账号未启用”，不是早期的“用户不存在”。不应反复更换API Key解决。文档：<https://www.geonames.org/export/web-services.html>。

## 五、高德替代方案与取舍

| 方案 | 申请/文档 | 本项目状态 | 建议 |
|---|---|---|---|
| SerpAPI Google Maps | <https://serpapi.com/google-maps-api> | 已实现并真实验证，复用现有Key | 演示期先用；代表点/POI查询，不是专用逆编码或街景截图 |
| 自建 Nominatim | <https://nominatim.org/release-docs/latest/admin/Installation/> | 原工程已有适配器，需配置自建端点 | 正/逆编码、OSM数据可控；需要部署维护，不是零运维 |
| OpenCage | <https://opencagedata.com/api>，注册入口见文档Quick Start | 仅调研，未申请、未接入、未实测 | 全球正/逆编码；需自己的Key和额度 |
| Google Geocoding API | <https://developers.google.com/maps/documentation/geocoding/overview> | 仅调研，未接入 | 正式地址/逆编码服务；需Google Cloud项目、启用服务和相应凭证/计费配置，SerpAPI Key不能直接代替 |
| Mapbox Geocoding | <https://docs.mapbox.com/api/search/geocoding/> | 仅调研，未接入 | 支持正/逆编码；需自身token，核对覆盖与存储条款 |

不建议把公共 Nominatim 自动接为无限制免费兜底。其政策要求应用级最多1请求/秒、身份标识、署名与缓存，并特别限制生成式平台的泛用接口接入。应优先自建或选择许可合适的托管服务：[政策](https://operations.osmfoundation.org/policies/nominatim/)。本次未擅自开通付费服务或购买额度。

## 六、测试、文件及已知限制

回归命令：

```powershell
.\.venv\Scripts\python.exe -m pytest tests web_demo/test/test_mcp_bridge.py -q -p no:cacheprovider --basetemp=tmp/pytest-final-network-20261114
node --test web_demo/test/*.test.mjs
.\.venv\Scripts\python.exe -m compileall -q tool tests web_demo/mcp_bridge.py scripts/diagnose_tool_services.py scripts/smoke_tool_runtime.py
```

结果：905 + 112项通过，compileall通过。Python有8条警告，主要是Pillow/rasterio弃用提示和卫星测试替身关闭时的告警，未将它们冒充生产故障，也未为消除告警改动无关算法。

新增回归覆盖空结果/真实错误区分、传输有界重试、HTTP错误不盲目重试、Fake-IP独立解析、私网/混合DNS拒绝、DoH私网答案拒绝、公网IP固定连接、TLS域名保留、地图结果归一化、逆编码不支持提示、地图像素返回、Overpass总预算及预算提醒幂等。

主要改动：

- `tool/_http_safety.py`、`tool/web_page_read/_read.py`
- `tool/web_search/_search.py`、`tool/geocode/_geocode.py`
- `tool/osm_query/_query.py`
- `web_demo/mcp_bridge.py`、`web_demo/server.mjs`、`web_demo/lib/codex.mjs`、`web_demo/lib/budget.mjs`
- 新增测试、诊断脚本及 `.env.example` 配置说明；本机 `.env` 仅新增两个非密钥开关。

保留了工作区原有 `requirements.txt`、`tool/mcp/session.py`、`tests/test_mcp_server.py` 等未提交改动，没有覆盖、回退或推送它们。

原始证据：

- `.cache/tool-service-diagnostics-20261114.json`：供应商接口和DNS对照。
- `.cache/tool-runtime-diagnostics-20261114.json`：真实Tool正文、全球地理编码和搜索。
- `.cache/tool-smoke-results-20261114.json`：独立工具抽查。
- `.cache/tool-smoke-overpass-after-20261114.json`：Overpass修复后复测。
- `.cache/geoagent-web-demo/0f703791-02fe-42ff-96b5-2d54218e9988/run.json`：最终真实运行。

Computer Use未获准访问Edge，未绕过权限；本次未完成手工浏览器截图验收。网页接口、持久化、SSE及结果映射由自动化回归验证，结果可通过上方本地链接自行查看。

后续优先级：启用GeoNames账号；为JS/公开Logo图像建立可审计的安全读取能力；保留一次地理编码预算，减少无谓同义检索；为Overpass准备稳定数据源。以上都不能替代实际城市、道路与场景空间对应证据。
