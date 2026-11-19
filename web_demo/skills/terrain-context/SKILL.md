---
name: terrain-context
description: 按需核验地形、视线、太阳与拍摄条件，避免无谓 API 调用。
---
# 环境约束核验
仅在地貌、山脊、太阳方向或拍摄时间确实能区分候选时使用 terrain_analysis、visibility_analysis、solar_ephemeris、shadow_analysis。调用前确认坐标、时间、观测高度及数据来源，不能为满足参数而猜造输入。使用已有 OpenTopography 等凭证由 MCP 后端自动注入，不读取或询问密钥内容。无配额或无凭证时记录限制，不反复调用。不把低分辨率 DEM 结果解释为建筑级精确视线。
