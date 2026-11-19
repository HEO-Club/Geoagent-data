"""Presentation adapter: reuse the real MCP session; never expose env values.

The frontend does not receive tool arguments, raw observations, or credentials.
Photo-uploading providers are intentionally absent from this demo's tool list.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from dataclasses import replace
from copy import deepcopy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Conservative: tools that may send the user's photo to another model/provider.
BLOCKED = {"reverse_image_search", "ocr_read", "llm_query", "image_compare", "satellite_imagery_compare"}


def presentation_specs(specs):
    """Clarify a previously untyped coordinate array without rewriting user inputs."""
    exposed = {}
    for name, spec in specs.items():
        if spec.tool in BLOCKED:
            continue
        if spec.tool == 'geocode' and os.environ.get('GEOCODE_PROVIDER') == 'serpapi_maps':
            spec = replace(spec, description=spec.description + '\n本机实际后端为 SerpAPI Google Maps，支持全球地名/POI查询并返回WGS84地点代表点和地图链接；不支持逆地理编码，不提供街景画面，不能把代表点当拍摄点。')
        if name == 'map_layer_query__load_layer':
            schema = deepcopy(spec.input_schema)
            schema['properties']['area']['description'] += ' 推荐明确传 {"bbox":[west,south,east,north]}（经度在前）；或 {"lat":数值,"lon":数值,"radius_m":数值}。查看街道请用有依据的候选附近约300至1000米范围，不要用全国底图核验街道。'
            spec = replace(spec, input_schema=schema)
        if spec.tool == "image_edit" and "region" in spec.input_schema.get("properties", {}):
            schema = deepcopy(spec.input_schema)
            region = schema["properties"]["region"]
            region["anyOf"] = [
                {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                {"type": "object", "properties": {key: {"type": "number"} for key in ["x1", "y1", "x2", "y2"]}, "required": ["x1", "y1", "x2", "y2"], "additionalProperties": False},
                {"type": "string", "description": "仅限已登记区域名，不得使用画面描述或坐标字符串"},
            ]
            region["description"] += " 优先直接传数值数组 [x1,y1,x2,y2]，不要使用 left/top/width/height 等自创字段。"
            spec = replace(spec, input_schema=schema)
        if name == "distance_bearing_calculator__distance":
            schema = deepcopy(spec.input_schema)
            points = schema["properties"]["points"]
            points["description"] += " 坐标数组必须为 [[lon,lat],[lon,lat]]，不是字符串数组；推荐使用 {lon:数值,lat:数值} 对象以避免经纬度顺序歧义。"
            points["items"] = {"anyOf": [
                {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                {"type": "object", "properties": {"lon": {"type": "number"}, "lat": {"type": "number"}}, "required": ["lon", "lat"], "additionalProperties": False},
            ]}
            points["minItems"] = 2
            spec = replace(spec, input_schema=schema)
        exposed[name] = spec
    return exposed


def validate_image(path: str) -> None:
    from PIL import Image
    import warnings
    Image.MAX_IMAGE_PIXELS = 25_000_000
    warnings.simplefilter("error", Image.DecompressionBombWarning)
    with Image.open(path) as image:
        if image.format not in {"PNG", "JPEG", "WEBP"}:
            raise ValueError("unsupported image format")
        image.verify()
    import hashlib
    from PIL import ImageOps
    with Image.open(path) as opened:
        canonical = ImageOps.exif_transpose(opened).convert("RGBA")
        prefix = f"{canonical.width}x{canonical.height}:RGBA:".encode()
        pixel_sha256 = hashlib.sha256(prefix + canonical.tobytes()).hexdigest()
    print(json.dumps({"valid": True, "pixelSha256": pixel_sha256}))


def probe() -> None:
    import tomllib
    from dotenv import dotenv_values
    from tool.mcp.catalog import specs_from_forest
    from pipeline.stage3_normalize_format.trees import load_forest
    config_path = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "config.toml"
    config = tomllib.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    values = {**dotenv_values(ROOT / ".env"), **os.environ}
    specs = specs_from_forest(load_forest(ROOT / "canonical_tool_catalog_v2.json"))
    allowed = [spec for spec in specs if spec.tool not in BLOCKED]
    print(json.dumps({"available": True, "toolCount": len(allowed), "blockedTools": sorted(BLOCKED),
                      "existingMcpNames": list(config.get("mcp_servers", {})),
                      "realToolApi": str(values.get("ALLOW_REAL_TOOL_API", "false")).lower() in {"true", "1", "yes", "on"}}, ensure_ascii=False))


def serve() -> None:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    from tool.mcp.session import McpSession
    from mcp.server.stdio import stdio_server
    import asyncio
    session = McpSession.from_env()
    session.specs = presentation_specs(session.specs)
    # Check the policy again at the dispatcher, not only in advertised tools.
    from tool import execute
    from tool.contract import Observation

    def dispatch(tool, operation, **kwargs):
        if tool in BLOCKED:
            return Observation(ok=False, error="该演示禁止向额外服务上传测试图片", error_code="demo_privacy_policy")
        return execute(tool, operation, **kwargs)

    session.dispatcher = dispatch
    async def run():
        app = create_presentation_server(session)
        async with stdio_server() as (read_stream, write_stream):
            await app.run(read_stream, write_stream, app.create_initialization_options())
    asyncio.run(run())


def local_image_content(session, name, payload):
    from tool.mcp.media import local_image_content as encode
    return encode(session, name, payload)


def create_presentation_server(session):
    import asyncio
    from mcp.server.lowlevel.server import Server
    from mcp.types import Tool, ListToolsResult, CallToolResult, TextContent
    from tool.mcp.media import call_with_images
    tool_lock = asyncio.Lock()

    async def list_tools(_ctx, _params):
        return ListToolsResult(tools=[Tool(name=s.name, description=s.description, input_schema=s.input_schema) for s in session.list_specs()])

    async def call_tool(_ctx, params):
        arguments = params.arguments if isinstance(params.arguments, dict) else {}
        async with tool_lock:
            payload, images = await asyncio.to_thread(call_with_images, session, params.name, arguments)
        return CallToolResult(content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False)), *images])

    return Server("geoagent-presentation", on_list_tools=list_tools, on_call_tool=call_tool)


def geocode_result() -> None:
    """One public place-name lookup; credentials stay in the existing backend."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    from tool import execute
    from tool.mcp.session import observation_payload
    body = json.load(sys.stdin)
    query = body.get("query")
    if not isinstance(query, str) or not query.strip() or len(query) > 600:
        raise ValueError("invalid map query")
    result = execute("geocode", "geocode", purpose="将本次定位结论转换为地图参考点，不能当作精确拍摄点", inputs={"query": query.strip(), "direction": "forward", "top_k": 5})
    print(json.dumps(observation_payload(result), ensure_ascii=False))


if __name__ == "__main__":
    if "--probe" in sys.argv:
        probe()
    elif "--geocode-result" in sys.argv:
        geocode_result()
    elif "--validate-image" in sys.argv:
        validate_image(sys.argv[sys.argv.index("--validate-image") + 1])
    else:
        serve()
