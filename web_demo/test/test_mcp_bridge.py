"""Local tests only; do not consume provider quotas."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("web_demo_bridge", ROOT / "web_demo/mcp_bridge.py")
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


def test_photo_uploading_tools_are_not_exposed():
    from tool.mcp.session import McpSession
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as directory:
        session = McpSession(workspace_dir=Path(directory))
        exposed = [s for s in session.list_specs() if s.tool not in bridge.BLOCKED]
        assert exposed
        assert all(s.tool not in bridge.BLOCKED for s in exposed)
        assert any(s.name == "image_measure__measure" for s in exposed)
        assert any(s.name == "distance_bearing_calculator__distance" for s in exposed)


def test_real_local_measurement_and_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "false")
    from PIL import Image
    from tool.mcp.session import McpSession
    image = tmp_path / "fixture.png"
    Image.new("RGB", (100, 50), (100, 140, 180)).save(image)
    session = McpSession(workspace_dir=tmp_path / "runtime", allowed_file_roots=[tmp_path], initial_images=[image])
    result = session.call("image_measure__measure", {"purpose": "验证本地像素面积", "image": "$current_image", "measurement": "area", "region": [0, 0, 100, 50]})
    assert result["ok"] is True
    assert result["result"]["value"] == 5000
    assert result["result"]["unit"] == "px^2"
    metadata = session.call("media_metadata_read__file", {"purpose": "验证图片尺寸", "file": "$current_image", "fields": ["width", "height", "format"]})
    assert metadata["ok"] is True


def test_package_excludes_secrets_and_history(tmp_path):
    import zipfile
    spec = importlib.util.spec_from_file_location("package_demo", ROOT / "web_demo/package_demo.py")
    pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    destination = tmp_path / "demo.zip"
    assert pack.package(destination) > 50
    with zipfile.ZipFile(destination) as archive:
        names = archive.namelist()
        assert "web_demo/server.mjs" in names
        assert "tool/mcp/server.py" in names
        assert "tool/geocode/mainland_admin_names.json" in names
        assert "web_demo/public/world-land.geojson" in names
        assert not any((".env" in n and n != ".env.example") or n.startswith("data/") or "auth.json" in n or "test-results/" in n or "__pycache__" in n for n in names)
        import re
        template = archive.read(".env.example").decode("utf-8")
        for line in template.splitlines():
            match = re.match(r"(?i)^\s*(?:export\s+)?(\w*(?:key|token|secret|password)\w*)\s*=(.*)$", line)
            if match:
                assert not match[2].strip()


def test_coordinate_items_have_an_explicit_numeric_shape(tmp_path):
    from tool.mcp.session import McpSession
    session = McpSession(workspace_dir=tmp_path)
    schemas = bridge.presentation_specs(session.specs)
    points = schemas["distance_bearing_calculator__distance"].input_schema["properties"]["points"]
    assert points["minItems"] == 2
    assert points["items"]["anyOf"][0]["items"] == {"type": "number"}
    result = session.call("distance_bearing_calculator__distance", {"purpose": "测试声明的对象坐标", "points": [{"lon": 0, "lat": 0}, {"lon": 0, "lat": 1}], "unit": "km"})
    assert result["ok"] is True
    assert abs(result["result"]["value"] - 110.57438855779878) < 0.0001


def test_image_region_schema_accepts_explicit_coordinate_space_in_both_servers(tmp_path):
    from jsonschema import Draft202012Validator
    from tool.mcp.session import McpSession

    session = McpSession(workspace_dir=tmp_path)
    workbench = bridge.presentation_specs(session.specs)
    box = {"x1": 0, "y1": 0, "x2": 1, "y2": 1}
    for operation in ("crop", "zoom", "enhance"):
        name = f"image_edit__{operation}"
        schema = session.specs[name].input_schema["properties"]["region"]
        assert workbench[name].input_schema["properties"]["region"] == schema
        validator = Draft202012Validator(schema)
        for space in ("pixels", "normalized", "auto"):
            validator.validate({**box, "coordinate_space": space})
        validator.validate(box)
        validator.validate([0, 0, 20, 30])
        validator.validate("registered_region")
        assert not validator.is_valid({**box, "coordinate_space": "unknown"})


def test_local_crop_returns_actual_pixels_to_model_but_not_arbitrary_files(tmp_path, monkeypatch):
    import base64
    import io
    from PIL import Image
    from tool.mcp.session import McpSession
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "false")
    image = tmp_path / "fixture.png"
    Image.new("RGB", (100, 80), (80, 130, 180)).save(image)
    session = McpSession(workspace_dir=tmp_path / "runtime", allowed_file_roots=[tmp_path], initial_images=[image])
    session.specs = bridge.presentation_specs(session.specs)
    schema = session.specs["image_edit__zoom"].input_schema["properties"]["region"]
    assert schema["anyOf"][0]["minItems"] == 4
    payload = session.call("image_edit__crop", {"purpose": "检查局部像素", "image": "input_0001", "region": [0, 0, 40, 30]})
    assert payload["ok"] is True
    blocks = bridge.local_image_content(session, "image_edit__crop", payload)
    assert len(blocks) == 1
    assert blocks[0].mime_type == "image/jpeg"
    with Image.open(io.BytesIO(base64.b64decode(blocks[0].data))) as crop:
        assert crop.size == (40, 30)
    assert bridge.local_image_content(session, "web_search__keyword_search", payload) == []
    assert bridge.local_image_content(session, "image_edit__crop", {"ok": False}) == []
    assert bridge.local_image_content(session, "image_edit__crop", {"ok": True, "result": {"image_id": str(image)}}) == []


def test_local_crop_refuses_registered_paths_outside_owned_workspace(tmp_path):
    from PIL import Image
    from tool.mcp.session import McpSession
    image = tmp_path / "outside.png"
    Image.new("RGB", (10, 10)).save(image)
    session = McpSession(workspace_dir=tmp_path / "runtime")
    session.ctx.image_store.register(image, image_id="img_1234")
    assert bridge.local_image_content(session, "image_edit__crop", {"ok": True, "result": {"image_id": "img_1234"}}) == []


def test_registered_map_layer_pixels_reach_model(tmp_path):
    from PIL import Image
    from tool.mcp.session import McpSession
    session = McpSession(workspace_dir=tmp_path / 'runtime')
    image = session.workspace_dir / 'map.png'
    Image.new('RGB', (20, 10), (100, 140, 180)).save(image)
    session.ctx.image_store.register(image, image_id='img_1234')
    payload = {'ok': True, 'result': {'layers': [{'image_id': 'img_1234'}]}}
    assert len(bridge.local_image_content(session, 'map_layer_query__load_layer', payload)) == 1
    assert bridge.local_image_content(session, 'web_search__keyword_search', payload) == []


def test_real_stdio_mcp_transports_crop_image_content(tmp_path):
    import asyncio
    import os
    import sys
    from PIL import Image
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    image = tmp_path / "fixture.png"
    Image.new("RGB", (60, 40), (80, 130, 180)).save(image)
    second = tmp_path / "other-view.png"
    Image.new("RGB", (120, 80), (180, 130, 80)).save(second)
    env = {**os.environ, "GEOAGENT_MCP_WORKSPACE": str(tmp_path / "runtime"), "GEOAGENT_MCP_FILE_ROOTS": str(tmp_path),
           "GEOAGENT_MCP_IMAGES": f"{image};{second}", "ALLOW_REAL_TOOL_API": "false", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    async def check():
        params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "web_demo/mcp_bridge.py")], env=env)
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as client:
                await client.initialize()
                result = await client.call_tool("image_edit__crop", {"purpose": "检查 stdio 返回图片", "image": "input_0001", "region": [0, 0, 30, 20]})
                assert result.is_error is not True
                assert [block.type for block in result.content] == ["text", "image"]
                assert result.content[1].mime_type == "image/jpeg"
                other = await client.call_tool("image_edit__crop", {"purpose": "检查第二视角", "image": "input_0002", "region": [60, 40, 110, 70]})
                assert other.is_error is not True
                assert [block.type for block in other.content] == ["text", "image"]
    asyncio.run(check())


def test_pixel_fingerprint_ignores_metadata_but_preserves_visible_pixels_and_alpha(tmp_path, capsys):
    import json
    from PIL import Image, PngImagePlugin
    plain, metadata, transparent = [tmp_path / name for name in ["plain.png", "metadata.png", "transparent.png"]]
    image = Image.new("RGB", (10, 8), (50, 80, 120))
    image.save(plain)
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", "Different metadata, identical image")
    image.convert("RGBA").save(metadata, pnginfo=info)
    rgba = image.convert("RGBA")
    rgba.putalpha(0)
    rgba.save(transparent)
    def digest(p):
        bridge.validate_image(str(p))
        result = json.loads(capsys.readouterr().out)
        assert result["valid"] is True
        return result["pixelSha256"]
    assert digest(plain) == digest(metadata)
    assert digest(plain) != digest(transparent)
