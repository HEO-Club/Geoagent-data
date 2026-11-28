"""map_layer_query 执行器测试；禁止真实付费 API。"""

from __future__ import annotations

import base64
import importlib
import json
import ssl
import time
import urllib.error
from http.client import IncompleteRead

import pytest
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from PIL import Image

from tool import execute
from tool._call_control import CallControl, current_call
from tool.contract import Observation, RuntimeContext
from tool.map_layer_query import _layers as layers_mod
from tool.map_layer_query._layers import LayerInputError, LayerRequest
from tool.mcp.media import call_with_images
from tool.mcp.session import McpSession


class FakeMapLayerProvider:
    """测试替身：记录请求并返回图片/矢量图层。"""

    name = "fake"
    crs = "EPSG:4326"

    def __init__(
        self,
        payload: dict[str, Any] | None = None,
        *,
        supported: frozenset[str] | None = None,
        include_vector: bool = False,
        extra_features: int = 0,
    ) -> None:
        self.payload = payload
        self.supported = supported or frozenset(
            {"hydrology", "terrain", "administrative", "roads"}
        )
        self.include_vector = include_vector
        self.extra_features = extra_features
        self.calls: list[LayerRequest] = []

    def load(self, request: LayerRequest) -> dict[str, Any]:
        self.calls.append(request)
        for name in request.layers:
            if name not in self.supported:
                raise LayerInputError(f"不支持图层: {name}", "unsupported_layer")
        if self.payload is not None:
            return self.payload
        return _sample_payload(
            request,
            include_vector=self.include_vector,
            extra_features=self.extra_features,
        )


def _png_bytes(color: tuple[int, int, int] = (0, 90, 160)) -> bytes:
    image = Image.new("RGB", (8, 8), color=color)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _sample_payload(
    request: LayerRequest,
    *,
    include_vector: bool,
    extra_features: int,
) -> dict[str, Any]:
    bbox = request.bbox
    bbox_obj = (
        {
            "west": bbox.west,
            "south": bbox.south,
            "east": bbox.east,
            "north": bbox.north,
            "crs": request.crs,
        }
        if bbox is not None
        else {"west": 113.5, "south": 34.7, "east": 113.8, "north": 34.9, "crs": request.crs}
    )
    layers: list[dict[str, Any]] = []
    for name in request.layers:
        layers.append(
            {
                "name": name,
                "provider_layer": f"workspace:{name}",
                "representation": "image",
                "image_png": _png_bytes(),
                "data_date": request.time_range,
                "crs": request.crs,
                "confirmed_location": "MUST NOT LEAK",
                "raw_content": "FULL WMS XML MUST NOT LEAK",
            }
        )
        if include_vector:
            features = [
                {
                    "type": "Feature",
                    "properties": {
                        "name": f"river_{index}",
                        "confirmed_location": "MUST NOT LEAK",
                    },
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[113.5, 34.8], [113.7, 34.85]],
                    },
                }
                for index in range(max(1, extra_features))
            ]
            layers.append(
                {
                    "name": name,
                    "provider_layer": f"workspace:{name}",
                    "representation": "vector",
                    "features": {
                        "type": "FeatureCollection",
                        "features": features,
                        "raw_content": "FULL WFS XML MUST NOT LEAK",
                    },
                    "crs": request.crs,
                }
            )
    return {
        "layers": layers,
        "bbox": bbox_obj,
        "crs": request.crs,
        "wms_version": "1.3.0",
        "layer_mapping": {name: f"workspace:{name}" for name in request.layers},
        "width": request.width,
        "height": request.height,
        "time": request.time_range,
    }


def _nested_keys(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        found.update(value)
        for item in value.values():
            found.update(_nested_keys(item))
    elif isinstance(value, list):
        for item in value:
            found.update(_nested_keys(item))
    return found


def _load(
    *,
    inputs: dict[str, Any] | None = None,
    provider: FakeMapLayerProvider | None = None,
    ctx: RuntimeContext | None = None,
) -> Observation:
    payload: dict[str, Any] = {
        "area": {"bbox": [113.5, 34.7, 113.8, 34.9]},
        "layers": ["hydrology"],
    }
    if inputs:
        payload.update(inputs)
    runtime = ctx
    engine = provider if provider is not None else FakeMapLayerProvider()
    if runtime is None:
        runtime = RuntimeContext(extras={"map_layer_query_provider": engine})
    elif provider is not None:
        runtime.extras["map_layer_query_provider"] = engine
    return execute(
        "map_layer_query",
        "load_layer",
        purpose="加载图层",
        inputs=payload,
        ctx=runtime,
    )


class _FakeHttpResponse:
    def __init__(self, payload: bytes) -> None:
        self._body = payload

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_missing_area_is_missing_input() -> None:
    observation = _load(inputs={"area": None})
    assert observation.ok is False
    assert observation.error_code == "missing_input"


def test_missing_layers_is_missing_input() -> None:
    observation = _load(inputs={"layers": None})
    assert observation.ok is False
    assert observation.error_code == "missing_input"


def test_empty_inputs_are_missing_input() -> None:
    observation = execute(
        "map_layer_query",
        "load_layer",
        purpose="scaffold",
        inputs={},
    )
    assert observation.ok is False
    assert observation.error_code == "missing_input"


def test_hydrology_image_is_not_usable_for_gis() -> None:
    provider = FakeMapLayerProvider()
    observation = _load(provider=provider)
    assert observation.ok is True
    assert observation.result is not None
    assert provider.calls and provider.calls[0].layers == ("hydrology",)
    layer = observation.result["layers"][0]
    assert layer["result_id"] == "layer_1"
    assert layer["name"] == "hydrology"
    assert layer["representation"] == "image"
    assert layer["usable_for_gis"] is False
    assert layer["image_id"]
    assert observation.result["bbox"]["west"] == 113.5
    assert observation.result["bbox"]["crs"] == "EPSG:4326"
    assert "image_ids" in observation.artifacts
    keys = _nested_keys(observation.result)
    assert "confirmed_location" not in keys
    assert "raw_content" not in keys


def test_wfs_vector_is_usable_for_gis_and_truncated(monkeypatch: Any) -> None:
    monkeypatch.setenv("MAP_LAYER_MAX_FEATURES", "2")
    provider = FakeMapLayerProvider(include_vector=True, extra_features=5)
    observation = _load(provider=provider)
    assert observation.ok is True
    assert observation.result is not None
    layers = observation.result["layers"]
    assert layers[0]["representation"] == "image"
    assert layers[0]["usable_for_gis"] is False
    vector = layers[1]
    assert vector["representation"] == "vector"
    assert vector["usable_for_gis"] is True
    assert vector["feature_count"] == 2
    assert len(vector["features"]["features"]) == 2
    keys = _nested_keys(observation.result)
    assert "confirmed_location" not in keys
    assert "raw_content" not in keys


def test_place_name_is_geocoded_before_wms(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_geocode(*, purpose: str, inputs: dict[str, Any], ctx: object = None) -> Observation:
        del purpose, ctx
        assert inputs["query"] == "郑州附近黄河沿线"
        return Observation(
            ok=True,
            result={
                "results": [
                    {
                        "location": {"lat": 34.8, "lon": 113.6, "crs": "EPSG:4326"},
                        "bbox": [113.5, 34.7, 113.8, 34.9],
                    }
                ],
                "applied": {"provider": "amap"},
            },
        )

    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", fake_geocode)
    provider = FakeMapLayerProvider()
    observation = _load(
        inputs={"area": "郑州附近黄河沿线", "layers": ["hydrology"]},
        provider=provider,
    )
    assert observation.ok is True
    assert provider.calls
    assert provider.calls[0].bbox is not None
    assert provider.calls[0].bbox.west == 113.5
    assert provider.calls[0].bbox.north == 34.9
    assert observation.result is not None
    assert observation.result["applied"]["area"]["geocode_query"] == "郑州附近黄河沿线"


def test_place_name_without_geocode_backend_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_geocode(*, purpose: str, inputs: dict[str, Any], ctx: object = None) -> Observation:
        del purpose, inputs, ctx
        return Observation(ok=False, result=None, error="未配置地理编码", error_code="engine_unavailable")

    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", fake_geocode)
    observation = _load(inputs={"area": "郑州附近黄河沿线", "layers": ["hydrology"]})
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"


def test_historical_map_without_layer_is_unsupported() -> None:
    observation = _load(inputs={"layers": ["historical_map"]})
    assert observation.ok is False
    assert observation.error_code == "unsupported_layer"


def test_undeclared_or_unknown_provider_is_rejected() -> None:
    observation = _load(inputs={"provider": "xyz"})
    assert observation.ok is False
    assert observation.error_code == "unsupported_provider"


def test_allow_real_api_false_without_provider_is_unavailable() -> None:
    observation = execute(
        "map_layer_query",
        "load_layer",
        purpose="闸门",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}, "layers": ["hydrology"]},
        ctx=RuntimeContext(),
    )
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"
    assert observation.error is not None
    assert "ALLOW_REAL_TOOL_API" in observation.error


def test_allow_real_api_true_missing_endpoint_is_unavailable(monkeypatch: Any) -> None:
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("MAP_LAYER_PROVIDER", "wms")
    monkeypatch.setenv("MAP_LAYER_WMS_ENDPOINT", "")
    observation = execute(
        "map_layer_query",
        "load_layer",
        purpose="缺端点",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}, "layers": ["hydrology"]},
        ctx=RuntimeContext(),
    )
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"
    assert observation.error is not None
    assert "MAP_LAYER_WMS_ENDPOINT" in observation.error


def test_center_radius_builds_bbox() -> None:
    provider = FakeMapLayerProvider()
    observation = _load(
        inputs={"area": {"lat": 34.8, "lon": 113.65, "radius_m": 5000}},
        provider=provider,
    )
    assert observation.ok is True
    assert provider.calls
    bbox = provider.calls[0].bbox
    assert bbox is not None
    assert bbox.west < 113.65 < bbox.east
    assert bbox.south < 34.8 < bbox.north


def test_layer_alias_hydrology_from_chinese() -> None:
    provider = FakeMapLayerProvider()
    observation = _load(inputs={"layers": "水系"}, provider=provider)
    assert observation.ok is True
    assert provider.calls[0].layers == ("hydrology",)


def test_wms_getmap_uses_13_axis_order(monkeypatch: Any) -> None:
    calls: list[Any] = []

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        calls.append(request)
        parsed = urlparse(str(request.full_url))
        params = parse_qs(parsed.query)
        assert params["REQUEST"] == ["GetMap"]
        assert params["LAYERS"] == ["workspace:rivers"]
        assert params["CRS"] == ["EPSG:4326"]
        assert params["BBOX"] == ["34.7,113.5,34.9,113.8"]
        return _FakeHttpResponse(_png_bytes())

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("MAP_LAYER_PROVIDER", "wms")
    monkeypatch.setenv("MAP_LAYER_WMS_ENDPOINT", "http://localhost/geoserver/wms")
    monkeypatch.setenv("MAP_LAYER_WFS_ENDPOINT", "")
    monkeypatch.setenv(
        "MAP_LAYER_WMS_LAYERS",
        json.dumps({"hydrology": "workspace:rivers"}),
    )
    monkeypatch.setattr(layers_mod.urllib.request, "urlopen", fake_urlopen)

    observation = execute(
        "map_layer_query",
        "load_layer",
        purpose="WMS",
        inputs={"area": [113.5, 34.7, 113.8, 34.9], "layers": ["hydrology"]},
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert calls
    layer = observation.result["layers"][0]
    assert layer["representation"] == "image"
    assert layer["usable_for_gis"] is False
    assert layer["provider_layer"] == "workspace:rivers"


def test_wms_with_wfs_returns_vector(monkeypatch: Any) -> None:
    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        parsed = urlparse(str(request.full_url))
        params = parse_qs(parsed.query)
        if params.get("REQUEST") == ["GetFeature"]:
            payload = {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {
                            "name": "黄河",
                            "confirmed_location": "MUST NOT LEAK",
                        },
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[113.5, 34.8], [113.7, 34.85]],
                        },
                    }
                ],
                "raw_content": "MUST NOT LEAK",
            }
            return _FakeHttpResponse(json.dumps(payload).encode("utf-8"))
        return _FakeHttpResponse(_png_bytes())

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("MAP_LAYER_PROVIDER", "wms")
    monkeypatch.setenv("MAP_LAYER_WMS_ENDPOINT", "http://localhost/geoserver/wms")
    monkeypatch.setenv("MAP_LAYER_WFS_ENDPOINT", "http://localhost/geoserver/wfs")
    monkeypatch.setenv(
        "MAP_LAYER_WMS_LAYERS",
        json.dumps({"hydrology": "workspace:rivers"}),
    )
    monkeypatch.setattr(layers_mod.urllib.request, "urlopen", fake_urlopen)

    observation = execute(
        "map_layer_query",
        "load_layer",
        purpose="WFS",
        inputs={"area": [113.5, 34.7, 113.8, 34.9], "layers": ["hydrology"]},
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert observation.result is not None
    names = [row["representation"] for row in observation.result["layers"]]
    assert names == ["image", "vector"]
    vector = observation.result["layers"][1]
    assert vector["usable_for_gis"] is True
    assert vector["feature_count"] == 1
    keys = _nested_keys(observation.result)
    assert "confirmed_location" not in keys
    assert "raw_content" not in keys


def _set_terrestris_env(monkeypatch: Any) -> None:
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("MAP_LAYER_PROVIDER", "terrestris")
    monkeypatch.setenv("MAP_LAYER_WMS_ENDPOINT", "")
    monkeypatch.setenv("MAP_LAYER_WFS_ENDPOINT", "")
    monkeypatch.setenv("MAP_LAYER_WMS_LAYERS", "")


def test_place_name_geocoder_socket_uses_map_budget(monkeypatch, tmp_path):
    _set_terrestris_env(monkeypatch)
    monkeypatch.setenv("MAP_LAYER_TIMEOUT_SEC", "2")
    monkeypatch.setenv("GEOCODE_PROVIDER", "amap")
    monkeypatch.setenv("AMAP_WEB_KEY", "test-only")
    monkeypatch.setenv("AMAP_TIMEOUT_SEC", "30")
    calls = []

    def geocode_timeout(request, timeout):
        calls.append((urlparse(request.full_url).path, timeout))
        raise TimeoutError("simulated geocoder timeout")

    monkeypatch.setattr(layers_mod.urllib.request, "urlopen", geocode_timeout)
    payload, images = call_with_images(McpSession(workspace_dir=tmp_path), "map_layer_query__load_layer", {
        "purpose": "验证范围解析的时间预算", "area": "郑州市", "layers": ["roads"],
    })

    assert len(calls) == 1 and calls[0][0].endswith("/geo")
    assert 0 < calls[0][1] <= 2
    assert payload["error_code"] == "timeout"
    assert payload["diagnostics"]["stage"] == "scope_geocode"
    assert not images


def test_mcp_sums_network_reconnect_and_file_retry_on_one_map(monkeypatch, tmp_path):
    import errno
    from unittest.mock import Mock

    _set_terrestris_env(monkeypatch)
    monkeypatch.setenv("MAP_LAYER_TIMEOUT_SEC", "15")
    monkeypatch.setattr(layers_mod, "_MAP_RETRY_DELAY_SEC", 0)
    get = Mock(side_effect=[ssl.SSLEOFError(), BytesIO(_png_bytes())])
    monkeypatch.setattr(layers_mod.urllib.request, "urlopen", get)
    opened = Image.open
    file_opens = []

    def briefly_locked(file, *args, **kwargs):
        if isinstance(file, Path):
            file_opens.append(file)
            if len(file_opens) == 1:
                raise OSError(errno.EBUSY, "temporary contention")
        return opened(file, *args, **kwargs)

    monkeypatch.setattr(Image, "open", briefly_locked)
    token = current_call.set(CallControl(deadline=time.monotonic() + 10))
    try:
        payload, images = call_with_images(McpSession(workspace_dir=tmp_path), "map_layer_query__load_layer", {
            "purpose": "check visible image after two independent failures",
            "area": {"bbox": [13.35, 52.5, 13.37, 52.52]}, "layers": ["roads"],
        })
    finally:
        current_call.reset(token)
    assert payload["ok"] and len(images) == 1 and len(file_opens) == get.call_count == 2
    assert payload["diagnostics"]["retry_count"] == 2
    assert [entry["error_code"] for entry in payload["diagnostics"]["attempts"]] == ["tls_eof", "file_busy"]


def test_mcp_retries_only_the_interrupted_layer_and_delivers_both_images(monkeypatch, tmp_path):
    _set_terrestris_env(monkeypatch)
    monkeypatch.setenv("MAP_LAYER_TIMEOUT_SEC", "4")
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now)
    monkeypatch.setattr(layers_mod, "_MAP_RETRY_DELAY_SEC", 0)
    queries = []
    requests = []
    timeouts = []

    def geocode(*, purpose, inputs, ctx):
        nonlocal now
        now += 1
        queries.append(inputs["query"])
        return Observation(ok=True, result={"results": [{
            "location": {"lat": 34.8, "lon": 113.6},
            "bbox": [113.5, 34.7, 113.8, 34.9],
        }]})

    def urlopen(request, timeout):
        nonlocal now
        requests.append(request.full_url)
        timeouts.append(timeout)
        now += 0.5
        if len(requests) == 2:
            raise urllib.error.URLError(ssl.SSLEOFError("connection interrupted"))
        color = (255, 0, 0) if len(requests) == 1 else (0, 255, 0)
        return BytesIO(_png_bytes(color))

    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", geocode)
    monkeypatch.setattr(layers_mod.urllib.request, "urlopen", urlopen)
    payload, images = call_with_images(McpSession(workspace_dir=tmp_path), "map_layer_query__load_layer", {
        "purpose": "check the two returned maps", "area": "郑州市", "layers": ["roads", "terrain"],
    })

    assert payload["ok"], payload
    assert queries == ["郑州市"]
    assert [parse_qs(urlparse(url).query)["LAYERS"][0] for url in requests] == [
        "OSM-WMS", "SRTM30-Colored-Hillshade", "SRTM30-Colored-Hillshade",
    ]
    assert requests[1] == requests[2]
    assert timeouts == pytest.approx([3.0, 2.5, 2.0])
    assert [row["name"] for row in payload["result"]["layers"]] == ["roads", "terrain"]
    assert payload["result"]["bbox"]["west"] == 113.5
    assert payload["diagnostics"]["retry_count"] == 1
    assert payload["diagnostics"]["attempts"][0]["error_code"] == "tls_eof"
    assert payload["artifacts"]["model_image_count"] == len(images) == 2
    for index, block in enumerate(images):
        with Image.open(BytesIO(base64.b64decode(block.data))) as image:
            image.load()
            assert image.size == (8, 8)
            assert image.convert("RGB").getpixel((4, 4))[index] > 240


@pytest.mark.parametrize(("fault", "error_code", "stage"), [
    ("tls_eof", "tls_eof", "before_headers"),
    ("incomplete_read", "remote_disconnected", "read_body"),
    ("truncated_png", "remote_disconnected", "read_body"),
])
def test_map_disconnect_is_reported_after_exactly_two_gets(monkeypatch, fault, error_code, stage):
    _set_terrestris_env(monkeypatch)
    calls = []

    class BrokenResponse(_FakeHttpResponse):
        def read(self):
            raise IncompleteRead(b"part", 40)

    def urlopen(request, timeout):
        calls.append(request.full_url)
        if fault == "truncated_png":
            return BytesIO(_png_bytes()[:-12])  # All pixels present but no terminating IEND chunk.
        if fault == "incomplete_read":
            return BrokenResponse(b"")
        raise urllib.error.URLError(ssl.SSLEOFError("private network details"))

    monkeypatch.setattr(layers_mod.urllib.request, "urlopen", urlopen)
    obs = _load(inputs={"layers": ["roads"]}, ctx=RuntimeContext())
    assert len(calls) == 2 and calls[0] == calls[1]
    assert not obs.ok and obs.error_code == error_code and obs.result is None
    assert obs.diagnostics["provider"] == "terrestris"
    assert obs.diagnostics["endpoint_host"] == "ows.terrestris.de"
    assert obs.diagnostics["stage"] == "get_map" and obs.diagnostics["layer"] == "roads"
    assert obs.diagnostics["transport_stage"] == stage
    assert obs.diagnostics["retry_count"] == 1
    assert "private network details" not in str(obs)


def test_map_reports_first_disconnect_when_retry_returns_http_error(monkeypatch):
    _set_terrestris_env(monkeypatch)
    monkeypatch.setattr(layers_mod, "_MAP_RETRY_DELAY_SEC", 0)
    outcomes = iter([
        urllib.error.URLError(ssl.SSLEOFError("test disconnect")),
        urllib.error.HTTPError("https://example.test", 403, "Forbidden", {}, None),
    ])

    def urlopen(request, timeout):
        raise next(outcomes)

    monkeypatch.setattr(layers_mod.urllib.request, "urlopen", urlopen)
    obs = _load(inputs={"layers": ["roads"]}, ctx=RuntimeContext())
    assert obs.error_code == "provider_error"
    assert obs.diagnostics["http_status"] == 403 and obs.diagnostics["retry_count"] == 1
    assert [event["error_code"] for event in obs.diagnostics["attempts"]] == ["tls_eof"]


@pytest.mark.parametrize(("kind", "error_code"), [
    ("certificate", "tls_certificate_failed"),
    ("forbidden", "provider_error"),
    ("non_image", "invalid_response"),
])
def test_permanent_map_errors_do_not_replay_get(monkeypatch, kind, error_code):
    _set_terrestris_env(monkeypatch)
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        if kind == "certificate":
            raise urllib.error.URLError(ssl.SSLCertVerificationError("invalid chain"))
        if kind == "forbidden":
            raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, BytesIO(b"private-error-body"))
        return BytesIO(b"<html>not a map</html>")

    monkeypatch.setattr(layers_mod.urllib.request, "urlopen", urlopen)
    obs = _load(inputs={"layers": ["roads"]}, ctx=RuntimeContext())
    assert len(calls) == 1
    assert not obs.ok and obs.error_code == error_code and obs.result is None
    assert obs.diagnostics["retry_count"] == 0
    if kind == "forbidden":
        assert obs.diagnostics["http_status"] == 403
        assert "private-error-body" not in str(obs)


@pytest.mark.parametrize("stop", ["cancelled", "timeout"])
def test_stopped_map_call_does_not_reconnect(monkeypatch, stop):
    _set_terrestris_env(monkeypatch)
    calls = []
    control = CallControl(deadline=time.monotonic() + 3)

    def urlopen(request, timeout):
        calls.append(timeout)
        active = current_call.get()
        assert active is not None
        if stop == "cancelled":
            control.cancelled.set()
        else:
            active.deadline = time.monotonic() - 1
        raise urllib.error.URLError(ssl.SSLEOFError("connection interrupted"))

    monkeypatch.setattr(layers_mod.urllib.request, "urlopen", urlopen)
    token = current_call.set(control)
    try:
        obs = _load(inputs={"layers": ["roads"]}, ctx=RuntimeContext())
    finally:
        current_call.reset(token)
    assert len(calls) == 1 and 0 < calls[0] <= 3
    assert not obs.ok and obs.error_code == stop
    assert obs.diagnostics["retry_count"] == 0


def test_terrestris_roads_uses_osm_wms(monkeypatch: Any) -> None:
    calls: list[Any] = []

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        calls.append(request)
        parsed = urlparse(str(request.full_url))
        params = parse_qs(parsed.query)
        assert parsed.netloc == "ows.terrestris.de"
        assert parsed.path == "/osm/service"
        assert params["REQUEST"] == ["GetMap"]
        assert params["LAYERS"] == ["OSM-WMS"]
        assert params["CRS"] == ["EPSG:4326"]
        assert params["BBOX"] == ["34.7,113.5,34.9,113.8"]
        assert "TIME" not in params
        return _FakeHttpResponse(_png_bytes())

    _set_terrestris_env(monkeypatch)
    monkeypatch.setattr(layers_mod.urllib.request, "urlopen", fake_urlopen)

    observation = execute(
        "map_layer_query",
        "load_layer",
        purpose="terrestris 道路底图",
        inputs={"area": [113.5, 34.7, 113.8, 34.9], "layers": ["roads"]},
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert calls
    layer = observation.result["layers"][0]
    assert layer["name"] == "roads"
    assert layer["provider_layer"] == "OSM-WMS"
    assert layer["representation"] == "image"
    assert layer["usable_for_gis"] is False
    applied = observation.result["applied"]
    assert applied["provider"] == "terrestris"
    assert applied["layers"]["roads"] == "OSM-WMS"
    assumptions = observation.result["assumptions"]
    assert any("综合底图" in item for item in assumptions)
    assert any("无独立水系" in item for item in assumptions)


def test_terrestris_terrain_uses_srtm_hillshade(monkeypatch: Any) -> None:
    calls: list[Any] = []

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        calls.append(request)
        parsed = urlparse(str(request.full_url))
        params = parse_qs(parsed.query)
        assert params["LAYERS"] == ["SRTM30-Colored-Hillshade"]
        return _FakeHttpResponse(_png_bytes((90, 80, 60)))

    _set_terrestris_env(monkeypatch)
    monkeypatch.setattr(layers_mod.urllib.request, "urlopen", fake_urlopen)

    observation = execute(
        "map_layer_query",
        "load_layer",
        purpose="terrestris 地形",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}, "layers": ["terrain"]},
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert calls
    layer = observation.result["layers"][0]
    assert layer["provider_layer"] == "SRTM30-Colored-Hillshade"
    assert observation.result["applied"]["provider"] == "terrestris"


def test_terrestris_hydrology_is_unsupported(monkeypatch: Any) -> None:
    def fail_if_called(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del request, timeout
        raise AssertionError("unsupported layer must not call WMS")

    _set_terrestris_env(monkeypatch)
    monkeypatch.setattr(layers_mod.urllib.request, "urlopen", fail_if_called)

    observation = execute(
        "map_layer_query",
        "load_layer",
        purpose="terrestris 水系",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}, "layers": ["hydrology"]},
        ctx=RuntimeContext(),
    )
    assert observation.ok is False
    assert observation.error_code == "unsupported_layer"
    assert observation.error is not None
    assert "OSM-WMS" in observation.error


def test_terrestris_administrative_is_unsupported(monkeypatch: Any) -> None:
    _set_terrestris_env(monkeypatch)
    observation = execute(
        "map_layer_query",
        "load_layer",
        purpose="terrestris 行政区",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}, "layers": ["administrative"]},
        ctx=RuntimeContext(),
    )
    assert observation.ok is False
    assert observation.error_code == "unsupported_layer"


def test_terrestris_historical_map_is_unsupported(monkeypatch: Any) -> None:
    _set_terrestris_env(monkeypatch)
    observation = execute(
        "map_layer_query",
        "load_layer",
        purpose="terrestris 历史",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}, "layers": ["historical_map"]},
        ctx=RuntimeContext(),
    )
    assert observation.ok is False
    assert observation.error_code == "unsupported_layer"


def test_terrestris_time_range_is_recorded_unsupported(monkeypatch: Any) -> None:
    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        params = parse_qs(urlparse(str(request.full_url)).query)
        assert "TIME" not in params
        return _FakeHttpResponse(_png_bytes())

    _set_terrestris_env(monkeypatch)
    monkeypatch.setattr(layers_mod.urllib.request, "urlopen", fake_urlopen)

    observation = execute(
        "map_layer_query",
        "load_layer",
        purpose="terrestris 时相",
        inputs={
            "area": {"bbox": [113.5, 34.7, 113.8, 34.9]},
            "layers": ["roads"],
            "time_range": "2020-01-01",
        },
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert observation.result is not None
    unsupported = observation.result["applied"].get("unsupported") or {}
    assert unsupported.get("time_range") == "2020-01-01"


def test_inputs_provider_terrestris_is_accepted() -> None:
    observation = _load(inputs={"provider": "terrestris"})
    assert observation.ok is True


def test_default_provider_is_terrestris_when_endpoint_empty(monkeypatch: Any) -> None:
    calls: list[Any] = []

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        calls.append(request)
        parsed = urlparse(str(request.full_url))
        assert parsed.netloc == "ows.terrestris.de"
        return _FakeHttpResponse(_png_bytes())

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(layers_mod, "_load_dotenv", lambda: None)
    monkeypatch.delenv("MAP_LAYER_PROVIDER", raising=False)
    monkeypatch.setenv("MAP_LAYER_WMS_ENDPOINT", "")
    monkeypatch.setenv("MAP_LAYER_WFS_ENDPOINT", "")
    monkeypatch.setenv("MAP_LAYER_WMS_LAYERS", "")
    monkeypatch.setattr(layers_mod.urllib.request, "urlopen", fake_urlopen)

    observation = execute(
        "map_layer_query",
        "load_layer",
        purpose="默认后端",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}, "layers": ["roads"]},
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert calls
    assert observation.result["applied"]["provider"] == "terrestris"


def test_catalog_describes_current_backend_limits() -> None:
    catalog = json.loads(
        (Path(__file__).resolve().parents[1] / "canonical_tool_catalog_v2.json").read_text(
            encoding="utf-8"
        )
    )
    tool = next(
        tree["canonical"]
        for tree in catalog["trees"]
        if tree["canonical"]["name"] == "map_layer_query"
    )
    operation = tool["operations"][0]
    field_names = [field["name"] for field in operation["input_schema"]["fields"]]
    assert field_names == ["area", "layers", "time_range", "provider"]
    blob = " ".join(
        [
            tool["description"],
            operation["description"],
            operation["input_schema"]["description"],
        ]
    )
    assert "时间轴" in blob
    assert "历史地图" in blob
    assert "WFS" in blob
    time_field = next(
        field for field in operation["input_schema"]["fields"] if field["name"] == "time_range"
    )
    assert time_field["required"] is False
    assert "不支持时间轴" in time_field["description"]
