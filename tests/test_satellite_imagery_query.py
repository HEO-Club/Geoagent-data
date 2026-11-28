"""satellite_imagery_query 执行器测试；禁止真实付费 API。"""

from __future__ import annotations

import importlib
import asyncio
import json
import socket
import ssl
import time
from datetime import date
from io import BytesIO
from typing import Any
from urllib.parse import parse_qs

import pytest
from PIL import Image
from urllib3.exceptions import ReadTimeoutError

from tool import execute
from tool._call_control import CallControl, current_call
from tool.contract import Observation, RuntimeContext
from tool.runtime import FilesystemImageStore
from tool.satellite_imagery_query import _query as query_mod
from tool.satellite_imagery_query._query import (
    BBox,
    CopernicusProvider,
    PreviewRequest,
    SceneSearchRequest,
)


class FakeSatelliteProvider:
    """测试替身：固定目录命中与 PNG，不访问网络。"""

    name = "fake"
    crs = "wgs84"

    def __init__(
        self,
        scenes: list[dict[str, Any]] | None = None,
        *,
        png: bytes | None = None,
    ) -> None:
        self.scenes = list(scenes if scenes is not None else _sample_scenes())
        self.png = png if png is not None else _png_bytes()
        self.search_calls: list[SceneSearchRequest] = []
        self.preview_calls: list[PreviewRequest] = []

    def search_scenes(self, request: SceneSearchRequest) -> list[dict[str, Any]]:
        self.search_calls.append(request)
        hits: list[dict[str, Any]] = []
        for item in self.scenes:
            bbox = item.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            lon = (float(bbox[0]) + float(bbox[2])) / 2.0
            lat = (float(bbox[1]) + float(bbox[3])) / 2.0
            if not (
                request.bbox.west <= lon <= request.bbox.east
                and request.bbox.south <= lat <= request.bbox.north
            ):
                continue
            collection = str(item.get("collection") or "")
            if request.collections and collection not in request.collections:
                continue
            captured = _scene_date(item)
            if request.datetime and captured is not None and not _in_datetime(request.datetime, captured):
                continue
            hits.append(dict(item))
        return hits

    def fetch_preview(self, request: PreviewRequest) -> bytes:
        self.preview_calls.append(request)
        return self.png


def _png_bytes(color: tuple[int, int, int] = (30, 90, 40), size: tuple[int, int] = (8, 8)) -> bytes:
    image = Image.new("RGB", size, color=color)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _sample_scenes() -> list[dict[str, Any]]:
    return [
        _scene("S2_LOW_CLOUD", "2024-06-12T03:11:00Z", 3.2, 10.0),
        _scene("S2_2023", "2023-01-08T02:40:00Z", 12.0, 10.0),
        _scene("S2_2016", "2016-03-01T03:05:00Z", 8.0, 10.0),
        _scene(
            "S2_ELSEWHERE",
            "2024-06-12T03:11:00Z",
            1.0,
            10.0,
            bbox=[10.0, 50.0, 10.2, 50.2],
        ),
    ]


def _scene(
    scene_id: str,
    datetime_text: str,
    cloud_cover: float,
    gsd: float,
    *,
    bbox: list[float] | None = None,
    collection: str = "sentinel-2-l2a",
) -> dict[str, Any]:
    return {
        "id": scene_id,
        "collection": collection,
        "bbox": bbox or [113.5, 34.7, 113.8, 34.9],
        "properties": {
            "datetime": datetime_text,
            "eo:cloud_cover": cloud_cover,
            "gsd": gsd,
            "confirmed_location": "MUST NOT LEAK",
            "raw_content": "FULL STAC JSON MUST NOT LEAK",
        },
    }


def _scene_date(item: dict[str, Any]) -> date | None:
    props = item.get("properties")
    if not isinstance(props, dict):
        return None
    raw = str(props.get("datetime") or "")
    if len(raw) < 10:
        return None
    return date.fromisoformat(raw[:10])


def _in_datetime(spec: str, captured: date) -> bool:
    if "/" not in spec:
        return True
    start_raw, end_raw = spec.split("/", 1)
    start = date.fromisoformat(start_raw[:10])
    end = date.fromisoformat(end_raw[:10])
    return start <= captured <= end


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


def _call(
    operation: str,
    *,
    inputs: dict[str, Any] | None = None,
    provider: FakeSatelliteProvider | None = None,
    ctx: RuntimeContext | None = None,
) -> Observation:
    payload: dict[str, Any] = dict(inputs or {})
    engine = provider if provider is not None else FakeSatelliteProvider()
    runtime = ctx
    if runtime is None:
        runtime = RuntimeContext(extras={"satellite_imagery_query_provider": engine})
    elif provider is not None:
        runtime.extras["satellite_imagery_query_provider"] = engine
    return execute(
        "satellite_imagery_query",
        operation,
        purpose="测试",
        inputs=payload,
        ctx=runtime,
    )


def test_missing_area_coordinates_source_result_is_missing_input() -> None:
    observation = execute(
        "satellite_imagery_query",
        "retrieve",
        purpose="缺输入",
        inputs={},
        ctx=RuntimeContext(extras={"satellite_imagery_query_provider": FakeSatelliteProvider()}),
    )
    assert observation.ok is False
    assert observation.error_code == "missing_input"


class _PlaceNameGeocoder:
    name = "fake_geocoder"

    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = rows
        self.search_calls: list[str] = []

    def search(
        self,
        query: str,
        *,
        limit: int,
        language: str | None,
        viewbox: Any = None,
    ) -> list[dict[str, Any]]:
        del limit, language, viewbox
        self.search_calls.append(query)
        if self.rows is not None:
            return list(self.rows)
        return [{"lat": "34.80", "lon": "113.65", "display_name": query}]

    def reverse(self, lat: float, lon: float, *, language: str | None) -> dict[str, Any]:
        del language
        return {"lat": str(lat), "lon": str(lon), "display_name": "reverse"}


def test_place_name_uses_internal_geocode() -> None:
    geocoder = _PlaceNameGeocoder()
    provider = FakeSatelliteProvider()
    observation = _call(
        "retrieve",
        inputs={"area": "郑州市"},
        provider=provider,
        ctx=RuntimeContext(
            extras={
                "satellite_imagery_query_provider": provider,
                "geocode_client": geocoder,
            }
        ),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert geocoder.search_calls == ["郑州市"]
    assert observation.result["applied"]["geocode_query"] == "郑州市"
    assert observation.result["applied"]["center"]["lat"] == 34.8
    assert provider.search_calls
    assert provider.search_calls[0].bbox.south < 34.8 < provider.search_calls[0].bbox.north


def test_place_name_falls_back_to_poi(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_geocode(*, purpose: str, inputs: dict[str, Any], ctx: object = None) -> Observation:
        del purpose, inputs, ctx
        return Observation(ok=True, result={"results": [], "applied": {"provider": "amap"}})

    def fake_poi(*, purpose: str, inputs: dict[str, Any], ctx: object = None) -> Observation:
        del purpose, ctx
        return Observation(
            ok=True,
            result={"candidates": [{"location": {"lat": 34.8, "lon": 113.65}}], "provider": "amap"},
        )

    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", fake_geocode)
    monkeypatch.setattr(importlib.import_module("tool.poi_search.poi_search"), "execute", fake_poi)
    observation = _call("retrieve", inputs={"area": "某座桥梁"})
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["applied"]["poi_query"] == "某座桥梁"
    assert observation.result["applied"]["poi_provider"] == "amap"


def test_place_name_without_geocode_hit_is_no_result(monkeypatch: pytest.MonkeyPatch) -> None:
    def empty(*, purpose: str, inputs: dict[str, Any], ctx: object = None) -> Observation:
        del purpose, inputs, ctx
        return Observation(ok=True, result={"results": []})

    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", empty)
    monkeypatch.setattr(importlib.import_module("tool.poi_search.poi_search"), "execute", empty)
    observation = _call("retrieve", inputs={"area": "郑州市"})
    assert observation.ok is False
    assert observation.error_code == "no_result"
    assert observation.error is not None
    assert "无法解析地名" in observation.error


def test_decade_before_sentinel_and_landsat8_does_not_call_catalog() -> None:
    provider = FakeSatelliteProvider()
    observation = _call(
        "change_time",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}, "time_range": "1990s"},
        provider=provider,
    )
    assert provider.search_calls == []
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["coverage"] is False
    assert observation.result["applied"]["time_range"] == "1990s"
    assert observation.result["applied"]["collections"] == []

    decade_cn = FakeSatelliteProvider()
    chinese = _call(
        "retrieve",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}, "time_range": "1990年代"},
        provider=decade_cn,
    )
    assert decade_cn.search_calls == []
    assert chinese.ok is True
    assert chinese.result is not None
    assert chinese.result["coverage"] is False

    recent = FakeSatelliteProvider()
    _call(
        "retrieve",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}, "time_range": "2010s"},
        provider=recent,
    )
    assert recent.search_calls
    assert recent.search_calls[0].datetime is not None
    assert recent.search_calls[0].datetime.startswith("2010-01-01T00:00:00Z/")
    assert "2019-12-31T" in recent.search_calls[0].datetime
    assert recent.search_calls[0].collections == ("sentinel-2-l2a", "landsat-ot-l2")

    bare = _call(
        "retrieve",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}, "time_range": "90年代"},
    )
    assert bare.ok is False
    assert bare.error_code == "invalid_time_range"


def test_retrieve_picks_lowest_cloud_and_reports_native_gsd() -> None:
    provider = FakeSatelliteProvider()
    observation = _call(
        "retrieve",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}},
        provider=provider,
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["coverage"] is True
    assert observation.result["scene_id"] == "S2_LOW_CLOUD"
    assert observation.result["captured_at"] == "2024-06-12"
    assert observation.result["resolution_m"] == 10.0
    assert observation.result["cloud_cover"] == 3.2
    assert observation.result["collection"] == "sentinel-2-l2a"
    assert observation.result["view_kind"] == "nadir"
    assert observation.result["is_true_oblique"] is False
    assert observation.result["image_id"]
    assert "image_ids" in observation.artifacts
    assert provider.search_calls
    assert provider.preview_calls
    keys = _nested_keys(observation.result)
    assert "confirmed_location" not in keys
    assert "raw_content" not in keys
    assert any("resolution_m" in item for item in observation.result["assumptions"])


def test_resolution_m_one_meter_has_no_coverage() -> None:
    provider = FakeSatelliteProvider()
    observation = _call(
        "retrieve",
        inputs={
            "area": {"bbox": [113.5, 34.7, 113.8, 34.9]},
            "resolution_m": 1,
        },
        provider=provider,
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["coverage"] is False
    assert observation.result["scene_id"] is None
    assert observation.result["resolution_m"] is None
    assert "image_id" not in observation.result
    assert provider.search_calls == []
    assert provider.preview_calls == []
    assert observation.session == "sat_0001"


def test_cloud_cover_filter_excludes_high_cloud() -> None:
    provider = FakeSatelliteProvider()
    observation = _call(
        "retrieve",
        inputs={
            "area": {"bbox": [113.5, 34.7, 113.8, 34.9]},
            "time_range": "2023",
            "cloud_cover_max": 10,
        },
        provider=provider,
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["coverage"] is False
    assert provider.search_calls
    assert provider.search_calls[0].cloud_cover_max == 10


def test_change_time_hits_year_and_miss_keeps_session() -> None:
    provider = FakeSatelliteProvider()
    ctx = RuntimeContext(extras={"satellite_imagery_query_provider": provider})
    opened = _call(
        "retrieve",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}},
        provider=provider,
        ctx=ctx,
    )
    assert opened.result is not None
    assert opened.result["scene_id"] == "S2_LOW_CLOUD"
    hit = _call(
        "change_time",
        inputs={
            "area": {"bbox": [113.5, 34.7, 113.8, 34.9]},
            "time_range": "2023",
            "source_result": opened.session,
        },
        provider=provider,
        ctx=ctx,
    )
    assert hit.ok is True
    assert hit.result is not None
    assert hit.result["coverage"] is True
    assert hit.result["scene_id"] == "S2_2023"
    assert hit.result["captured_at"] == "2023-01-08"
    assert hit.session == opened.session
    assert "2023-01-08" in hit.result["available_dates"]
    miss = _call(
        "change_time",
        inputs={
            "area": {"bbox": [113.5, 34.7, 113.8, 34.9]},
            "time_range": "2010",
            "source_result": opened.session,
        },
        provider=provider,
        ctx=ctx,
    )
    assert miss.ok is True
    assert miss.result is not None
    assert miss.result["coverage"] is False
    assert miss.result["scene_id"] is None
    assert miss.session == opened.session
    assert "image_id" not in miss.result


def test_change_time_missing_time_range_is_missing_input() -> None:
    observation = _call(
        "change_time",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}},
    )
    assert observation.ok is False
    assert observation.error_code == "missing_input"


def test_oblique_view_is_not_an_operation() -> None:
    observation = _call(
        "oblique_view",
        inputs={
            "area": {"bbox": [113.5, 34.7, 113.8, 34.9]},
            "heading": 45,
            "tilt": 30,
        },
    )
    assert observation.ok is False
    assert observation.error_code == "unknown_operation"


def test_planet_provider_is_unsupported() -> None:
    observation = _call(
        "retrieve",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}, "provider": "planet"},
    )
    assert observation.ok is False
    assert observation.error_code == "unsupported_provider"
    assert observation.error is not None
    assert "不接受" in observation.error


def test_google_provider_is_unsupported() -> None:
    observation = _call(
        "retrieve",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}, "provider": "google"},
    )
    assert observation.ok is False
    assert observation.error_code == "unsupported_provider"
    assert observation.error is not None
    assert "不接受" in observation.error


def test_aerial_and_terrain_layers_are_unsupported() -> None:
    for layer in ("aerial", "terrain"):
        observation = _call(
            "retrieve",
            inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}, "layer": layer},
        )
        assert observation.ok is False
        assert observation.error_code == "unsupported_layer"
        assert observation.error is not None
        assert "不接受" in observation.error


def test_allow_real_api_false_without_provider_is_unavailable() -> None:
    observation = execute(
        "satellite_imagery_query",
        "retrieve",
        purpose="闸门",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}},
        ctx=RuntimeContext(),
    )
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"
    assert observation.error is not None
    assert "ALLOW_REAL_TOOL_API" in observation.error


def test_allow_real_api_true_missing_client_is_unavailable(monkeypatch: Any) -> None:
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("COPERNICUS_CLIENT_ID", "")
    monkeypatch.setenv("COPERNICUS_CLIENT_SECRET", "")
    observation = execute(
        "satellite_imagery_query",
        "retrieve",
        purpose="缺凭证",
        inputs={"area": {"bbox": [113.5, 34.7, 113.8, 34.9]}},
        ctx=RuntimeContext(),
    )
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"
    assert observation.error is not None
    assert "COPERNICUS_CLIENT_ID" in observation.error


def test_center_radius_builds_bbox() -> None:
    provider = FakeSatelliteProvider()
    observation = _call(
        "retrieve",
        inputs={"area": {"lat": 34.8, "lon": 113.65, "radius_m": 5000}},
        provider=provider,
    )
    assert observation.ok is True
    assert provider.search_calls
    bbox = provider.search_calls[0].bbox
    assert bbox.west < 113.65 < bbox.east
    assert bbox.south < 34.8 < bbox.north


@pytest.mark.parametrize("process_status", [200, 307, 429])
def test_copernicus_query_reuses_catalog_session_and_closes_it(monkeypatch, tmp_path, process_status):
    calls: list[tuple[str, bytes | None, dict[str, str]]] = []
    data_sessions = []
    closed_sessions = []

    def fake_urlopen(request, timeout):
        assert "openid-connect/token" in request.full_url
        calls.append((request.full_url, request.data, dict(request.header_items())))
        return _JsonResponse(b'{"access_token":"tok-1","expires_in":3600}')

    def fake_data_request(session, method, url, *, headers, data, timeout, stream, allow_redirects):
        assert method == "POST" and timeout == 5.0
        assert stream is True and allow_redirects is False
        data_sessions.append(session)
        calls.append((url, data, headers))
        if url.endswith("/process"):
            return _JsonResponse(_png_bytes(), status=process_status)
        catalog = {"features": [_scene("S2_HTTP", "2024-06-12T03:11:00Z", 4.0, 10.0)]}
        return _JsonResponse(json.dumps(catalog).encode("utf-8"))

    close = query_mod.requests.Session.close

    def fake_close(session):
        closed_sessions.append(session)
        close(session)

    monkeypatch.setattr(query_mod.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(query_mod.requests.Session, "request", fake_data_request)
    monkeypatch.setattr(query_mod.requests.Session, "close", fake_close)
    provider = CopernicusProvider(
        client_id="id-1",
        client_secret="secret-1",
        catalog_endpoint="https://sh.dataspace.copernicus.eu/api/v1/catalog/1.0.0/search",
        process_endpoint="https://sh.dataspace.copernicus.eu/api/v1/process",
        token_endpoint="https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token",
        timeout_sec=5.0,
        user_agent="geoagent-test",
        preview_width=64,
        preview_height=64,
    )
    area = {"bbox": [113.6, 34.8, 113.7, 34.9]}
    observation = execute("satellite_imagery_query", "retrieve", purpose="transport regression", inputs={
        "area": area, "time_range": "2024", "cloud_cover_max": 20, "resolution_m": 10,
    }, ctx=RuntimeContext(extras={
        "satellite_imagery_query_provider": provider, "artifact_dir": str(tmp_path),
    }))
    if process_status == 200:
        assert observation.ok and observation.result["scene_id"] == "S2_HTTP"
    else:
        assert not observation.ok
        assert observation.error_code == {307: "provider_error", 429: "rate_limited"}[process_status]
    assert len(calls) == 3
    assert len(data_sessions) == 2 and data_sessions[0] is data_sessions[1]
    assert closed_sessions == [data_sessions[0]]
    token_url, token_body, _token_headers = calls[0]
    assert "openid-connect/token" in token_url
    assert token_body is not None
    form = parse_qs(token_body.decode("utf-8"))
    assert form["client_id"] == ["id-1"]
    catalog_url, catalog_body, catalog_headers = calls[1]
    assert catalog_url.endswith("/search")
    auth = catalog_headers.get("Authorization") or catalog_headers.get("authorization")
    assert auth == "Bearer tok-1"
    accept = catalog_headers.get("Accept") or catalog_headers.get("accept")
    assert accept is not None
    assert "application/geo+json" in accept
    assert catalog_body is not None
    payload = json.loads(catalog_body.decode("utf-8"))
    assert payload["bbox"] == area["bbox"]
    assert payload["collections"] == ["sentinel-2-l2a"]
    assert payload["filter-lang"] == "cql2-json"
    assert payload["filter"]["op"] == "<"
    assert payload["filter"]["args"][1] == 20
    assert "query" not in payload
    assert calls[2][2]["Authorization"] == "Bearer tok-1"


def test_stdio_server_lifespan_reuses_auth_and_data_connection_until_shutdown(tmp_path, monkeypatch):
    from mcp import Client
    from tool.mcp.server import create_server
    from tool.mcp.session import McpSession

    for key, value in {"ALLOW_REAL_TOOL_API": "true", "COPERNICUS_CLIENT_ID": "test-id",
                       "COPERNICUS_CLIENT_SECRET": "test-secret"}.items():
        monkeypatch.setenv(key, value)
    logins, connections, closes = [], [], []

    def auth(request, timeout):
        logins.append(True)
        return _JsonResponse(b'{"access_token":"mock","expires_in":3600}')

    def catalog(session, *args, **kwargs):
        connections.append(session)
        return _JsonResponse(b'{"features":[]}')

    monkeypatch.setattr(query_mod.urllib.request, "urlopen", auth)
    monkeypatch.setattr(query_mod.requests.Session, "request", catalog)
    monkeypatch.setattr(query_mod.requests.Session, "close", lambda session: closes.append(session))
    bound = McpSession(workspace_dir=tmp_path)
    server = create_server(bound)
    args = {"purpose": "connection reuse", "area": {"bbox": [13.3, 52.5, 13.4, 52.6]}, "resolution_m": 10}

    async def check():
        async with Client(server, mode="legacy") as client:
            for _ in range(2):
                result = await client.call_tool("satellite_imagery_query__retrieve", args)
                assert json.loads(result.content[0].text)["ok"]
            monkeypatch.setenv("ALLOW_REAL_TOOL_API", "false")
            blocked = await client.call_tool("satellite_imagery_query__retrieve", args)
            assert not json.loads(blocked.content[0].text)["ok"]
            assert not closes
        assert len(logins) == 1
        assert len(connections) == 2 and connections[0] is connections[1]
        assert closes == [connections[0]]
        assert query_mod._MCP_PROVIDER_KEY not in bound.ctx.extras

    asyncio.run(check())


def test_catalog_keeps_scenes_when_one_collection_cannot_be_resolved(
    monkeypatch: Any,
) -> None:
    def fake_urlopen(request: Any, timeout: float = 0) -> Any:
        assert request.full_url.endswith("/token")
        return _JsonResponse(b'{"access_token":"tok-1","expires_in":3600}')

    def fake_data_request(_session, _method, _url, *, data, **_kwargs):
        body = json.loads(data)
        collection = body["collections"][0]
        if collection == "landsat-tm-l2":
            return _JsonResponse(b"", status=500)
        assert "datetime" in body
        return _JsonResponse(
            json.dumps(
                {
                    "features": [
                        {
                            "id": "S2_OK",
                            "collection": "sentinel-2-l2a",
                            "properties": {"datetime": "2024-06-12T03:11:00Z"},
                        }
                    ]
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr(query_mod.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(query_mod.requests.Session, "request", fake_data_request)
    provider = CopernicusProvider(
        client_id="id-1",
        client_secret="secret-1",
        catalog_endpoint="https://catalog.example/search",
        process_endpoint="https://process.example",
        token_endpoint="https://identity.example/token",
        timeout_sec=5.0,
        user_agent="geoagent-test",
        preview_width=64,
        preview_height=64,
    )
    try:
        rows = provider.search_scenes(
            SceneSearchRequest(
                bbox=BBox(west=113.6, south=34.8, east=113.7, north=34.9),
                collections=("landsat-tm-l2", "sentinel-2-l2a"),
                limit=5,
            )
        )
    finally:
        provider.close()
    assert [item["id"] for item in rows] == ["S2_OK"]


def test_oauth_retries_confirmed_dns_failure_twice(monkeypatch: Any) -> None:
    attempts = {"count": 0}

    class _FakeHttpResponse:
        def read(self) -> bytes:
            return b"{}"

        def __enter__(self) -> _FakeHttpResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(request: Any, timeout: float = 0) -> _FakeHttpResponse:
        del request, timeout
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise query_mod.urllib.error.URLError(socket.gaierror())
        return _FakeHttpResponse()

    monkeypatch.setattr(query_mod.urllib.request, "urlopen", fake_urlopen)
    raw = query_mod._http_bytes(
        "https://identity.example/token",
        method="POST",
        headers={},
        body=b"grant_type=client_credentials",
        timeout_sec=1,
        error_prefix="Copernicus OAuth",
    )
    assert attempts["count"] == 3
    assert raw == b"{}"


def test_http_error_is_not_retried(monkeypatch: Any) -> None:
    import urllib.error

    attempts = {"count": 0}

    def fake_urlopen(request: Any, timeout: float = 0) -> Any:
        del timeout
        attempts["count"] += 1
        raise urllib.error.HTTPError(
            request.full_url,
            500,
            "error",
            hdrs=None,  # type: ignore[arg-type]
            fp=BytesIO(b'{"code":500,"description":"Unable to resolve: LETML2"}'),
        )

    monkeypatch.setattr(query_mod.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(query_mod.EngineUnavailableError, match="HTTP 500"):
        query_mod._http_bytes(
            "https://catalog.example/search",
            method="POST",
            headers={},
            body=b"{}",
            timeout_sec=1,
            error_prefix="Copernicus Catalog",
        )
    assert attempts["count"] == 1


@pytest.mark.parametrize(("operation", "wrapped_error", "error_code", "attempts"), [
    ("Process", ssl.SSLEOFError(), "tls_eof", 1),
    ("Process", ssl.SSLCertVerificationError(), "tls_certificate_failed", 1),
    ("Process", ReadTimeoutError(None, "/process", "timed out"), "timeout", 1),
    ("Process", socket.gaierror(), "dns_resolution_failed", 3),
    ("Process", query_mod.requests.exceptions.ConnectTimeout(), "timeout", 3),
    ("Catalog", ReadTimeoutError(None, "/catalog", "timed out"), "timeout", 3),
    ("Catalog", ssl.SSLEOFError(), "tls_eof", 3),
])
def test_pooled_http_preserves_budget_and_network_error_classification(monkeypatch, operation, wrapped_error, error_code, attempts):
    timeouts = []

    def fake_request(_session, _method, _url, *, timeout, **_kwargs):
        timeouts.append(timeout)
        if isinstance(wrapped_error, query_mod.requests.exceptions.RequestException):
            raise wrapped_error
        raise query_mod.requests.exceptions.ConnectionError(OSError(wrapped_error))

    control = CallControl(deadline=time.monotonic() + 30.0)
    monkeypatch.setattr(control.cancelled, "wait", lambda _: False)
    monkeypatch.setattr(query_mod.requests.Session, "request", fake_request)
    context = current_call.set(control)
    try:
        with query_mod.requests.Session() as session, pytest.raises(query_mod.EngineUnavailableError) as caught:
            query_mod._http_bytes("https://example.invalid", method="POST", headers={}, body=b"{}",
                                  timeout_sec=60.0, error_prefix=f"Copernicus {operation}", data_session=session)
    finally:
        current_call.reset(context)
    assert caught.value.error_code == error_code
    assert control.provider_stage == ("preview" if operation == "Process" else "catalog")
    assert len(timeouts) == attempts
    assert control.retry_diagnostics().get("retry_count", 0) == attempts - 1
    assert all(0 < timeout <= 30.0 for timeout in timeouts)


@pytest.mark.parametrize(("operation", "transport"), [("OAuth", "urllib"), ("Process", "requests")])
def test_copernicus_metered_post_not_replayed_when_response_truncates(monkeypatch, operation, transport):
    from http.client import IncompleteRead
    from unittest.mock import MagicMock

    response = MagicMock()
    response.__enter__.return_value = response
    response.status_code = 200
    response.read.side_effect = IncompleteRead(b"p", 30)
    response.iter_content.side_effect = query_mod.requests.exceptions.ChunkedEncodingError(IncompleteRead(b"p", 30))
    opening = MagicMock(return_value=response)
    if transport == "urllib":
        session = None
        monkeypatch.setattr(query_mod.urllib.request, "urlopen", opening)
    else:
        session = MagicMock()
        session.request = opening
    with pytest.raises(query_mod.EngineUnavailableError) as caught:
        query_mod._http_bytes("https://example.invalid", method="POST", headers={}, body=b"fixture",
                              timeout_sec=5.0, error_prefix=f"Copernicus {operation}", data_session=session)
    assert caught.value.error_code == "remote_disconnected"
    assert caught.value.diagnostics["retry_count"] == 0
    assert caught.value.diagnostics["transport_stage"] == "read_body"
    assert opening.call_count == 1


def test_process_can_reconnect_if_the_pooled_connection_never_sent_the_request(monkeypatch):
    from unittest.mock import Mock
    from urllib3.connection import HTTPSConnection

    connection = HTTPSConnection("process.invalid")
    new_conn = Mock(side_effect=ssl.SSLEOFError("simulated connection failure"))
    monkeypatch.setattr(connection, "_new_conn", new_conn)

    def open_fixture(*args, **kwargs):
        try:
            connection.connect()
        except ssl.SSLEOFError as exc:
            raise query_mod.requests.exceptions.SSLError(exc) from exc
        pytest.fail("fixture unexpectedly established a connection")

    session = Mock(spec=query_mod.requests.Session)
    session.request.side_effect = open_fixture
    with pytest.raises(query_mod.EngineUnavailableError) as caught:
        query_mod._http_bytes("https://process.invalid", method="POST", headers={}, body=b"fixture",
                              timeout_sec=5.0, error_prefix="Copernicus Process", data_session=session)
    assert new_conn.call_count == 3
    assert caught.value.error_code == "tls_eof"
    assert caught.value.diagnostics["retry_count"] == 2


@pytest.mark.parametrize(("collection", "qa", "bands"), [
    ("sentinel-2-l2a", "SCL", ("B04", "B03", "B02")),
    ("landsat-ot-l2", "BQA", ("B04", "B03", "B02")),
    ("landsat-etm-l2", "BQA", ("B03", "B02", "B01")),
    ("landsat-tm-l2", "BQA", ("B03", "B02", "B01")),
])
def test_process_requests_rgba_and_native_quality_flags(monkeypatch, collection, qa, bands):
    provider = CopernicusProvider(client_id="id", client_secret="secret", catalog_endpoint="",
        process_endpoint="https://example.invalid/process", token_endpoint="", timeout_sec=3,
        user_agent="test", preview_width=32, preview_height=32)
    scene = query_mod.SceneRecord("scene", "2024-07-01", date(2024, 7, 1), collection, 30)
    request = PreviewRequest(BBox(13.36, 52.50, 13.43, 52.54), scene, 32, 32)
    def capture(url, body, *, error_prefix, accept):
        script = body["evalscript"]
        assert f'"{qa}"' in script and '"dataMask"' in script and "bands: 4" in script
        assert "2.5 * sample." + ", 2.5 * sample.".join(bands) in script
        assert accept == body["output"]["responses"][0]["format"]["type"] == "image/png"
        return b"preview"
    monkeypatch.setattr(provider, "_post_bytes", capture)
    assert provider.fetch_preview(request) == b"preview"


def test_invalid_preview_preserves_last_usable_scene():
    provider = FakeSatelliteProvider()
    ctx = RuntimeContext(extras={"satellite_imagery_query_provider": provider})
    area = {"bbox": [113.5, 34.7, 113.8, 34.9]}
    original = _call("retrieve", inputs={"area": area}, provider=provider, ctx=ctx)
    provider.png = b"upstream returned a non-image"
    failed = _call("change_time", inputs={"area": area, "time_range": "2023",
                   "source_result": original.session}, provider=provider, ctx=ctx)
    assert original.ok and failed.error_code == "invalid_response"
    saved = query_mod._load_session({"source_result": original.session}, ctx, required=True)
    assert saved.scene_id == original.result["scene_id"]
    assert saved.image_id == original.result["image_id"]


class _JsonResponse:
    def __init__(self, payload: bytes, *, status: int = 200) -> None:
        self._payload = payload
        self.status_code = status

    def read(self) -> bytes:
        return self._payload

    def iter_content(self, chunk_size: int):
        yield self._payload

    def __enter__(self) -> _JsonResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

