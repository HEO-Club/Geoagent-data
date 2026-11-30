"""osm_query 执行器测试；不访问公共 Overpass。"""

from __future__ import annotations

import importlib
import ssl
from typing import Any

import urllib.error
from urllib.parse import parse_qs, urlparse

import pytest

from tool import execute
from tool._call_control import CallControl, current_call
from tool.contract import Observation, RuntimeContext
from tool.mcp.session import McpSession
from tool.osm_query import _query as osm_mod
from tool.osm_query._query import OsmQueryRequest
from tool.runtime import InMemoryResultStore


class FakeOverpassClient:
    name = "fake_overpass"

    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self.payload = payload or {
            "elements": [
                {
                    "type": "way",
                    "id": 101,
                    "center": {"lat": 34.95, "lon": 113.50},
                    "bounds": {
                        "minlat": 34.94,
                        "minlon": 113.49,
                        "maxlat": 34.96,
                        "maxlon": 113.51,
                    },
                    "tags": {"name": "测试桥", "bridge": "yes", "railway": "rail"},
                    "geometry": [
                        {"lat": 34.94, "lon": 113.49},
                        {"lat": 34.96, "lon": 113.51},
                    ],
                }
            ]
        }
        self.calls: list[str] = []

    def query(self, overpass_ql: str) -> dict[str, Any]:
        self.calls.append(overpass_ql)
        return self.payload


def _ctx(client: FakeOverpassClient) -> RuntimeContext:
    return RuntimeContext(
        extras={"overpass_client": client},
        result_store=InMemoryResultStore(),
    )


def test_structured_query_generates_safe_ql_and_normalizes_elements() -> None:
    client = FakeOverpassClient()
    ctx = _ctx(client)
    observation = execute(
        "osm_query",
        "query",
        purpose="查询铁路桥",
        inputs={
            "area": "郑州市",
            "tags": {"bridge": "yes", "railway": "rail"},
            "element_types": ["way"],
            "return_geometry": True,
            "limit": 20,
        },
        ctx=ctx,
    )
    assert observation.ok is True
    assert observation.result is not None
    ql = client.calls[0]
    assert 'area["name"="郑州市"]' in ql
    assert '["bridge"="yes"]' in ql
    assert '["railway"="rail"]' in ql
    assert "out tags geom qt 20;" in ql
    element = observation.result["elements"][0]
    assert element["osm_type"] == "way"
    assert element["name"] == "测试桥"
    assert element["geometry"] == [[113.49, 34.94], [113.51, 34.96]]
    assert observation.result["result_id"].startswith("osm_")


def test_feature_mapping_bbox_and_center_scope() -> None:
    bbox_client = FakeOverpassClient()
    bbox = execute(
        "osm_query",
        "query",
        purpose="查桥",
        inputs={"bbox": [113.0, 34.0, 114.0, 35.0], "feature_types": ["桥梁"]},
        ctx=_ctx(bbox_client),
    )
    assert bbox.ok is True
    assert "(34,113,35,114)" in bbox_client.calls[0]
    assert '["bridge"]' in bbox_client.calls[0]

    center_client = FakeOverpassClient()
    center = execute(
        "osm_query",
        "query",
        purpose="附近学校",
        inputs={
            "center": {"lat": 34.95, "lon": 113.5},
            "radius_m": 1000,
            "feature_types": ["学校"],
            "spatial_relation": "near",
        },
        ctx=_ctx(center_client),
    )
    assert center.ok is True
    assert "(around:1000,34.95,113.5)" in center_client.calls[0]
    assert '["amenity"="school"]' in center_client.calls[0]


@pytest.mark.parametrize(("operation", "criteria"), [
    ("query", {"tags": {"bridge": "yes"}}),
    ("near", {"subject": "bridge", "reference": "river"}),
    ("intersect", {"subject": "road", "reference": "river"}),
    ("crossings", {"line": "river", "kinds": ["bridge"]}),
    ("count", {"tags": {"bridge": "yes"}}),
])
def test_berlin_center_array_matches_named_coordinates_in_generated_ql(operation, criteria) -> None:
    queries = []
    for center in ([52.52212, 13.38799], {"lat": 52.52212, "lon": 13.38799}):
        provider = FakeOsmQueryProvider(_sample_count() if operation == "count" else {"elements": []})
        scope = {"center": center, "radius_m": 180}
        args = {"area": scope} if operation == "count" else scope
        obs = execute("osm_query", operation, purpose="Locate the same Berlin bridge",
                      inputs={**criteria, **args}, ctx=RuntimeContext(extras={"osm_query_provider": provider}))
        assert obs.ok, obs.error
        assert obs.result["applied"]["center"] == {"lat": 52.52212, "lon": 13.38799, "radius_m": 180, "crs": "wgs84"}
        assert provider.calls
        queries.append([req.ql for req in provider.calls])
    assert queries[0] == queries[1]


@pytest.mark.parametrize(("scope", "spatial"), [
    ({"center": [34.95, 113.5], "radius_m": 100}, "(around:100,34.95,113.5)"),
    ({"center": [113.5, 34.95], "radius_m": 100}, "(around:100,34.95,113.5)"),
    ({"center": [40.7, -74.0], "radius_m": 100}, "(around:100,40.7,-74)"),
    ({"center": "13.38799,52.52212", "radius_m": 100}, "(around:100,52.52212,13.38799)"),
    ({"bbox": [13.38, 52.51, 13.40, 52.53]}, "(52.51,13.38,52.53,13.4)"),
    ({"area": {"polygon": [[13.38, 52.51], [13.40, 52.51], [13.40, 52.53]]}},
     '(poly:"52.51 13.38 52.51 13.4 52.53 13.4")'),
])
def test_center_compatibility_and_longitude_first_boundaries(scope, spatial) -> None:
    provider = FakeOsmQueryProvider()
    obs = execute("osm_query", "query", purpose="Check coordinate ordering",
                  inputs={**scope, "tags": {"bridge": "yes"}}, ctx=RuntimeContext(extras={"osm_query_provider": provider}))
    assert obs.ok and spatial in provider.calls[0].ql


def test_count_uses_real_stored_result_without_network() -> None:
    client = FakeOverpassClient()
    ctx = _ctx(client)
    queried = execute(
        "osm_query",
        "query",
        purpose="查询",
        inputs={"area": "郑州市", "feature_types": ["桥梁"]},
        ctx=ctx,
    )
    assert queried.result is not None
    counted = execute(
        "osm_query",
        "count",
        purpose="统计",
        inputs={"source_result": queried.result["result_id"], "group_by": "bridge"},
        ctx=ctx,
    )
    assert counted.ok is True
    assert counted.result is not None
    assert counted.result["count"] == 1
    assert counted.result["groups"] == {"bridge=yes": 1}
    assert len(client.calls) == 1


def test_provider_count_response() -> None:
    client = FakeOverpassClient(
        {"elements": [{"type": "count", "tags": {"nodes": "2", "ways": "3", "relations": "1", "total": "6"}}]}
    )
    observation = execute(
        "osm_query",
        "count",
        purpose="远程统计",
        inputs={"area": "郑州市", "feature_types": ["桥梁"]},
        ctx=_ctx(client),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["count"] == 6
    assert client.calls[0].endswith("out count;")


def test_remote_group_by_requires_full_source_result() -> None:
    observation = execute(
        "osm_query",
        "count",
        purpose="不能静默忽略分组",
        inputs={
            "area": "郑州市",
            "feature_types": ["桥梁"],
            "group_by": "bridge",
        },
        ctx=_ctx(FakeOverpassClient()),
    )
    assert observation.ok is False
    assert observation.error_code == "needs_acquisition"


def test_osm_rejects_unsafe_or_unexecutable_inputs_before_network() -> None:
    missing = execute("osm_query", "query", purpose="缺参数", inputs={})
    assert missing.ok is False
    assert missing.error_code == "missing_input"

    no_filter = execute(
        "osm_query",
        "query",
        purpose="无过滤",
        inputs={"area": "郑州市"},
        ctx=_ctx(FakeOverpassClient()),
    )
    assert no_filter.ok is False
    assert no_filter.error_code == "missing_filter"

    unknown = execute(
        "osm_query",
        "query",
        purpose="未知类型",
        inputs={"area": "郑州市", "feature_types": ["神秘设施"]},
        ctx=_ctx(FakeOverpassClient()),
    )
    assert unknown.ok is False
    assert unknown.error_code == "unsupported_feature_type"

    conflicting = execute(
        "osm_query",
        "query",
        purpose="冲突条件",
        inputs={
            "area": "郑州市",
            "feature_types": ["桥梁"],
            "tags": {"bridge": "no"},
        },
        ctx=_ctx(FakeOverpassClient()),
    )
    assert conflicting.ok is False
    assert conflicting.error_code == "conflicting_filters"

    raw = execute(
        "osm_query",
        "query",
        purpose="原始代码",
        inputs={"overpass_ql": "node[amenity=school];out;"},
        ctx=_ctx(FakeOverpassClient()),
    )
    assert raw.ok is False
    assert raw.error_code == "raw_query_disabled"


def test_raw_query_requires_explicit_trusted_opt_in() -> None:
    client = FakeOverpassClient()
    ctx = _ctx(client)
    ctx.extras["allow_raw_overpass_ql"] = True
    observation = execute(
        "osm_query",
        "query",
        purpose="受信代码",
        inputs={"overpass_ql": 'way["bridge"];out center 10;'},
        ctx=ctx,
    )
    assert observation.ok is True
    assert client.calls[0].startswith("[out:json];\n[timeout:25];")


# --- Amap / gated executor coverage ---

class FakeOsmQueryProvider:
    """测试替身：记录 Overpass QL 并返回归一化载荷。"""

    name = "fake"

    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self.payload = payload if payload is not None else _sample_elements()
        self.calls: list[OsmQueryRequest] = []

    def query(self, request: OsmQueryRequest) -> dict[str, Any]:
        self.calls.append(request)
        if '["boundary"="administrative"]' in request.ql:
            return {
                "elements": [
                    {
                        "type": "area",
                        "id": 3600123456,
                        "tags": {
                            "name": "郑州市",
                            "boundary": "administrative",
                            "admin_level": "5",
                        },
                    }
                ]
            }
        return self.payload


def _sample_elements() -> dict[str, Any]:
    return {
        "version": 0.6,
        "generator": "Overpass API",
        "osm3s": {"timestamp_osm_base": "2026-09-10T00:00:00Z"},
        "elements": [
            {
                "type": "way",
                "id": 123,
                "tags": {
                    "bridge": "yes",
                    "name": "黄河铁路桥",
                    "confirmed_location": "MUST NOT LEAK",
                },
                "geometry": [
                    {"lat": 34.89, "lon": 113.67},
                    {"lat": 34.90, "lon": 113.68},
                ],
                "raw_content": "FULL OSM JSON MUST NOT LEAK",
            },
            {
                "type": "node",
                "id": 456,
                "lat": 34.88,
                "lon": 113.66,
                "tags": {"power": "tower", "bridge": "no"},
            },
        ],
    }


def _sample_count() -> dict[str, Any]:
    return {
        "osm3s": {"timestamp_osm_base": "2026-09-10T00:00:00Z"},
        "elements": [
            {
                "type": "count",
                "id": 0,
                "tags": {"nodes": "2", "ways": "1", "relations": "0", "total": "3"},
            }
        ],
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


def _query(
    *,
    inputs: dict[str, Any] | None = None,
    provider: FakeOsmQueryProvider | None = None,
    ctx: RuntimeContext | None = None,
) -> Observation:
    payload: dict[str, Any] = {"area": "郑州市", "tags": {"bridge": "yes"}}
    if inputs:
        payload.update(inputs)
    runtime = ctx
    engine = provider if provider is not None else FakeOsmQueryProvider()
    if runtime is None:
        runtime = RuntimeContext(extras={"osm_query_provider": engine})
    elif provider is not None:
        runtime.extras["osm_query_provider"] = engine
    return execute(
        "osm_query",
        "query",
        purpose="查询 OSM 要素",
        inputs=payload,
        ctx=runtime,
    )


def _count(
    *,
    inputs: dict[str, Any] | None = None,
    provider: FakeOsmQueryProvider | None = None,
    ctx: RuntimeContext | None = None,
) -> Observation:
    payload: dict[str, Any] = {"area": "郑州市", "tags": {"bridge": "yes"}}
    if inputs:
        payload.update(inputs)
    runtime = ctx
    engine = provider if provider is not None else FakeOsmQueryProvider(_sample_count())
    if runtime is None:
        runtime = RuntimeContext(extras={"osm_query_provider": engine})
    elif provider is not None:
        runtime.extras["osm_query_provider"] = engine
    return execute(
        "osm_query",
        "count",
        purpose="统计 OSM 要素",
        inputs=payload,
        ctx=runtime,
    )


class _FakeHttpResponse:
    def __init__(self, payload: Any) -> None:
        self._body = (
            payload if isinstance(payload, bytes) else __import__("json").dumps(payload).encode("utf-8")
        )

    def read1(self, size: int) -> bytes:
        chunk, self._body = self._body[:size], self._body[size:]
        return chunk

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_empty_inputs_are_missing_input() -> None:
    observation = execute("osm_query", "query", purpose="scaffold", inputs={})
    assert observation.ok is False
    assert observation.error_code == "missing_input"


def test_image_only_is_missing_input() -> None:
    observation = execute(
        "osm_query",
        "query",
        purpose="看图",
        inputs={"current_image": "$current_image"},
        ctx=RuntimeContext(current_image="img_1"),
    )
    assert observation.ok is False
    assert observation.error_code == "missing_input"
    assert observation.error is not None
    assert "不会看图" in observation.error


@pytest.mark.parametrize("invalid", [["primary"], {"any": "primary"}])
def test_osm_tag_error_identifies_key_and_can_be_corrected(invalid: Any) -> None:
    provider = FakeOsmQueryProvider()
    area = {"bbox": [113.62, 34.72, 113.64, 34.74], "area": None}
    failed = _query(inputs={**area, "tags": {"highway": invalid}}, provider=provider)
    assert not failed.ok and failed.error_code == "invalid_input"
    assert "tags['highway']" in failed.error and '"*"' in failed.error
    assert not provider.calls
    fixed = _query(inputs={**area, "tags": {"highway": "*"}}, provider=provider)
    assert fixed.ok and '["highway"]' in provider.calls[-1].ql


def test_injected_client_honors_advertised_null_wildcard_and_reports_nested_value() -> None:
    client = FakeOverpassClient()
    ctx = _ctx(client)
    bbox = [113.62, 34.72, 113.64, 34.74]
    failed = execute("osm_query", "query", purpose="核对道路标签", inputs={
        "bbox": bbox, "tags": {"highway": ["primary"]},
    }, ctx=ctx)
    assert not failed.ok and "tags['highway']" in failed.error
    assert not client.calls
    fixed = execute("osm_query", "query", purpose="查询全部道路", inputs={
        "bbox": bbox, "tags": {"highway": None},
    }, ctx=ctx)
    assert fixed.ok and '["highway"]' in client.calls[-1]


def test_structured_area_and_tags_generate_ql_without_agent_code() -> None:
    provider = FakeOsmQueryProvider()
    observation = _query(provider=provider)
    assert observation.ok is True
    assert observation.result is not None
    assert provider.calls
    ql = provider.calls[-1].ql
    lookup = provider.calls[0].ql
    assert '["name"="郑州市"]' in lookup
    assert '["alt_name"="郑州市"]' in lookup
    assert '["official_name"="郑州市"]' in lookup
    assert '["name:zh"="郑州市"]' in lookup
    assert "area(3600123456)->.searchArea" in ql
    assert observation.result["applied"]["area"]["query"] == "郑州市"
    assert observation.result["applied"]["area"]["name"] == "郑州市"
    assert 'nwr["bridge"="yes"](area.searchArea)' in ql
    assert "out geom 200" in ql
    assert "{{" not in ql
    assert observation.result["applied"]["overpass_ql"] == ql
    assert "overpass_ql" not in observation.result["applied"].get("unused", {})


def test_bbox_uses_overpass_south_west_north_east() -> None:
    provider = FakeOsmQueryProvider()
    observation = _query(
        inputs={"area": None, "bbox": [113.5, 34.7, 113.8, 34.9], "tags": {"bridge": "yes"}},
        provider=provider,
    )
    assert observation.ok is True
    ql = provider.calls[-1].ql
    assert "(34.7,113.5,34.9,113.8)" in ql
    assert observation.result["applied"]["bbox"]["west"] == 113.5
    assert observation.result["applied"]["bbox"]["crs"] == "wgs84"


def test_center_radius_writes_around_filter() -> None:
    provider = FakeOsmQueryProvider()
    observation = _query(
        inputs={
            "area": None,
            "center": {"lat": 34.8, "lon": 113.65},
            "radius_m": 1000,
            "tags": {"bridge": "yes"},
        },
        provider=provider,
    )
    assert observation.ok is True
    ql = provider.calls[-1].ql
    assert "(around:1000,34.8,113.65)" in ql


def test_feature_types_bridge_maps_to_bridge_yes() -> None:
    provider = FakeOsmQueryProvider()
    observation = _query(
        inputs={"tags": None, "feature_types": ["桥梁"]},
        provider=provider,
    )
    assert observation.ok is True
    ql = provider.calls[-1].ql
    assert '["bridge"="yes"]' in ql
    assert observation.result["applied"]["feature_types"] == ["桥梁"]


def test_unmapped_feature_types_are_missing_input() -> None:
    observation = _query(inputs={"feature_types": ["不存在的地物类型xyz"]})
    assert observation.ok is False
    assert observation.error_code == "missing_input"
    assert observation.error is not None
    assert "tags" in observation.error


def test_overpass_ql_is_executed_and_returned() -> None:
    provider = FakeOsmQueryProvider()
    ql = '[out:json][timeout:10];nwr["bridge"="yes"](34.7,113.5,34.9,113.8);out geom;'
    observation = _query(
        inputs={"area": None, "tags": None, "overpass_ql": ql},
        provider=provider,
    )
    assert observation.ok is True
    executed = provider.calls[-1].ql
    assert 'nwr["bridge"="yes"](34.7,113.5,34.9,113.8)' in executed
    assert "[out:json]" in executed
    assert observation.result["applied"]["overpass_ql"] == executed


def test_overpass_ql_without_spatial_is_unsupported() -> None:
    observation = _query(
        inputs={"area": None, "overpass_ql": '[out:json];nwr["bridge"="yes"];out;'},
    )
    assert observation.ok is False
    assert observation.error_code == "unsupported_query"


def test_overpass_turbo_macro_is_unsupported() -> None:
    observation = _query(
        inputs={"area": None, "overpass_ql": "{{bbox}};nwr[bridge];out;"},
    )
    assert observation.ok is False
    assert observation.error_code == "unsupported_query"


def test_query_normalizes_ids_tags_geometry_and_strips_forbidden() -> None:
    provider = FakeOsmQueryProvider()
    observation = _query(provider=provider)
    assert observation.ok is True
    assert observation.result is not None
    elements = observation.result["elements"]
    assert elements[0]["result_id"] == "osm_1"
    assert elements[0]["osm_type"] == "way"
    assert elements[0]["osm_id"] == 123
    assert elements[0]["tags"]["bridge"] == "yes"
    assert elements[0]["geometry"]["type"] == "LineString"
    assert elements[0]["geometry"]["coordinates"][0] == [113.67, 34.89]
    assert elements[1]["geometry"]["type"] == "Point"
    assert observation.result["count"] == 2
    assert observation.result["data_timestamp"] == "2026-09-10T00:00:00Z"
    dumped = str(observation.result)
    assert "MUST NOT LEAK" not in dumped
    keys = _nested_keys(observation.result)
    assert "raw_content" not in keys
    assert "confirmed_location" not in keys


def test_closed_area_ways_and_road_loops_preserve_their_geometry_for_filters() -> None:
    ring = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
    tags = [
        {"building": "yes", "area": "yes"}, {"building": "school"}, {"highway": "residential"},
        {"building": "yes", "area": "no"}, {"building": "yes"},
    ]
    elements = [
        {"type": "way", "id": i + 1, "tags": tag, "geometry": [
            {"lon": lon, "lat": lat} for lon, lat in (ring if i < 4 else ring[:-1])
        ]}
        for i, tag in enumerate(tags)
    ]
    observation = _query(
        inputs={"area": None, "bbox": [0, 0, 1, 1], "tags": {"building": "*"}},
        provider=FakeOsmQueryProvider({"elements": elements}),
    )
    assert observation.ok and observation.result is not None
    assert [way["geometry"]["type"] for way in observation.result["elements"]] == [
        "Polygon", "Polygon", "LineString", "LineString", "LineString",
    ]
    filtered = execute("spatial_filter", "geometry_filter", purpose="查找包含中心点的面",
                       inputs={"source_result": observation.result, "relation": "contains", "geometry": [.5, .5]})
    assert filtered.ok and filtered.result is not None
    assert filtered.result["kept"] == 2


def test_count_ignores_undeclared_overpass_ql() -> None:
    observation = execute(
        "osm_query",
        "count",
        purpose="未声明字段",
        inputs={"overpass_ql": '[out:json];nwr["bridge"="yes"](34.7,113.5,34.9,113.8);out count;'},
        ctx=RuntimeContext(extras={"osm_query_provider": FakeOsmQueryProvider(_sample_count())}),
    )
    assert observation.ok is False
    assert observation.error_code == "missing_input"


def test_count_uses_out_count() -> None:
    provider = FakeOsmQueryProvider(_sample_count())
    observation = _count(provider=provider)
    assert observation.ok is True
    assert observation.result is not None
    ql = provider.calls[-1].ql
    assert "out count;" in ql
    assert observation.result["count"] == 3
    assert observation.result["data_timestamp"] == "2026-09-10T00:00:00Z"
    assert any("不代表现实世界完整数量" in item for item in observation.result["assumptions"])


def test_count_source_result_is_local_and_group_by_works() -> None:
    source = {
        "operation": "query",
        "elements": [
            {"osm_type": "way", "osm_id": 1, "tags": {"bridge": "yes"}},
            {"osm_type": "way", "osm_id": 2, "tags": {"bridge": "yes"}},
            {"osm_type": "node", "osm_id": 3, "tags": {"bridge": "no"}},
        ],
        "data_timestamp": "2026-09-10T00:00:00Z",
    }
    observation = execute(
        "osm_query",
        "count",
        purpose="本地统计",
        inputs={"source_result": source, "group_by": "bridge"},
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["count"] == 3
    assert observation.result["applied"]["provider"] == "local"
    groups = {item["bridge"]: item["count"] for item in observation.result["groups"]}
    assert groups == {"yes": 2, "no": 1}
    assert observation.result["data_timestamp"] == "2026-09-10T00:00:00Z"


@pytest.mark.parametrize(("payload", "total"), [
    ({"generator": "Overpass"}, None),
    ({"elements": []}, None),
    ({"elements": [{"type": "count", "tags": {"total": "0"}}]}, 0),
    ({"elements": [{"type": "count", "tags": {"ways": "2", "nodes": "1", "relations": "0"}}]}, 3),
    ({"elements": [{"type": "count", "tags": {"ways": "2"}}]}, None),
    ({"elements": [{"type": "count", "tags": {"total": "unknown"}}]}, None),
    ({"elements": [{"type": "count", "tags": {"total": "0", "ways": "2", "nodes": "0", "relations": "0"}}]}, None),
])
def test_remote_count_requires_complete_evidence(payload, total) -> None:
    modern = _count(provider=FakeOsmQueryProvider(payload))
    legacy = execute("osm_query", "count", purpose="计数",
                     inputs={"bbox": [0, 0, 1, 1], "tags": {"highway": "*"}}, ctx=_ctx(FakeOverpassClient(payload)))
    for observed in (modern, legacy):
        if total is None:
            assert not observed.ok and observed.error_code == "provider_error"
        else:
            assert observed.ok and observed.result["count"] == total


def test_default_provider_groups_all_tags_after_named_area_resolution() -> None:
    provider = FakeOsmQueryProvider(_sample_elements())
    counted = _count(inputs={"tags": {"bridge": "*"}, "group_by": ["bridge"]}, provider=provider)
    assert counted.ok and counted.result["count"] == 2
    assert counted.result["groups"] == [{"count": 1, "bridge": "yes"}, {"count": 1, "bridge": "no"}]
    assert provider.calls[-1].ql.endswith(f"out tags {osm_mod._LIMIT_MAX + 1};")


@pytest.mark.parametrize(("payload", "code"), [
    ({"elements": [{"type": "way"}] * 4}, "needs_acquisition"),
    ({"elements": [{"type": "count", "tags": {"total": "3"}}]}, "provider_error"),
    ({"elements": [], "remark": "runtime error: timed out"}, "provider_error"),
])
def test_grouped_count_rejects_incomplete_tag_data(monkeypatch, payload, code) -> None:
    monkeypatch.setattr(osm_mod, "_LIMIT_MAX", 3)
    counted = _count(inputs={"group_by": "highway"}, provider=FakeOsmQueryProvider(payload))
    assert not counted.ok and counted.error_code == code


@pytest.mark.parametrize("persistent_store", [True, False])
def test_count_resolves_only_the_named_osm_result(persistent_store: bool) -> None:
    older = {"elements": [{"tags": {"highway": "residential"}}] * 2}
    latest = {"elements": [{"tags": {"highway": "primary"}}]}
    ctx = RuntimeContext(previous_tool_result=latest)
    if persistent_store:
        ctx.result_store = InMemoryResultStore()
        result_id = ctx.result_store.put("osm_processed", older)
    else:
        result_id = "osm_processed_0001"
        ctx.extras["osm_results"] = {result_id: older}
    for reference in (result_id, {"result_id": result_id}):
        counted = _count(inputs={"source_result": reference}, ctx=ctx)
        assert counted.ok and counted.result["count"] == 2
    previous = _count(inputs={"source_result": "$previous_tool_result"}, ctx=ctx)
    assert previous.ok and previous.result["count"] == 1
    missing = _count(inputs={"source_result": "osm_missing"}, ctx=ctx)
    assert not missing.ok and missing.error_code == "missing_input"


def test_count_previous_tool_result_reference() -> None:
    previous = {
        "elements": [
            {"osm_type": "way", "osm_id": 1, "tags": {"bridge": "yes"}},
            {"osm_type": "way", "osm_id": 2, "tags": {"bridge": "yes"}},
        ]
    }
    observation = execute(
        "osm_query",
        "count",
        purpose="引用上一轮",
        inputs={"source_result": "$previous_tool_result"},
        ctx=RuntimeContext(previous_tool_result=previous),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["count"] == 2
    assert observation.result["applied"]["provider"] == "local"


def test_allow_real_api_false_without_provider_is_unavailable() -> None:
    observation = execute(
        "osm_query",
        "query",
        purpose="闸门",
        inputs={"area": "郑州市", "tags": {"bridge": "yes"}},
        ctx=RuntimeContext(),
    )
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"
    assert observation.error is not None
    assert "ALLOW_REAL_TOOL_API" in observation.error


def test_overpass_http_posts_ql(monkeypatch: Any) -> None:
    calls: list[Any] = []

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        calls.append(request)
        body = request.data.decode("utf-8") if isinstance(request.data, bytes) else ""
        params = parse_qs(body)
        assert "data" in params
        assert request.get_header("User-agent") == "geoagent-dataset/1.0 (osm_query; test)"
        ql = params["data"][0]
        if '["boundary"="administrative"]' in ql:
            return _FakeHttpResponse(
                {
                    "elements": [
                        {
                            "type": "area",
                            "id": 3600123456,
                            "tags": {
                                "name": "郑州市",
                                "boundary": "administrative",
                                "admin_level": "5",
                            },
                        }
                    ]
                }
            )
        assert '["bridge"="yes"]' in ql
        return _FakeHttpResponse(_sample_elements())

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_ENDPOINT", "https://127.0.0.1:12345/api/interpreter")
    monkeypatch.setenv("ALLOW_CUSTOM_TOOL_ENDPOINTS", "true")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_USER_AGENT", "geoagent-dataset/1.0 (osm_query; test)")
    monkeypatch.setattr(osm_mod.urllib.request, "urlopen", fake_urlopen)

    observation = execute(
        "osm_query",
        "query",
        purpose="HTTP",
        inputs={"area": "郑州市", "tags": {"bridge": "yes"}},
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert calls
    assert observation.result["applied"]["provider"] == "overpass"
    assert observation.result["elements"][0]["osm_id"] == 123
    assert any("WGS84" in item for item in observation.result["assumptions"])


def test_admin_lookup_and_feature_query_share_overpass_deadline(monkeypatch: Any) -> None:
    now = [16.0]
    calls = []
    monkeypatch.setattr(osm_mod.time, "monotonic", lambda: now[0])
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("OSM_QUERY_TIMEOUT_SEC", "25")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_ENDPOINT", "https://overpass-api.de/api/interpreter")

    def reply(url, *, body, timeout_sec, **kwargs):
        ql = parse_qs(body.decode())["data"][0]
        calls.append((timeout_sec, ql))
        if len(calls) == 1:
            assert '[timeout:25]' in ql and timeout_sec == 30
            now[0] += 26
            return {"elements": [{"type": "area", "id": 3600123456,
                                   "tags": {"name": "郑州市", "boundary": "administrative", "admin_level": "5"}}]}
        assert '[timeout:18]' in ql and timeout_sec == 18
        now[0] += timeout_sec
        raise osm_mod.EngineUnavailableError("busy", "timeout")

    monkeypatch.setattr(osm_mod, "_http_post_json", reply)
    token = current_call.set(CallControl(deadline=60.0))
    try:
        obs = execute("osm_query", "query", purpose="聚合预算", inputs={"area": "郑州市", "tags": {"highway": "primary"}})
    finally:
        current_call.reset(token)
    assert not obs.ok and obs.error_code == "timeout"
    assert len(calls) == 2 and now[0] == 60


def _public_overpass_provider(**kwargs: Any) -> osm_mod.OverpassProvider:
    settings: dict[str, Any] = {"retry_attempts": 1}
    settings.update(kwargs)
    return osm_mod.OverpassProvider(
        endpoints=osm_mod._DEFAULT_ENDPOINTS,
        user_agent="geoagent-dataset/1.0 (osm_query; test)",
        timeout_sec=25,
        **settings,
    )


def test_overpass_asks_next_public_server_after_502(monkeypatch: Any) -> None:
    hosts: list[str] = []

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        host = urlparse(request.full_url).hostname or ""
        hosts.append(host)
        if host == "overpass-api.de":
            raise urllib.error.HTTPError(request.full_url, 502, "busy", hdrs=None, fp=None)
        return _FakeHttpResponse(_sample_elements())

    monkeypatch.setattr(osm_mod.urllib.request, "urlopen", fake_urlopen)
    payload = _public_overpass_provider().query(
        OsmQueryRequest(ql='[out:json];way["bridge"="yes"];out geom;', timeout_sec=25, operation="query")
    )
    assert hosts == ["overpass-api.de", "overpass.private.coffee"]
    assert payload["elements"][0]["id"] == 123


def test_incomplete_overpass_response_advances_once_to_next_mirror(monkeypatch):
    first = _FakeHttpResponse({"elements": []})
    first.length = 300  # The JSON prefix happens to parse, but the HTTP body was cut short.
    responses = [first, _FakeHttpResponse(_sample_elements())]
    hosts = []

    def urlopen(request, timeout):
        hosts.append(urlparse(request.full_url).hostname)
        return responses.pop(0)

    monkeypatch.setattr(osm_mod.urllib.request, "urlopen", urlopen)
    result = _public_overpass_provider().query(OsmQueryRequest(
        ql='[out:json][timeout:25];way["highway"];out geom;', timeout_sec=25, operation="query",
    ))
    assert result["elements"][0]["id"] == 123
    assert hosts == ["overpass-api.de", "overpass.private.coffee"]


@pytest.mark.parametrize(("budget_sec", "mirror_sec"), [(12, 4), (60, 8)])
def test_slow_public_overpass_mirror_preserves_time_for_next_mirror(
    monkeypatch: Any, budget_sec: int, mirror_sec: int,
) -> None:
    now = [0.0]
    calls = []
    monkeypatch.setattr(osm_mod.time, "monotonic", lambda: now[0])

    def fake_urlopen(request, timeout):
        host = urlparse(request.full_url).hostname
        calls.append((host, timeout))
        if host == "overpass-api.de":
            now[0] += timeout
            raise TimeoutError()
        return _FakeHttpResponse(_sample_elements())

    monkeypatch.setattr(osm_mod.urllib.request, "urlopen", fake_urlopen)
    control = CallControl()
    payload = _public_overpass_provider(total_timeout_sec=budget_sec, call_control=control).query(
        OsmQueryRequest(ql='[out:json][timeout:25];way["highway"];out geom;', timeout_sec=25, operation="query")
    )
    assert calls == [("overpass-api.de", mirror_sec), ("overpass.private.coffee", mirror_sec)]
    assert payload["elements"][0]["id"] == 123
    diagnostics = control.transport_diagnostics()
    assert diagnostics["endpoint_attempt_count"] == 2 and diagnostics["call_retry_count"] == 0
    assert [(a["elapsed_ms"], a["outcome"]) for a in diagnostics["attempts"]] == [
        (mirror_sec * 1000, "error"), (0, "success"),
    ]


def test_mcp_osm_reports_public_mirror_failures_across_retry_rounds(monkeypatch: Any, tmp_path) -> None:
    def fake_urlopen(request, timeout):
        host = urlparse(request.full_url).hostname
        if host == "overpass.private.coffee":
            raise ssl.SSLEOFError()
        status = 502 if host == "overpass-api.de" else 504
        raise urllib.error.HTTPError(request.full_url, status, "busy", None, None)

    monkeypatch.setattr(osm_mod.urllib.request, "urlopen", fake_urlopen)
    session = McpSession(workspace_dir=tmp_path)
    session.ctx.extras["osm_query_provider"] = _public_overpass_provider(retry_attempts=2, sleep=lambda _delay: None)
    result = session.call(
        "osm_query__query",
        {"purpose": "验证默认镜像的失败证据", "bbox": [13.400, 52.510, 13.401, 52.511], "tags": {"highway": "*"}},
    )
    assert result["ok"] is False
    expected_failures = [
        ("overpass-api.de", "provider_error", 502),
        ("overpass.private.coffee", "tls_eof", None),
        ("maps.mail.ru", "provider_error", 504),
    ]
    assert [
        (attempt["endpoint_host"], attempt["error_code"], attempt.get("http_status"))
        for attempt in result["diagnostics"]["attempts"]
    ] == expected_failures * 2


def test_overpass_retries_after_every_server_is_busy(monkeypatch: Any) -> None:
    hosts: list[str] = []
    delays: list[float] = []

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        host = urlparse(request.full_url).hostname or ""
        hosts.append(host)
        if len(hosts) >= 8 and host == "overpass.private.coffee":
            return _FakeHttpResponse(_sample_elements())
        raise urllib.error.HTTPError(request.full_url, 502, "busy", hdrs=None, fp=None)

    monkeypatch.setattr(osm_mod.urllib.request, "urlopen", fake_urlopen)
    payload = _public_overpass_provider(retry_attempts=3, sleep=delays.append).query(
        OsmQueryRequest(ql="busy", timeout_sec=25, operation="query")
    )
    assert hosts == [
        "overpass-api.de",
        "overpass.private.coffee",
        "maps.mail.ru",
        "overpass-api.de",
        "overpass.private.coffee",
        "maps.mail.ru",
        "overpass-api.de",
        "overpass.private.coffee",
    ]
    assert delays == [15.0, 30.0]
    assert payload["elements"][0]["id"] == 123


def test_overpass_skips_retry_when_backoff_cannot_fit_remaining_budget(monkeypatch: Any) -> None:
    hosts = []
    delays = []

    def fake_urlopen(request, timeout):
        hosts.append(urlparse(request.full_url).hostname)
        raise urllib.error.HTTPError(request.full_url, 502, "busy", None, None)

    monkeypatch.setattr(osm_mod.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(osm_mod.EngineUnavailableError):
        _public_overpass_provider(retry_attempts=3, total_timeout_sec=10, sleep=delays.append).query(
            OsmQueryRequest(ql="busy", timeout_sec=25, operation="query")
        )
    assert hosts == ["overpass-api.de", "overpass.private.coffee", "maps.mail.ru"]
    assert not delays


def test_overpass_stops_on_query_syntax_error(monkeypatch: Any) -> None:
    hosts: list[str] = []

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        host = urlparse(request.full_url).hostname or ""
        hosts.append(host)
        raise urllib.error.HTTPError(request.full_url, 400, "bad", hdrs=None, fp=None)

    monkeypatch.setattr(osm_mod.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(osm_mod.EngineUnavailableError, match="HTTP 400"):
        _public_overpass_provider(retry_attempts=3, sleep=lambda _delay: None).query(
            OsmQueryRequest(ql="bad", timeout_sec=25, operation="query")
        )
    assert hosts == ["overpass-api.de"]


def test_overpass_reports_all_three_servers_when_each_is_busy(monkeypatch: Any) -> None:
    hosts: list[str] = []

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        host = urlparse(request.full_url).hostname or ""
        hosts.append(host)
        raise urllib.error.HTTPError(request.full_url, 502, "busy", hdrs=None, fp=None)

    monkeypatch.setattr(osm_mod.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(osm_mod.EngineUnavailableError, match="maps.mail.ru"):
        _public_overpass_provider().query(
            OsmQueryRequest(ql="busy", timeout_sec=25, operation="query")
        )
    assert hosts == ["overpass-api.de", "overpass.private.coffee", "maps.mail.ru"]


def test_near_routes_each_actual_tile_and_respects_explicit_endpoint(monkeypatch):
    sent = []

    def capture(endpoint, **kwargs):
        sent.append(endpoint)
        return _sample_elements()

    monkeypatch.setattr(osm_mod, "_http_post_json", capture)
    monkeypatch.setattr(osm_mod, "_load_dotenv", lambda: None)
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_DRESEL", "true")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_ENDPOINT", "")
    provider = osm_mod._resolve_provider(None)
    berlin = osm_mod.BBox(13.38, 52.51, 13.40, 52.53)
    tokyo = osm_mod.BBox(139.75, 35.67, 139.78, 35.69)
    antarctica = osm_mod.BBox(0, -80, 1, -79)
    for tile in (berlin, tokyo, antarctica):
        provider.query(OsmQueryRequest("query", 25, "near", tile_bbox=tile))
    assert sent == [osm_mod.DRESEL_ENDPOINTS["europe"], osm_mod.DRESEL_ENDPOINTS["asia"],
                    osm_mod._DEFAULT_ENDPOINTS[0]]

    explicit = osm_mod._DEFAULT_ENDPOINTS[-1]
    monkeypatch.setenv("OSM_QUERY_OVERPASS_ENDPOINT", explicit)
    provider = osm_mod._resolve_provider(None)
    provider.query(OsmQueryRequest("query", 25, "near", tile_bbox=berlin))
    assert sent[-1] == explicit


def test_overpass_cancellation_prevents_failover(monkeypatch: Any) -> None:
    control = CallControl()
    hosts = []

    def disconnected(request, timeout):
        hosts.append(urlparse(request.full_url).hostname)
        control.cancelled.set()
        raise ConnectionResetError()

    monkeypatch.setattr(osm_mod.urllib.request, "urlopen", disconnected)
    with pytest.raises(osm_mod.EngineUnavailableError) as stopped:
        _public_overpass_provider(call_control=control).query(OsmQueryRequest("ql", 25, "query"))
    assert stopped.value.error_code == "cancelled"
    assert hosts == ["overpass-api.de"]


def test_overpass_deadline_stops_trickling_response(monkeypatch: Any) -> None:
    now = [0.0]
    monkeypatch.setattr(osm_mod.time, "monotonic", lambda: now[0])

    class Trickle(_FakeHttpResponse):
        def read1(self, size):
            now[0] += 1.0
            return b" "

    monkeypatch.setattr(osm_mod.urllib.request, "urlopen", lambda *args, **kwargs: Trickle(b""))
    with pytest.raises(osm_mod.EngineUnavailableError) as stopped:
        _public_overpass_provider(total_timeout_sec=3).query(OsmQueryRequest("ql", 25, "query"))
    assert stopped.value.error_code == "timeout"
    assert now[0] == 3


@pytest.mark.parametrize(
    ("bbox", "regional_url", "regional_fails"),
    [
        ([13.400, 52.510, 13.401, 52.511], "https://ovp.dresel.systems/api/interpreter", True),
        ([139.7665, 35.6808, 139.7680, 35.6817], "https://ovp.dresel.systems/api-as/interpreter", False),
    ],
    ids=["berlin-http-error", "tokyo-empty-result"],
)
def test_osm_mcp_uses_regional_endpoint_then_falls_back_to_globals(
    monkeypatch: Any, tmp_path: Any, bbox: list[float], regional_url: str, regional_fails: bool,
) -> None:
    requests: list[str] = []

    def fake_urlopen(request: Any, timeout: float) -> _FakeHttpResponse:
        requests.append(request.full_url)
        if request.full_url == regional_url:
            if regional_fails:
                raise urllib.error.HTTPError(request.full_url, 502, "busy", None, None)
            return _FakeHttpResponse({"elements": []})
        return _FakeHttpResponse(_sample_elements())

    monkeypatch.setattr(osm_mod, "_load_dotenv", lambda: None)
    monkeypatch.setattr(osm_mod.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_ENDPOINT", "")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_DRESEL", "true")

    payload = McpSession(workspace_dir=tmp_path).call(
        "osm_query__query", {"purpose": "验证区域道路查询", "bbox": bbox, "tags": {"highway": "*"}},
    )

    assert payload["ok"] is True
    assert payload["result"]["elements"]
    assert requests == [regional_url, osm_mod._DEFAULT_ENDPOINTS[0]]


@pytest.mark.parametrize(
    ("bbox", "regional_path"),
    [
        ([-74.0060, 40.7126, -74.0050, 40.7134], "/api-na/interpreter"),
        ([-90.5157, 14.6396, -90.5128, 14.6421], "/api-ca/interpreter"),
        ([-46.6347, -23.5509, -46.6332, -23.5499], "/api-sa/interpreter"),
        ([36.8202, -1.2864, 36.8212, -1.2855], "/api-af/interpreter"),
        ([151.2088, -33.8697, 151.2102, -33.8684], "/api-oc/interpreter"),
    ],
    ids=["new-york", "guatemala-city", "sao-paulo", "nairobi", "sydney"],
)
def test_osm_mcp_returns_roads_from_covering_regional_endpoint(
    monkeypatch: Any, tmp_path: Any, bbox: list[float], regional_path: str,
) -> None:
    requests: list[str] = []

    def fake_urlopen(request: Any, timeout: float) -> _FakeHttpResponse:
        requests.append(request.full_url)
        return _FakeHttpResponse(_sample_elements())

    monkeypatch.setattr(osm_mod, "_load_dotenv", lambda: None)
    monkeypatch.setattr(osm_mod.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_ENDPOINT", "")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_DRESEL", "true")

    payload = McpSession(workspace_dir=tmp_path).call(
        "osm_query__query", {"purpose": "验证区域道路查询", "bbox": bbox, "tags": {"highway": "*"}},
    )

    assert payload["ok"] is True
    assert payload["result"]["elements"]
    assert requests == [f"https://ovp.dresel.systems{regional_path}"]


@pytest.mark.parametrize(
    ("operation", "lat", "lon", "radius", "filters", "regional_path"),
    [
        ("query", 6.9314456, 79.8460198, 200, {"tags": {"highway": "*"}}, "/api-as/interpreter"),
        ("query", 13.4779157, -88.1746834, 300, {"tags": {"name": "Iglesia El Calvario"}}, "/api-ca/interpreter"),
        ("count", 13.4779157, -88.1746834, 300, {"tags": {"amenity": "place_of_worship"}}, "/api-ca/interpreter"),
        ("crossings", 6.9314456, 79.8460198, 200, {"line_tags": {"railway": "rail"}}, "/api-as/interpreter"),
    ],
    ids=["colombo-road", "san-miguel-church", "count-in-circle", "crossings-in-circle"],
)
def test_mcp_routes_circle_to_regional_endpoint_without_changing_ql(
    monkeypatch, tmp_path, operation, lat, lon, radius, filters, regional_path,
):
    sent = []

    def fake_urlopen(request, timeout):
        ql = parse_qs(request.data.decode("ascii"))["data"][0]
        sent.append((request.full_url, ql))
        if operation == "count":
            return _FakeHttpResponse({"elements": [{"type": "count", "tags": {"total": "1"}}]})
        return _FakeHttpResponse(_sample_elements())

    monkeypatch.setattr(osm_mod, "_load_dotenv", lambda: None)
    monkeypatch.setattr(osm_mod.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_ENDPOINT", "")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_DRESEL", "true")
    center = {"lat": lat, "lon": lon}
    # count exposes the circle via area, while query and crossings also accept center/radius_m.
    scope = {"area": {**center, "radius_m": radius}} if operation == "count" else {"center": center, "radius_m": radius}
    receipt = McpSession(workspace_dir=tmp_path).call(
        f"osm_query__{operation}", {"purpose": "核对圆形查询的区域端点和原始范围", **scope, **filters},
    )
    assert receipt["ok"], receipt["error"]
    assert len(sent) == 1
    url, ql = sent[0]
    assert url == f"https://ovp.dresel.systems{regional_path}"
    assert f"(around:{radius},{lat},{lon})" in ql


@pytest.mark.parametrize(
    ("lat", "lon", "radius"),
    [(6.9314456, 79.8460198, 2_000_000), (0.0, 179.9999, 1000), (89.9999, 10.0, 1000)],
    ids=["extends-beyond-covered-region", "crosses-date-line", "includes-pole"],
)
def test_uncovered_circle_uses_global_endpoints(monkeypatch, lat, lon, radius):
    monkeypatch.setenv("OSM_QUERY_OVERPASS_ENDPOINT", "")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_DRESEL", "true")
    scope = osm_mod.QueryScope(kind="around_point", center=osm_mod.GeoPoint(lat, lon), radius_m=radius)
    assert osm_mod._overpass_endpoints(scope) == osm_mod._DEFAULT_ENDPOINTS


@pytest.mark.parametrize(
    "bbox",
    [None, [0.0, -80.0, 1.0, -79.0], [13.400, 35.6808, 139.7680, 52.511]],
    ids=["unscoped", "outside-coverage", "cross-region"],
)
def test_regional_overpass_preserves_global_defaults_outside_coverage(monkeypatch: Any, bbox: list[float] | None) -> None:
    monkeypatch.setenv("OSM_QUERY_OVERPASS_ENDPOINT", "")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_DRESEL", "true")
    scope = osm_mod.QueryScope(kind="bbox", bbox=osm_mod.BBox(*bbox)) if bbox is not None else None

    assert osm_mod._overpass_endpoints(scope) == osm_mod._DEFAULT_ENDPOINTS


@pytest.mark.parametrize("scope", [
    osm_mod.QueryScope(kind="bbox", bbox=osm_mod.BBox(13.400, 52.510, 13.401, 52.511)),
    osm_mod.QueryScope(kind="around_point", center=osm_mod.GeoPoint(52.51, 13.4), radius_m=200),
])
def test_regional_overpass_is_opt_in_and_explicit_endpoint_overrides_it(monkeypatch: Any, scope) -> None:
    monkeypatch.setenv("OSM_QUERY_OVERPASS_ENDPOINT", "")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_DRESEL", "false")
    assert osm_mod._overpass_endpoints(scope) == osm_mod._DEFAULT_ENDPOINTS

    explicit = osm_mod._DEFAULT_ENDPOINTS[-1]
    monkeypatch.setenv("OSM_QUERY_OVERPASS_DRESEL", "true")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_ENDPOINT", explicit)
    assert osm_mod._overpass_endpoints(scope) == (explicit,)


def test_custom_overpass_endpoint_requires_explicit_opt_in(monkeypatch: Any) -> None:
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("ALLOW_CUSTOM_TOOL_ENDPOINTS", "false")
    monkeypatch.setenv(
        "OSM_QUERY_OVERPASS_ENDPOINT",
        "https://overpass.example.test/api/interpreter",
    )
    observation = execute(
        "osm_query",
        "query",
        purpose="拒绝未批准端点",
        inputs={"bbox": [113.5, 34.7, 113.8, 34.9], "tags": {"bridge": "yes"}},
        ctx=RuntimeContext(),
    )
    assert observation.ok is False
    assert observation.error_code == "invalid_provider"


def test_active_area_context_default() -> None:
    provider = FakeOsmQueryProvider()
    observation = _query(
        inputs={"area": "$active_area"},
        provider=provider,
        ctx=RuntimeContext(active_area="郑州市", extras={}),
    )
    assert observation.ok is True
    ql = provider.calls[-1].ql
    assert "area(3600123456)->.searchArea" in ql


def test_return_geometry_false_uses_out_tags() -> None:
    provider = FakeOsmQueryProvider()
    observation = _query(inputs={"return_geometry": False}, provider=provider)
    assert observation.ok is True
    assert "out tags 200" in provider.calls[-1].ql
    assert "geometry" not in observation.result["elements"][0]


def test_overpass_ql_caps_timeout(monkeypatch: Any) -> None:
    monkeypatch.setenv("OSM_QUERY_TIMEOUT_SEC", "25")
    provider = FakeOsmQueryProvider()
    observation = _query(
        inputs={
            "area": None,
            "overpass_ql": '[out:json][timeout:90];nwr["bridge"="yes"](34.7,113.5,34.9,113.8);out;',
        },
        provider=provider,
    )
    assert observation.ok is True
    assert "[timeout:25]" in provider.calls[-1].ql
    assert "[timeout:90]" not in provider.calls[-1].ql


def test_structured_unused_when_overpass_ql_present() -> None:
    provider = FakeOsmQueryProvider()
    observation = _query(
        inputs={
            "area": "郑州市",
            "tags": {"bridge": "yes"},
            "overpass_ql": '[out:json];nwr["railway"](34.7,113.5,34.9,113.8);out geom;',
        },
        provider=provider,
    )
    assert observation.ok is True
    unused = observation.result["applied"]["unused"]
    assert unused["area"] == "郑州市"
    assert unused["tags"] == {"bridge": "yes"}
    assert '["railway"]' in provider.calls[-1].ql
