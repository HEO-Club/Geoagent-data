"""Exercise the JSON-RPC cancellation and deadline paths without external services."""

import asyncio
import json
import socket
from http.client import RemoteDisconnected
from io import BytesIO
from threading import Event, RLock
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.parse import urlparse

import pytest
from mcp import Client

from tool._call_control import CallControl, current_call
from tool.contract import Observation
from tool.mcp import server
from tool.mcp.session import McpSession


@pytest.mark.parametrize(("name", "limit_key", "args"), [
    ("satellite_imagery_query__retrieve", "SATELLITE_QUERY_TIMEOUT_SEC",
     {"area": {"bbox": [13.36, 52.50, 13.43, 52.54]}}),
    ("satellite_imagery_compare__compare_time", "SATELLITE_COMPARE_TIMEOUT_SEC",
     {"area": {"bbox": [13.36, 52.50, 13.43, 52.54]}, "times": ["2023", "2024"]}),
])
def test_satellite_deadline_reports_active_stage_and_cancels_worker(name, limit_key, args, tmp_path, monkeypatch):
    monkeypatch.setattr(server, limit_key, 0.25)
    ended = Event()

    def dispatch(tool, op, **kwargs):
        control = current_call.get()
        control.provider_stage = "preview"
        if control.cancelled.wait(3):
            ended.set()
        return Observation(ok=True, result={})

    session = McpSession(workspace_dir=tmp_path, dispatcher=dispatch)

    async def check():
        payload, images = await server._call_tool(session, asyncio.Lock(), name, {"purpose": "test", **args})
        assert (payload["error_code"], payload["diagnostics"]["stage"], images) == ("timeout", "preview", [])
        assert await asyncio.to_thread(ended.wait, 1)
        assert not session.step_results

    asyncio.run(check())


@pytest.mark.parametrize("stop", ["cancel", "timeout"])
def test_mcp_stops_worker_and_serializes_late_completion(stop, tmp_path, monkeypatch):
    entered, interrupted, release, next_call = (Event() for _ in range(4))

    class DelayedOverpass:
        name = "overpass"

        def query(self, ql):
            if not entered.is_set():
                entered.set()
                if current_call.get().cancelled.wait(3):
                    interrupted.set()
                release.wait(3)
            else:
                next_call.set()
            return {"elements": [{"type": "node", "id": 1, "lat": 10, "lon": 10}]}

    session = McpSession(workspace_dir=tmp_path)
    lock = RLock()
    session.ctx.extras.update(overpass_client=DelayedOverpass(), _serpapi_lock=lock)
    if stop == "timeout":
        monkeypatch.setattr(server, "OSM_CALL_BUDGET_SECONDS", 0.3)

    async def check():
        async with Client(server.create_server(session), mode="legacy") as client:
            tags = {"highway": "primary"} if stop == "cancel" else {"waterway": "river"}
            args = {"purpose": "slow", "area": {"bbox": [9, 9, 11, 11]}, "tags": tags}
            first = asyncio.create_task(client.call_tool("osm_query__query", args))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                if stop == "cancel":
                    first.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await first
                else:
                    result = await asyncio.wait_for(first, 2)
                    payload = json.loads(result.content[0].text)
                    assert payload["error_code"] == "timeout"
                    assert payload["diagnostics"]["stage"] == "query"
                assert await asyncio.to_thread(interrupted.wait, 2)
                second = asyncio.create_task(client.call_tool("osm_query__query", {**args, "purpose": "next"}))
                assert not await asyncio.to_thread(next_call.wait, 0.04)
            finally:
                release.set()
            result = await asyncio.wait_for(second, 2)
            payload = json.loads(result.content[0].text)
            assert payload["ok"], payload
            assert list(session.step_results.values()) == [payload["result"]]
            assert session.ctx.result_store.list_ids() == [payload["result"]["result_id"]]
            assert session.ctx.extras["_serpapi_lock"] is lock

    asyncio.run(check())


def test_result_store_cancellation_before_atomic_publish(tmp_path, monkeypatch):
    from tool.runtime import result_store
    store = result_store.FilesystemResultStore(tmp_path)
    control = CallControl()
    monkeypatch.setattr(result_store.os, "fsync", lambda fd: control.cancelled.set())
    token = current_call.set(control)
    try:
        with pytest.raises(InterruptedError):
            store.put("osm", {"elements": []})
    finally:
        current_call.reset(token)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("tool_name", ["osm_query__query", "map_layer_query__load_layer"])
def test_deadline_includes_session_lock_queue(tmp_path, monkeypatch, tool_name):
    session = McpSession(workspace_dir=tmp_path)
    monkeypatch.setattr(server, "OSM_CALL_BUDGET_SECONDS", 0.03)
    monkeypatch.setenv("MAP_LAYER_TIMEOUT_SEC", "0.03")

    class CountingLock(asyncio.Lock):
        acquisitions = 0

        async def acquire(self):
            self.acquisitions += 1
            return await super().acquire()

    async def check():
        lock = CountingLock()
        async with lock:
            payload, _ = await server._call_tool(session, lock, tool_name, {
                "purpose": "queued", "bbox": [9, 9, 11, 11], "tags": {"highway": "primary"},
            })
        assert payload["error_code"] == "timeout"
        assert payload["diagnostics"]["stage"] == "queue"
        assert session.step_index == 0
        assert lock.acquisitions == 2  # Held by this test, then awaited by the original request.

    asyncio.run(check())


@pytest.mark.parametrize("blocked_stage", ["scope_geocode", "get_map"])
def test_map_outer_deadline_identifies_blocked_request_without_late_result(tmp_path, monkeypatch, blocked_stage):
    from tool.map_layer_query import _layers

    monkeypatch.setenv("MAP_LAYER_TIMEOUT_SEC", "0.4")
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("MAP_LAYER_PROVIDER", "terrestris")
    monkeypatch.setenv("MAP_LAYER_WMS_ENDPOINT", "https://maps.example.invalid/service")
    monkeypatch.setenv("MAP_LAYER_WFS_ENDPOINT", "")
    monkeypatch.setenv("MAP_LAYER_WMS_LAYERS", "")
    monkeypatch.setattr(_layers, "_MAP_RETRY_DELAY_SEC", 0)
    entered, release = Event(), Event()
    calls = []

    def geocode(*args, **kwargs):
        calls.append("geocode")
        entered.set()
        release.wait(3)
        return _layers.GeoPoint(52.5, 13.4), None, {}

    class StalledBody(BytesIO):
        def read1(self, size):
            entered.set()
            release.wait(3)
            return b""

    def get(request, timeout):
        calls.append("get")
        if len(calls) == 1:
            raise RemoteDisconnected("simulated interruption before response")
        return StalledBody()

    monkeypatch.setattr(_layers, "_geocode_place_name", geocode)
    monkeypatch.setattr(_layers.urllib.request, "urlopen", get)
    session = McpSession(workspace_dir=tmp_path)
    area = "Berlin" if blocked_stage == "scope_geocode" else {"bbox": [13.3, 52.4, 13.5, 52.6]}

    async def check():
        lock = asyncio.Lock()
        task = asyncio.create_task(server._call_tool(session, lock, "map_layer_query__load_layer", {
            "purpose": "verify map deadline", "area": area, "layers": ["roads"],
        }))
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            payload, images = await asyncio.wait_for(task, 1)
            assert payload["error_code"] == "timeout" and not images
            diagnostics = payload["diagnostics"]
            assert diagnostics["stage"] == blocked_stage
            if blocked_stage == "get_map":
                assert diagnostics["layer"] == "roads" and diagnostics["retry_count"] == 1
                assert diagnostics["endpoint_host"] == "maps.example.invalid"
                assert diagnostics["transport_stage"] == "read_body"
                assert diagnostics["attempts"][0]["error_code"] == "remote_disconnected"
            else:
                assert diagnostics["retry_count"] == 0
        finally:
            release.set()
        await asyncio.wait_for(lock.acquire(), 2)
        lock.release()
        assert calls == (["geocode"] if blocked_stage == "scope_geocode" else ["get", "get"])
        assert not session.step_results and not session.ctx.result_store.list_ids()

    asyncio.run(check())


def test_osm_outer_deadline_preserves_mirror_failures_and_inflight_host(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "OSM_CALL_BUDGET_SECONDS", 0.3)
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_ENDPOINT", "")
    session = McpSession(workspace_dir=tmp_path)

    def fake_urlopen(request, timeout):
        if urlparse(request.full_url).hostname == "overpass-api.de":
            raise HTTPError(request.full_url, 502, "busy", None, None)
        current_call.get().cancelled.wait(2)
        raise TimeoutError()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    async def check():
        lock = asyncio.Lock()
        payload, _ = await server._call_tool(session, lock, "osm_query__query", {
            "purpose": "test deadline", "bbox": [13.400, 52.510, 13.401, 52.511], "tags": {"waterway": "*"},
        })
        assert payload["error_code"] == "timeout"
        diagnostics = payload["diagnostics"]
        assert diagnostics["stage"] == "query"
        assert diagnostics["call_retry_count"] == 0 and diagnostics["endpoint_attempt_count"] == 2
        first, inflight = diagnostics["attempts"]
        assert (first["endpoint_host"], first["error_code"], first["http_status"]) == (
            "overpass-api.de", "provider_error", 502,
        )
        assert (inflight["endpoint_host"], inflight["error_code"]) == ("overpass.private.coffee", "timeout")
        assert inflight["elapsed_ms"] > 0
        assert all((a["call_attempt"], a["query_index"], a["mirror_round"], a["outcome"]) == (1, 1, 1, "error")
                   for a in (first, inflight))
        await asyncio.wait_for(lock.acquire(), 2)
        lock.release()

    asyncio.run(check())


def test_osm_road_retries_after_timed_out_worker_releases_session(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "OSM_CALL_BUDGET_SECONDS", 0.3)
    first_cancelled, release_first, retry_entered = Event(), Event(), Event()
    controls = []

    class SlowThenSuccessfulOverpass:
        name = "overpass"

        def query(self, ql):
            control = current_call.get()
            controls.append(control)
            if len(controls) == 1:
                if control.cancelled.wait(2):
                    first_cancelled.set()
                release_first.wait(2)
                osm_id = 1
            else:
                retry_entered.set()
                osm_id = 2
            return {"elements": [{
                "type": "way", "id": osm_id, "tags": {"highway": "residential"},
                "geometry": [{"lat": 10, "lon": 10}, {"lat": 10.1, "lon": 10.1}],
            }]}

    session = McpSession(workspace_dir=tmp_path)
    session.ctx.extras["overpass_client"] = SlowThenSuccessfulOverpass()

    async def check():
        async with Client(server.create_server(session), mode="legacy") as client:
            request = asyncio.create_task(client.call_tool("osm_query__query", {
                "purpose": "retry road", "area": {"bbox": [9, 9, 11, 11]}, "tags": {"highway": "*"},
                "return_geometry": True,
            }))
            try:
                assert await asyncio.to_thread(first_cancelled.wait, 2)
                assert not await asyncio.to_thread(retry_entered.wait, 0.04)
                assert not request.done()
            finally:
                release_first.set()
            result = await asyncio.wait_for(request, 2)
            payload = json.loads(result.content[0].text)
            assert payload["ok"], payload
            assert payload["diagnostics"]["retry_count"] == 1
            assert [item["osm_id"] for item in payload["result"]["elements"]] == [2]
            assert list(session.step_results.values()) == [payload["result"]]
            assert session.step_index == 1
            assert session.ctx.result_store.list_ids() == [payload["result"]["result_id"]]
            assert len(controls) == 2 and controls[0] is not controls[1]
            assert controls[0].cancelled.is_set() and not controls[1].cancelled.is_set()

    asyncio.run(check())


def test_osm_road_retry_keeps_area_before_queued_request_changes_it(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "OSM_CALL_BUDGET_SECONDS", 0.3)
    first_cancelled, release_first = Event(), Event()
    calls = []

    def dispatch(tool, op, *, purpose, inputs, ctx):
        calls.append((purpose, inputs["area"]))
        if len(calls) == 1:
            if current_call.get().cancelled.wait(2):
                first_cancelled.set()
            release_first.wait(2)
        return Observation(ok=True, result={"area": inputs["area"]})

    session = McpSession(workspace_dir=tmp_path, dispatcher=dispatch)
    session.ctx.active_area = "Berlin"

    async def check():
        lock = asyncio.Lock()
        name = "osm_query__query"
        road = asyncio.create_task(server._call_tool(session, lock, name, {
            "purpose": "road", "area": "$active_area", "tags": {"highway": "*"},
        }))
        try:
            assert await asyncio.to_thread(first_cancelled.wait, 2)
            queued = asyncio.create_task(server._call_tool(session, lock, name, {
                "purpose": "queued", "area": "Tokyo", "tags": {"waterway": "river"},
            }))
            await asyncio.sleep(0)
        finally:
            release_first.set()
        (road_payload, _), (queued_payload, _) = await asyncio.wait_for(asyncio.gather(road, queued), 2)
        assert road_payload["ok"] and queued_payload["ok"]
        assert calls == [("road", "Berlin"), ("road", "Berlin"), ("queued", "Tokyo")]
        assert session.ctx.active_area == "Tokyo"
        assert session.step_index == 2

    asyncio.run(check())


@pytest.mark.parametrize(("timeout_source", "filters"), [
    ("deadline", {"tags": {"highway": "*"}}),
    ("observation", {"feature_types": ["道路"]}),
    ("observation", {"overpass_ql": "[out:json];way[highway](9,9,11,11);out geom 1;"}),
])
def test_osm_road_stops_after_second_timeout(tmp_path, monkeypatch, timeout_source, filters):
    monkeypatch.setattr(server, "OSM_CALL_BUDGET_SECONDS", 0.15)
    controls = []

    def dispatch(tool, op, **kwargs):
        assert (tool, op) == ("osm_query", "query")
        control = current_call.get()
        controls.append(control)
        if timeout_source == "deadline":
            control.cancelled.wait(2)
        return Observation(ok=False, error="query timed out", error_code="timeout")

    session = McpSession(workspace_dir=tmp_path, dispatcher=dispatch)

    async def check():
        lock = asyncio.Lock()
        payload, images = await server._call_tool(session, lock, "osm_query__query", {
            "purpose": "retry twice times out", "bbox": [9, 9, 11, 11], **filters,
        })
        assert payload["error_code"] == "timeout"
        assert payload["diagnostics"]["retry_count"] == 1
        assert not images
        await asyncio.wait_for(lock.acquire(), 2)
        lock.release()
        assert len(controls) == 2 and controls[0] is not controls[1]
        assert not session.step_results
        assert session.step_index == 1

    asyncio.run(check())


@pytest.mark.parametrize(("operation", "tags", "error_code"), [
    ("query", {"highway": "*"}, "tls_eof"),
    ("query", {"waterway": "river"}, "timeout"),
    ("count", {"highway": "*"}, "timeout"),
])
def test_osm_retry_skips_other_errors_and_nonroad_queries(tmp_path, operation, tags, error_code):
    calls = []

    def dispatch(tool, op, **kwargs):
        calls.append((tool, op))
        return Observation(ok=False, error="query failed", error_code=error_code)

    session = McpSession(workspace_dir=tmp_path, dispatcher=dispatch)

    async def check():
        lock = asyncio.Lock()
        payload, _ = await server._call_tool(session, lock, f"osm_query__{operation}", {
            "purpose": "check no retry", "bbox": [9, 9, 11, 11], "tags": tags,
        })
        assert payload["error_code"] == error_code
        assert calls == [("osm_query", operation)]

    asyncio.run(check())


@pytest.mark.parametrize(("operation", "outcomes"), [
    ("poi_search", ("deadline", "success")),
    ("poi_search", ("timeout", "success")),
    ("poi_search", ("timeout", "timeout")),
    ("poi_search", ("tls_eof",)),
    ("browse", ("timeout",)),
])
def test_overseas_poi_timeout_retry_through_mcp(tmp_path, monkeypatch, operation, outcomes):
    from tool.osm_query import _query as osm

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(server, "OSM_CALL_BUDGET_SECONDS", 0.6)
    session = McpSession(workspace_dir=tmp_path)
    controls, queries = [], []

    class ScriptedOverpass:
        def query(self, request):
            control = current_call.get()
            outcome = outcomes[len(controls)]
            controls.append(control)
            queries.append(request.ql)
            if outcome == "deadline":
                # A result returned by the first worker after cancellation must not be published.
                assert control.cancelled.wait(3)
            elif outcome != "success":
                raise osm.EngineUnavailableError("Overpass test error", outcome)
            return {"elements": [{
                "type": "node", "id": len(controls), "lat": 52.516, "lon": 13.378,
                "tags": {"name": "Brandenburger Tor"},
            }]}

    session.ctx.extras["osm_query_provider"] = ScriptedOverpass()

    async def call():
        async with Client(server.create_server(session), mode="legacy") as client:
            result = await client.call_tool(f"poi_search__{operation}", {
                "purpose": "check POI timeout", "query": "Brandenburger Tor",
                "area": {"bbox": [13.37, 52.51, 13.386, 52.523]},
            })
            return json.loads(result.content[0].text)

    payload = asyncio.run(call())
    assert len(controls) == len(outcomes)
    assert payload.get("diagnostics", {}).get("retry_count", 0) == len(outcomes) - 1
    assert len(set(queries)) == 1
    assert session.step_index == 1
    if len(outcomes) == 2:
        assert controls[0] is not controls[1] and controls[0].cancelled.is_set()
    if outcomes[-1] == "success":
        assert payload["ok"], payload
        assert payload["result"]["applied"]["provider"] == "overpass"
        hit, = payload["result"]["results"]
        assert hit["provider_id"] == "node/2"
        assert list(session.step_results.values()) == [payload["result"]]
    else:
        assert payload["error_code"] == outcomes[-1]
        assert not session.step_results


def test_overseas_poi_deadline_includes_initial_geocode(tmp_path, monkeypatch):
    from tool.geocode._geocode import EngineUnavailableError

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(server, "OSM_CALL_BUDGET_SECONDS", 0.6)
    session = McpSession(workspace_dir=tmp_path)
    requests = []

    class SlowGeocoder:
        crs = "wgs84"

        def lookup(self, request):
            requests.append(request)
            if len(requests) == 1:
                assert current_call.get().cancelled.wait(3)
                raise EngineUnavailableError("late response", "timeout")
            return {"results": [{"name": "Brandenburger Tor", "location": {"lat": 52.516, "lon": 13.378}}]}

    overpass = Mock(spec=["query"])
    overpass.query.return_value = {"elements": []}
    session.ctx.extras.update(geocode_provider=SlowGeocoder(), osm_query_provider=overpass)

    async def call():
        async with Client(server.create_server(session), mode="legacy") as client:
            result = await client.call_tool("poi_search__poi_search", {
                "purpose": "check whole-call timeout", "query": "Brandenburger Tor", "country_code": "DE",
            })
            return json.loads(result.content[0].text)

    payload = asyncio.run(call())
    assert payload["ok"] and payload["diagnostics"]["retry_count"] == 1, payload
    assert len(requests) == 2 and requests[0] == requests[1]
    overpass.query.assert_called_once()
    assert list(session.step_results.values()) == [payload["result"]]


@pytest.mark.parametrize(("tool", "final_success"), [("osm_query__query", False), ("poi_search__poi_search", True)])
def test_real_adapter_receipt_counts_requests_across_both_call_attempts(tmp_path, monkeypatch, tool, final_success):
    from tool.osm_query import _query as osm

    session = McpSession(workspace_dir=tmp_path)
    session.ctx.extras["osm_query_provider"] = osm.OverpassProvider(
        endpoints=osm._DEFAULT_ENDPOINTS, user_agent="test", timeout_sec=10,
        retry_attempts=2, retry_delays_sec=(),
    )
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    hosts = []

    def respond(endpoint, **kwargs):
        hosts.append(urlparse(endpoint).hostname)
        if final_success and len(hosts) >= 12:
            return {"elements": [{"type": "node", "id": 2, "lat": 10, "lon": 10, "tags": {"name": "Cafe"}}]}
        raise osm.EngineUnavailableError("test timeout", "timeout")

    monkeypatch.setattr(osm, "_http_post_json", respond)
    args = {"purpose": "inspect mirror attempts", "bbox": [10, 10, 10.001, 10.001]}
    if tool == "osm_query__query":
        args["tags"] = {"highway": "*"}
    else:
        args["query"] = "Cafe"

    async def check():
        lock = asyncio.Lock()
        result, _ = await server._call_tool(session, lock, tool, args)
        assert result["ok"] is final_success
        diagnostics = result["diagnostics"]
        assert diagnostics["call_retry_count"] == diagnostics["retry_count"] == 1
        assert diagnostics["endpoint_attempt_count"] == len(hosts) == 12
        entries = diagnostics["attempts"]
        assert [row["endpoint_host"] for row in entries] == hosts
        assert [row["call_attempt"] for row in entries] == [1] * 6 + [2] * 6
        assert [row["mirror_round"] for row in entries] == ([1] * 3 + [2] * 3) * 2
        assert all(row["query_index"] == 1 and row["elapsed_ms"] >= 0 for row in entries)
        assert [row["outcome"] for row in entries] == ["error"] * 11 + ["success" if final_success else "error"]
        if final_success:
            fresh, _ = await server._call_tool(session, lock, tool, args)
            assert fresh["ok"] and fresh["diagnostics"]["call_retry_count"] == 0
            assert fresh["diagnostics"]["endpoint_attempt_count"] == 1 and len(hosts) == 13
            hit, = fresh["diagnostics"]["attempts"]
            assert (hit["call_attempt"], hit["mirror_round"], hit["outcome"]) == (1, 1, "success")

    asyncio.run(check())


@pytest.mark.parametrize("final_outcome", ["success", "deadline"])
def test_amap_failover_retries_only_overpass_through_mcp(tmp_path, monkeypatch, final_outcome):
    from tool.osm_query import _query as osm

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("AMAP_WEB_KEY", "offline-test-key")
    monkeypatch.setattr(server, "OSM_CALL_BUDGET_SECONDS", 1.0)
    session = McpSession(workspace_dir=tmp_path)
    session.ctx.extras["osm_query_provider"] = osm.OverpassProvider(
        endpoints=("https://overpass.example/api/interpreter",), user_agent="test", timeout_sec=1,
        retry_attempts=1,
    )
    calls = []

    def amap(request, **kwargs):
        assert urlparse(request.full_url).hostname == "restapi.amap.com"
        calls.append(("amap", current_call.get().call_attempt))
        raise socket.gaierror(socket.EAI_AGAIN, "temporary lookup failure")

    def overpass(endpoint, **kwargs):
        control = current_call.get()
        calls.append(("overpass", control.call_attempt))
        assert control.poi_fallback_error == "dns_resolution_failed"
        if control.call_attempt == 1:
            raise osm.EngineUnavailableError("timeout", "timeout")
        if final_outcome == "deadline":
            assert control.cancelled.wait(3)
            raise osm.EngineUnavailableError("timeout", "timeout")
        return {"elements": [{"type": "node", "id": 42, "lat": 31.23, "lon": 121.47,
                              "tags": {"name": "Museum", "tourism": "museum"}}]}

    monkeypatch.setattr("urllib.request.urlopen", amap)
    monkeypatch.setattr(osm, "_http_post_json", overpass)

    async def check():
        async with Client(server.create_server(session), mode="legacy") as client:
            response = await client.call_tool("poi_search__poi_search", {
                "purpose": "test", "query": "Museum", "center": {"lat": 31.23, "lon": 121.47},
            })
            payload = json.loads(response.content[0].text)
        assert calls == [("amap", 1), ("amap", 1), ("overpass", 1), ("overpass", 2)]
        diagnostics = payload["diagnostics"]
        assert diagnostics["fallback_from"] == "amap" and diagnostics["amap_attempt_count"] == 2
        assert diagnostics["provider"] == "overpass" and diagnostics["fallback_error_code"] == "dns_resolution_failed"
        assert diagnostics["call_retry_count"] == 1 and diagnostics["endpoint_attempt_count"] == 2
        if final_outcome == "success":
            assert payload["ok"] and payload["result"]["results"][0]["source"] == "overpass"
            assert list(session.step_results.values()) == [payload["result"]]
        else:
            assert payload["error_code"] == "timeout"
            assert not session.step_results

    asyncio.run(check())


@pytest.mark.parametrize("operation", ["poi_search", "browse"])
def test_amap_timeout_recovers_once_for_search_only(tmp_path, monkeypatch, operation):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("AMAP_WEB_KEY", "offline-test-key")
    session = McpSession(workspace_dir=tmp_path)
    controls = []

    def respond(request, **kwargs):
        assert urlparse(request.full_url).hostname == "restapi.amap.com"
        controls.append(current_call.get())
        if len(controls) == 1:
            raise TimeoutError()
        return BytesIO(b'{"status":"1","pois":[]}')

    monkeypatch.setattr("urllib.request.urlopen", respond)

    async def call():
        async with Client(server.create_server(session), mode="legacy") as client:
            reply = await client.call_tool("poi_search__" + operation, {
                "purpose": "test", "center": {"lat": 31.23, "lon": 121.47}, "query": "Museum", "country_code": "CN",
            })
            return json.loads(reply.content[0].text)

    payload = asyncio.run(call())
    if operation == "poi_search":
        assert payload["ok"] and payload["result"]["applied"]["provider"] == "amap"
        assert len(controls) == 2 and controls[0] is controls[1]
        assert controls[0].deadline is None
        assert "fallback_from" not in payload.get("diagnostics", {})
    else:
        assert payload["error_code"] == "timeout" and payload["diagnostics"]["provider"] == "amap"
        assert len(controls) == 1 and controls[0].deadline is None
        assert not session.step_results


def test_cancel_during_amap_search_stops_before_reconnect_or_failover(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("AMAP_WEB_KEY", "offline-test-key")
    session = McpSession(workspace_dir=tmp_path)
    entered = Event()
    hosts = []

    def stall(request, **kwargs):
        hosts.append(urlparse(request.full_url).hostname)
        entered.set()
        assert current_call.get().cancelled.wait(3)
        raise TimeoutError()

    monkeypatch.setattr("urllib.request.urlopen", stall)

    async def check():
        lock = asyncio.Lock()
        pending = asyncio.create_task(server._call_tool(session, lock, "poi_search__poi_search", {
            "purpose": "cancel test", "query": "Museum", "country_code": "CN",
        }))
        assert await asyncio.to_thread(entered.wait, 1)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await asyncio.wait_for(lock.acquire(), timeout=2)
        lock.release()
        assert hosts == ["restapi.amap.com"]
        assert not session.step_results

    asyncio.run(check())


@pytest.mark.parametrize("operation", ["open", "capture"])
def test_streetview_deadline_cancels_worker_without_publishing_late_results(
    operation, tmp_path, monkeypatch,
):
    observed_cancel = Event()
    name = f"streetview_query__{operation}"
    monkeypatch.setitem(server.STREETVIEW_CALL_TIMEOUTS, name, 0.15)

    def dispatch(tool, op, **kwargs):
        assert (tool, op) == ("streetview_query", operation)
        if current_call.get().cancelled.wait(2):
            observed_cancel.set()
        return Observation(ok=True, result={"coverage": True})

    session = McpSession(workspace_dir=tmp_path, dispatcher=dispatch)

    async def check():
        lock = asyncio.Lock()
        args = {"purpose": "test deadline", "coordinates": [13.4, 52.51]} if operation == "open" else {
            "purpose": "test deadline", "session": "streetview_test",
        }
        payload, images = await server._call_tool(session, lock, name, args)
        assert payload["error"] == "街景工具调用已达到总时间预算"
        assert payload["error_code"] == "timeout"
        assert payload["diagnostics"]["stage"] == operation
        assert not images
        assert await asyncio.to_thread(observed_cancel.wait, 2)
        await asyncio.wait_for(lock.acquire(), 2)
        lock.release()
        assert not session.step_results

    asyncio.run(check())
