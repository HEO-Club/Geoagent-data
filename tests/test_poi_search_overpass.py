"""Exercise the overseas POI backend through the existing MCP tools, offline."""

import io
import json
import re
from urllib.parse import parse_qs, urlsplit

import pytest

from tool.mcp.session import McpSession


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("OSM_QUERY_OVERPASS_DRESEL", "true")
    for key in ("OSM_QUERY_OVERPASS_ENDPOINT", "OPENCAGE_API_KEY"):
        monkeypatch.setenv(key, "")
    return McpSession(workspace_dir=tmp_path)


def _reply(data):
    return io.BytesIO(json.dumps(data).encode("utf-8"))


def _query(request):
    assert request.get_method() == "POST"
    return parse_qs(request.data.decode("utf-8"))["data"][0]


def _call(session, arguments, operation="poi_search"):
    return session.call(f"poi_search__{operation}", {"purpose": "验证 POI", **arguments})


def test_browse_uses_original_city_and_candidate_set(session, monkeypatch):
    from tool.poi_search._amap import AmapPoiSearchProvider

    cities = []
    def search(_self, request):
        cities.append(request.city)
        return {"pois": [{"name": request.city + label, "id": label} for label in "ABC"]}
    monkeypatch.setenv("AMAP_WEB_KEY", "fixture")
    monkeypatch.setattr(AmapPoiSearchProvider, "search", search)
    def browse(city, n):
        out = _call(session, {"area": city, "provider":"amap", "filters": {"page": n}, "top_k": 1}, "browse")
        assert out["ok"], out
        return [row["name"] for row in out["result"]["results"]]
    initial = _call(session, {"area":"北京", "query":"公园", "provider":"amap"})
    assert initial["ok"], initial
    assert browse("北京", 1) == ["北京A"]
    assert browse("北京", 2) == ["北京B"]
    assert browse("北京", 4) == []
    assert browse("北京", 3) == ["北京C"]
    assert cities == ["北京"]
    assert browse("上海", 1) == ["上海A"]
    assert cities == ["北京", "上海"]
    for unrelated in [
        {"operation":"geocode","results":[{"name":"北京", "source":"amap", "provider_id":"1"}]},
        {"operation":"keyword_search","results":[{"url":"https://example.invalid/news"}]},
    ]:
        session.ctx.previous_tool_result = unrelated
        assert browse("上海", 1) == ["上海A"]
    assert cities == ["北京", "上海", "上海", "上海"]


@pytest.mark.parametrize("operation", ["poi_search", "browse"])
def test_removed_provider_is_rejected_before_network_access(session, operation):
    outcome = _call(session, {"provider": "google", "query": "Tokyo Tower"}, operation)
    assert not outcome["ok"] and outcome["error_code"] == "invalid_provider", outcome


def test_old_google_results_can_be_browsed_but_not_expanded(session):
    session.ctx.previous_tool_result = {"results": [
        {"name": "Museum", "source": "google", "provider_id": "ChIJexample"},
    ]}
    page = _call(session, {}, "browse")
    assert page["ok"] and page["result"]["results"][0]["name"] == "Museum", page
    detail = _call(session, {"filters": {"poi_id": "ChIJexample"}}, "browse")
    assert not detail["ok"] and detail["error_code"] == "invalid_filters", detail


def test_foreign_bbox_uses_regional_overpass_and_searches_a_literal_name(session, monkeypatch):
    url = "https://ovp.dresel.systems/api/interpreter"
    calls = []

    def urlopen(request, timeout):
        assert timeout > 0
        calls.append(request.full_url)
        ql = _query(request)
        assert "name" in ql
        assert r"A\\+B" in ql
        assert re.search(r"\(52\.51\d*,\s*13\.37\d*,\s*52\.52\d*,\s*13\.38\d*\)", ql)
        return _reply({"elements": [{
            "type": "node", "id": 123, "lat": 52.516, "lon": 13.378,
            "tags": {"name": "Cafe (A+B)", "amenity": "cafe"},
        }]})

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    outcome = _call(session, {"query": "Cafe (A+B)", "bbox": [13.375, 52.515, 13.382, 52.522]})

    assert outcome["ok"], outcome
    assert calls == [url]
    assert outcome["result"]["applied"]["provider"] == "overpass"
    hit, = outcome["result"]["results"]
    assert hit["provider_id"] == "node/123"
    assert hit["source"] == "overpass" and hit["name"] == "Cafe (A+B)"
    assert hit["location"] == {"lat": 52.516, "lon": 13.378, "crs": "wgs84"}


def test_around_applies_top_k_after_filtering_all_bounded_candidates(session, monkeypatch):
    rows = [{"type": "way", "id": i + 1, "center": {"lat": 52.5, "lon": lon},
             "tags": {"name": f"Park {i + 1}", "leisure": "park"}}
            for i, lon in enumerate([13.41, 13.42, 13.43, 13.401, 13.4005])]

    def respond(request, timeout):
        match = re.search(r"out center (\d+);", _query(request))
        return _reply({"elements": rows[:int(match[1])]})

    monkeypatch.setattr("urllib.request.urlopen", respond)
    args = {"provider":"overpass", "center":[52.5, 13.4], "query":"Park", "radius_m":100}
    for k in (1, 2):
        result = _call(session, {**args, "top_k":k})
        assert result["ok"]
        assert [row["provider_id"] for row in result["result"]["results"]] == ["way/5","way/4"][:k]
    monkeypatch.setattr("tool.poi_search._osm.osm._LIMIT_MAX", 4)
    overflow = _call(session, {**args, "top_k":1})
    assert not overflow["ok"] and overflow["error_code"] == "needs_acquisition"


@pytest.mark.parametrize("operation", ["poi_search", "browse"])
def test_foreign_nearby_cafes_use_same_tool_contract_without_keys(session, monkeypatch, operation):
    calls = []

    def urlopen(request, timeout):
        calls.append(request.full_url)
        ql = _query(request)
        assert re.search(r"\[[\"']?amenity[\"']?\s*=\s*[\"']cafe[\"']\]", ql)
        assert re.search(r"\(around:300(?:\.0+)?,\s*35\.6812(?:0+)?,\s*139\.7671(?:0+)?\)", ql)
        return _reply({"elements": [{
            "type": "way", "id": 345, "center": {"lat": 35.6813, "lon": 139.7672},
            "tags": {"name": "Station Cafe", "amenity": "cafe"},
        }]})

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    outcome = _call(session, {"center": [35.6812, 139.7671], "radius_m": 300, "categories": "cafe"}, operation)

    assert outcome["ok"], outcome
    assert calls == ["https://ovp.dresel.systems/api-as/interpreter"]
    assert outcome["result"]["applied"]["radius_m"] == 300
    hit, = outcome["result"]["results"]
    assert hit["provider_id"] == "way/345"
    assert hit["name"] == "Station Cafe" and hit["source"] == "overpass"
    assert hit["location"] == {"lat": 35.6813, "lon": 139.7672, "crs": "wgs84"}


@pytest.mark.parametrize("legacy_default", [False, True], ids=["country-hint", "old-google-default"])
def test_unbounded_overseas_name_geocodes_a_scope_then_returns_osm_candidates(session, monkeypatch, legacy_default):
    monkeypatch.setenv("OPENCAGE_API_KEY", "opencage-test-key")
    arguments = {"query": "Tokyo Tower"}
    if legacy_default:
        monkeypatch.setenv("POI_DEFAULT_PROVIDER", "google")
    else:
        arguments["country_code"] = "JP"
    calls = []

    def urlopen(request, timeout):
        url = urlsplit(request.full_url)
        calls.append(url.hostname)
        if url.hostname == "api.opencagedata.com":
            assert request.get_method() == "GET"
            params = parse_qs(url.query)
            assert params["q"] == ["Tokyo Tower"]
            assert params.get("countrycode") == (None if legacy_default else ["jp"])
            return _reply({"results": [{
                "formatted": "Tokyo Tower, Tokyo, Japan", "geometry": {"lat": 35.6586, "lng": 139.7454},
            }]})
        assert url.path == "/api-as/interpreter"
        assert "Tokyo" in _query(request)
        assert "(around:500," in _query(request)
        return _reply({"elements": [{
            "type": "node", "id": 678, "lat": 35.6585, "lon": 139.7455,
            "tags": {"name": "東京タワー", "name:en": "Tokyo Tower", "tourism": "attraction"},
        }]})

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    outcome = _call(session, arguments)

    assert outcome["ok"], outcome
    assert calls == ["api.opencagedata.com", "ovp.dresel.systems"]
    assert outcome["result"]["applied"]["provider"] == "overpass"
    assert outcome["result"]["applied"]["radius_m"] == 500
    hit, = outcome["result"]["results"]
    assert hit["provider_id"] == "node/678" and hit["source"] == "overpass"
    assert hit["location"] == {"lat": 35.6585, "lon": 139.7455, "crs": "wgs84"}


def test_unbounded_overseas_category_does_not_query_public_overpass(session):
    outcome = _call(session, {"categories": "cafe", "country_code": "JP"})

    assert not outcome["ok"] and outcome["error_code"] == "missing_area", outcome


def test_browse_details_reuse_osm_id_and_region_from_previous_candidate(session, monkeypatch):
    calls = []

    def urlopen(request, timeout):
        calls.append((request.full_url, _query(request)))
        tags = {"name": "Station Cafe", "amenity": "cafe"}
        if len(calls) == 2:
            tags["addr:full"] = "1 Chome Marunouchi, Tokyo"
        return _reply({"elements": [{
            "type": "node", "id": 321, "lat": 35.6813, "lon": 139.7672, "tags": tags,
        }]})

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    first = _call(session, {"center": [35.6812, 139.7671], "radius_m": 300, "categories": "cafe"})
    detail = _call(session, {"filters": {"poi_id": "node/321"}}, operation="browse")

    assert first["ok"] and detail["ok"], (first, detail)
    assert [url for url, _ in calls] == ["https://ovp.dresel.systems/api-as/interpreter"] * 2
    assert "node(id:321)" in calls[1][1]
    assert detail["result"]["results"][0]["address"] == "1 Chome Marunouchi, Tokyo"


def test_auto_mainland_still_uses_amap(session, monkeypatch):
    monkeypatch.setenv("AMAP_WEB_KEY", "amap-test-key")

    def urlopen(request, timeout):
        assert request.get_method() == "GET"
        assert urlsplit(request.full_url).hostname == "restapi.amap.com"
        return _reply({"status": "1", "pois": [{"name": "Museum", "id": "amap_123"}]})

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    outcome = _call(session, {"query": "Museum", "country_code": "CN"})

    assert outcome["ok"], outcome
    assert outcome["result"]["applied"]["provider"] == "amap"


@pytest.mark.parametrize("routing", [{}, {"provider": "amap"}])
def test_two_amap_failures_rebuild_the_same_scope_for_overpass(session, monkeypatch, routing):
    monkeypatch.setenv("AMAP_WEB_KEY", "amap-test-key")
    calls = []

    def urlopen(request, timeout):
        target = urlsplit(request.full_url)
        calls.append(target.hostname)
        if target.hostname == "restapi.amap.com":
            raise ConnectionRefusedError()
        query = _query(request)
        assert target.path == "/api-as/interpreter"
        assert "around:700,31.23,121.47" in query and "cafe" in query
        return _reply({"elements": [{
            "type": "node", "id": 13, "lat": 31.23, "lon": 121.47,
            "tags": {"name": "咖啡馆", "amenity": "cafe"},
        }]})

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    outcome = _call(session, {**routing, "center": [31.23, 121.47], "radius_m": 700,
                              "categories": "cafe", "country_code": "CN", "top_k": 70})
    assert calls == ["restapi.amap.com", "restapi.amap.com", "ovp.dresel.systems"]
    assert outcome["ok"], outcome
    result = outcome["result"]
    assert result["applied"]["top_k"] == 50
    assert result["applied"]["provider"] == "overpass"
    assert result["applied"]["fallback_from"] == "amap"
    assert outcome["diagnostics"]["amap_attempt_count"] == 2
    hit, = result["results"]
    assert hit["source"] == "overpass" and hit["provider_id"] == "node/13"
    assert hit["location"] == {"lat": 31.23, "lon": 121.47, "crs": "wgs84"}


def test_amap_empty_result_is_final(session, monkeypatch):
    monkeypatch.setenv("AMAP_WEB_KEY", "amap-test-key")
    hosts = []

    def urlopen(request, timeout):
        hosts.append(urlsplit(request.full_url).hostname)
        return _reply({"status": "1", "pois": []})

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    outcome = _call(session, {"country_code": "CN", "query": "No location with this name"})
    assert outcome["ok"] and outcome["result"]["results"] == []
    assert hosts == ["restapi.amap.com"]
    assert "fallback_from" not in outcome["result"]["applied"]


def test_amap_only_category_cannot_widen_a_fallback_search(session, monkeypatch):
    monkeypatch.setenv("AMAP_WEB_KEY", "amap-test-key")
    hosts = []

    def urlopen(request, timeout):
        hosts.append(urlsplit(request.full_url).hostname)
        raise ConnectionRefusedError()

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    outcome = _call(session, {"center": [31.23, 121.47], "categories": "050000"})
    assert hosts == ["restapi.amap.com"] * 2
    assert not outcome["ok"] and outcome["error_code"] == "invalid_category"
    assert outcome["diagnostics"]["fallback_from"] == "amap"
