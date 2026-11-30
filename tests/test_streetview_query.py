"""streetview_query 执行器测试；禁止真实付费 API。"""

from __future__ import annotations

import importlib
import json
import socket
import ssl
import urllib.error
from http.client import IncompleteRead
from io import BytesIO
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from PIL import Image

from tool import execute
from tool._call_control import CallControl, current_call
from tool.contract import Observation, RuntimeContext
from tool.runtime import FilesystemImageStore
from tool.streetview_query._streetview import (
    BBox,
    ImageSearchRequest,
    MapillaryStreetviewProvider,
)


class FakeStreetviewProvider:
    """测试替身：固定影像/序列/PNG，不访问网络。"""

    name = "fake"
    crs = "wgs84"

    def __init__(
        self,
        images: list[dict[str, Any]] | None = None,
        *,
        sequences: dict[str, list[str]] | None = None,
        png: bytes | None = None,
    ) -> None:
        self.images = {str(item["id"]): item for item in (images if images is not None else _sample_images())}
        self.sequences = sequences if sequences is not None else {"seq_east": ["img_a", "img_b", "img_c"]}
        self.png = png if png is not None else _png_bytes()
        self.search_calls: list[ImageSearchRequest] = []
        self.get_calls: list[str] = []
        self.sequence_calls: list[str] = []
        self.fetch_calls: list[str] = []

    def search_images(self, request: ImageSearchRequest) -> list[dict[str, Any]]:
        self.search_calls.append(request)
        hits: list[dict[str, Any]] = []
        for item in self.images.values():
            lon, lat = _image_lonlat(item)
            if lon is None or lat is None:
                continue
            if (
                request.bbox.west <= lon <= request.bbox.east
                and request.bbox.south <= lat <= request.bbox.north
            ):
                hits.append(dict(item))
        return hits

    def get_image(self, image_id: str) -> dict[str, Any]:
        self.get_calls.append(image_id)
        item = self.images.get(image_id)
        if item is None:
            return {"id": image_id}
        return dict(item)

    def list_sequence(self, sequence_id: str) -> list[str]:
        self.sequence_calls.append(sequence_id)
        return list(self.sequences.get(sequence_id, []))

    def fetch_image_bytes(self, url: str) -> bytes:
        self.fetch_calls.append(url)
        return self.png


def _png_bytes(color: tuple[int, int, int] = (30, 120, 80), size: tuple[int, int] = (16, 8)) -> bytes:
    image = Image.new("RGB", size, color=color)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _image_lonlat(item: dict[str, Any]) -> tuple[float | None, float | None]:
    geom = item.get("geometry") or item.get("computed_geometry")
    if isinstance(geom, dict):
        coords = geom.get("coordinates")
        if isinstance(coords, (list, tuple)) and len(coords) >= 2:
            return float(coords[0]), float(coords[1])
    return None, None


def _sample_images() -> list[dict[str, Any]]:
    return [
        {
            "id": "img_a",
            "captured_at": 1_557_619_200_000,
            "compass_angle": 90.0,
            "geometry": {"type": "Point", "coordinates": [113.6700, 34.8900]},
            "sequence": "seq_east",
            "is_pano": False,
            "thumb_1024_url": "https://example.test/a.jpg",
            "confirmed_location": "MUST NOT LEAK",
            "raw_content": "FULL MAPILLARY JSON MUST NOT LEAK",
        },
        {
            "id": "img_b",
            "captured_at": "2019-05-12T12:00:00Z",
            "compass_angle": 90.0,
            "geometry": {"type": "Point", "coordinates": [113.6704, 34.8900]},
            "sequence": "seq_east",
            "is_pano": False,
            "thumb_1024_url": "https://example.test/b.jpg",
        },
        {
            "id": "img_c",
            "captured_at": "2019-05-12T12:01:00Z",
            "compass_angle": 88.0,
            "geometry": {"type": "Point", "coordinates": [113.6708, 34.8900]},
            "sequence": "seq_east",
            "is_pano": True,
            "thumb_2048_url": "https://example.test/c.jpg",
        },
        {
            "id": "img_2023",
            "captured_at": "2023-01-08T08:00:00Z",
            "compass_angle": 12.0,
            "geometry": {"type": "Point", "coordinates": [113.67005, 34.89002]},
            "sequence": "seq_2023",
            "is_pano": False,
            "thumb_1024_url": "https://example.test/2023.jpg",
        },
        {
            "id": "img_old",
            "captured_at": "2015-03-01",
            "compass_angle": 10.0,
            "geometry": {"type": "Point", "coordinates": [113.6701, 34.8901]},
            "sequence": "seq_old",
            "is_pano": False,
            "thumb_1024_url": "https://example.test/old.jpg",
        },
    ]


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
    inputs: dict[str, Any],
    provider: FakeStreetviewProvider | None = None,
    ctx: RuntimeContext | None = None,
) -> Observation:
    runtime = ctx
    engine = provider if provider is not None else FakeStreetviewProvider()
    if runtime is None:
        runtime = RuntimeContext(extras={"streetview_query_provider": engine})
    elif provider is not None:
        runtime.extras["streetview_query_provider"] = engine
    return execute(
        "streetview_query",
        operation,
        purpose="街景",
        inputs=inputs,
        ctx=runtime,
    )


def test_empty_inputs_are_missing_input() -> None:
    for operation in ("open", "navigate", "change_time", "capture"):
        observation = execute(
            "streetview_query",
            operation,
            purpose="scaffold",
            inputs={},
        )
        assert observation.ok is False
        assert observation.error_code == "missing_input", operation


def test_open_with_coordinates_creates_session() -> None:
    provider = FakeStreetviewProvider()
    observation = _call("open", inputs={"coordinates": [113.67, 34.89]}, provider=provider)
    assert observation.ok is True
    assert observation.result is not None
    assert observation.session == "sv_0001"
    assert observation.result["coverage"] is True
    assert observation.result["viewpoint"]["image_id"] == "img_a"
    assert observation.result["viewpoint"]["captured_at"] == "2019-05-12"
    assert observation.result["applied"]["provider"] == "fake"
    assert observation.result["applied"]["crs"] == "wgs84"
    assert provider.search_calls
    keys = _nested_keys(observation.result)
    assert "confirmed_location" not in keys
    assert "raw_content" not in keys


class _PlaceNameGeocoder:
    name = "fake_geocoder"

    def __init__(self) -> None:
        self.search_calls: list[dict[str, Any]] = []

    def search(
        self,
        query: str,
        *,
        limit: int,
        language: str | None,
        viewbox: tuple[float, float, float, float] | None,
    ) -> list[dict[str, Any]]:
        self.search_calls.append(
            {"query": query, "limit": limit, "language": language, "viewbox": viewbox}
        )
        return [
            {
                "place_id": 1,
                "lat": "34.8900",
                "lon": "113.6700",
                "display_name": query,
            }
        ]

    def reverse(self, lat: float, lon: float, *, language: str | None) -> dict[str, Any]:
        del language
        return {"lat": str(lat), "lon": str(lon), "display_name": "reverse"}


def test_open_place_name_uses_internal_geocode() -> None:
    geocoder = _PlaceNameGeocoder()
    provider = FakeStreetviewProvider()
    ctx = RuntimeContext(
        extras={
            "streetview_query_provider": provider,
            "geocode_client": geocoder,
        }
    )
    observation = _call("open", inputs={"area": "郑州市"}, provider=provider, ctx=ctx)
    assert observation.ok is True
    assert observation.result is not None
    assert geocoder.search_calls
    assert geocoder.search_calls[0]["query"] == "郑州市"
    assert observation.result["applied"]["geocode_query"] == "郑州市"
    assert observation.result["applied"]["center"] == {"lat": 34.89, "lon": 113.67}


def test_open_reads_nested_geocode_location(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_geocode(*, purpose: str, inputs: dict[str, Any], ctx: object = None) -> Observation:
        del purpose, inputs, ctx
        return Observation(
            ok=True,
            result={
                "results": [
                    {"name": "郑州市", "match_level": "市", "location": {"lat": 34.89, "lon": 113.67, "crs": "EPSG:4326"}}
                ],
                "applied": {"provider": "amap"},
            },
        )

    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", fake_geocode)
    provider = FakeStreetviewProvider()
    observation = _call("open", inputs={"area": "郑州市"}, provider=provider)
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["applied"]["center"] == {"lat": 34.89, "lon": 113.67}
    assert observation.result["applied"]["geocode_provider"] == "amap"
    assert "poi_query" not in observation.result["applied"]


def test_open_place_name_falls_back_to_poi(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_geocode(*, purpose: str, inputs: dict[str, Any], ctx: object = None) -> Observation:
        del purpose, inputs, ctx
        return Observation(ok=True, result={"results": [], "applied": {"provider": "amap"}})

    def fake_poi(*, purpose: str, inputs: dict[str, Any], ctx: object = None) -> Observation:
        del purpose, ctx
        assert inputs["query"]
        return Observation(
            ok=True,
            result={
                "candidates": [{"name": "赣州市测试桥", "location": {"lat": 25.86, "lon": 115.01}}],
                "provider": "amap",
            },
        )

    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", fake_geocode)
    monkeypatch.setattr(importlib.import_module("tool.poi_search.poi_search"), "execute", fake_poi)
    provider = FakeStreetviewProvider()
    observation = _call("open", inputs={"area": "赣州市测试桥", "country_code": "CN"}, provider=provider)
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["applied"]["poi_query"] == "赣州市测试桥"
    assert observation.result["applied"]["center"] == {"lat": 25.86, "lon": 115.01}


def test_open_place_name_without_geocode_backend_is_unavailable() -> None:
    observation = _call("open", inputs={"area": "郑州市"})
    assert observation.ok is False
    assert observation.error_code in {"engine_unavailable", "provider_unavailable"}
    assert observation.error is not None


@pytest.mark.parametrize("hint", [{"provider": "google"}, {"country_code": "kr"}, {}])
def test_google_places_is_an_optional_fallback_after_geocoding(monkeypatch: Any, hint: dict) -> None:
    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", lambda **kw:
                        Observation(ok=True, result={"results": [], "applied": {"provider": "opencage"}}))
    def urlopen(request: Any, timeout: float) -> BytesIO:
        assert request.full_url == "https://places.googleapis.com/v1/places:searchText"
        body = json.loads(request.data)
        assert body["textQuery"] == "Seoul City Hall"
        assert body.get("regionCode") == ("KR" if "country_code" in hint else None)
        return BytesIO(json.dumps({"places": [{
            "id": "test-seoul-city-hall",
            "displayName": {"text": "Seoul City Hall"},
            "addressComponents": [{"types": ["country"], "shortText": "KR"}],
            "location": {"latitude": 37.5665, "longitude": 126.978},
        }]}).encode())

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("GEOCODE_PROVIDER", "amap")
    monkeypatch.setenv("STREETVIEW_PROVIDER", "auto" if hint else "google")
    monkeypatch.setenv("AMAP_WEB_KEY", "")
    monkeypatch.setenv("AMAP_API_KEY", "")
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "test-places-key")
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    opened = _call("open", inputs={"area": "Seoul City Hall", **hint})
    assert opened.ok and opened.result
    assert opened.result["applied"]["poi_provider"] == "google"
    assert opened.result["applied"]["center"] == {"lon": 126.978, "lat": 37.5665}


def test_missing_optional_key_is_not_a_failed_lookup(monkeypatch: Any) -> None:
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "")
    ctx = RuntimeContext(extras={"geocode_client": _PlaceNameGeocoder()})
    opened = _call("open", inputs={"area": "郑州市", "provider": "google"},
                   provider=FakeStreetviewProvider(), ctx=ctx)
    assert opened.ok and opened.result
    applied = opened.result["applied"]
    assert applied["center"] == {"lon": 113.67, "lat": 34.89}
    assert applied["place_match"]["name"] == "郑州市"
    assert not opened.diagnostics.get("attempts")


def test_open_reports_geocoder_transport_failure_without_requiring_places_key(monkeypatch: pytest.MonkeyPatch) -> None:
    hosts = []

    def urlopen(request: Any, timeout: float) -> None:
        hosts.append(urlparse(request.full_url).hostname)
        raise urllib.error.URLError(ssl.SSLEOFError("private transport details"))

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "")
    monkeypatch.setenv("OPENCAGE_API_KEY", "offline-test-credential")
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    provider = FakeStreetviewProvider()
    opened = _call("open", inputs={"area": "Seoul City Hall", "provider": "google"}, provider=provider)
    assert not opened.ok and opened.error_code == "tls_eof" and opened.result is None
    assert hosts == ["api.opencagedata.com", "api.opencagedata.com"]
    assert not provider.search_calls
    assert "private" not in opened.error and "offline-test-credential" not in opened.error
    assert opened.diagnostics == {
        "provider": "opencage", "stage": "place_resolution", "retry_count": 1,
        "attempts": [
            {"provider": "opencage", "stage": "geocode", "error_code": "tls_eof", "retry_count": 1},
        ],
    }


@pytest.mark.parametrize("has_city_candidate", [False, True], ids=["empty", "city-only"])
def test_open_requires_a_landmark_match_without_google_places_key(monkeypatch, has_city_candidate):
    from tool.streetview_query import _streetview

    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "")
    monkeypatch.setattr(_streetview, "_google_place_candidates", lambda *args: pytest.fail("Google Places was called"))
    rows = [{"name": "Colombo", "match_level": "city", "formatted_address": "Colombo, Sri Lanka",
             "location": {"lat": 6.93, "lon": 79.85}}] if has_city_candidate else []
    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", lambda **kwargs:
                        Observation(ok=True, result={"results": rows, "applied": {"provider": "opencage"}}))
    provider = FakeStreetviewProvider()
    opened = _call("open", inputs={"area": "Secretariat Halt Colombo"}, provider=provider)

    expected = "insufficient_match" if has_city_candidate else "no_result"
    assert not opened.ok and opened.error_code == expected
    assert not opened.session and not provider.search_calls
    assert opened.diagnostics["attempts"] == [
        {"provider": "opencage", "stage": "place_resolution", "error_code": expected},
    ]


def test_open_does_not_cover_up_ambiguous_geocode_with_fallback(monkeypatch):
    from tool.streetview_query import _place_poi, _streetview

    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "test-places-key")
    monkeypatch.setattr(_streetview, "_google_place_candidates", lambda *args: pytest.fail("Google Places was called"))
    monkeypatch.setattr(_place_poi, "resolve_scoped_poi", lambda *args, **kwargs: pytest.fail("Overpass was called"))
    rows = [{"name": "Old Station", "formatted_address": "Old Station, York",
             "location": {"lat": lat, "lon": -1.1}} for lat in (53.95, 53.99)]
    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", lambda **kwargs:
                        Observation(ok=True, result={"results": rows, "applied": {"provider": "opencage"}}))
    provider = FakeStreetviewProvider()
    opened = _call("open", inputs={"area": "Old Station, York", "country_code": "GB"}, provider=provider)

    assert not opened.ok and opened.error_code == "ambiguous_place"
    assert not opened.session and not provider.search_calls
    assert opened.diagnostics["attempts"][0]["provider"] == "opencage"


def test_open_reports_conflicting_candidate_addresses_without_coordinates(monkeypatch):
    from tool.streetview_query import _place_poi

    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "")
    monkeypatch.setattr(_place_poi, "resolve_scoped_poi", lambda *args, **kwargs:
                        Observation(ok=False, error_code="missing_area"))
    addresses = [f"Old Station, {city}" for city in ("London", "Oxford", "Cambridge", "Edinburgh")]
    rows = [{"name": "Old Station", "formatted_address": address, "match_level": "station",
             "location": {"lat": 51.5, "lon": -0.1}} for address in addresses]
    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", lambda **kwargs:
                        Observation(ok=True, result={"results": rows, "applied": {"provider": "opencage"}}))
    provider = FakeStreetviewProvider()
    opened = _call("open", inputs={"area": "Old Station, York", "country_code": "GB"}, provider=provider)

    assert not opened.ok and opened.error_code == "insufficient_match"
    assert opened.result is None and opened.session is None and not provider.search_calls
    assert opened.diagnostics["place_candidates"] == [
        {"provider": "opencage", "name": "Old Station", "formatted_address": address, "match_level": "station"}
        for address in addresses[:3]
    ]


def test_chinese_road_name_cannot_confirm_the_requested_city(monkeypatch):
    candidate = {"name": "人民广场", "formatted_address": "上海市黄浦区南京西路", "match_level": "兴趣点",
                 "location": {"lon": 121.473, "lat": 31.232}}
    response = Observation(ok=True, result={"results": [candidate], "applied": {"provider": "amap"}})
    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", lambda **kwargs: response)
    monkeypatch.setattr(importlib.import_module("tool.poi_search.poi_search"), "execute", lambda **kwargs: response)
    provider = FakeStreetviewProvider()
    opened = _call("open", inputs={"area": "人民广场，南京", "country_code": "CN"}, provider=provider)
    assert not opened.ok and opened.error_code == "insufficient_match"
    assert not provider.search_calls and opened.result is None and opened.session is None
    assert opened.diagnostics["place_candidates"][0]["formatted_address"] == candidate["formatted_address"]


def test_open_can_find_panorama_after_a_scoped_overpass_match(monkeypatch):
    from tool.streetview_query import _place_poi, _streetview

    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "")
    monkeypatch.setattr(_streetview, "_google_place_candidates", lambda *args: pytest.fail("Google Places was called"))
    geocode_queries = []

    def geocode(*, purpose, inputs, ctx):
        geocode_queries.append(inputs["query"])
        row = {"name": "Rennes", "match_level": "city", "formatted_address": "Rennes, Brittany, France",
               "location": {"lat": 48.11, "lon": -1.68}}
        return Observation(ok=True, result={"results": [row], "applied": {"provider": "opencage"}})

    def osm_query(request):
        assert "nwr.near(area.local)" in request.ql
        return {"elements": [{"type": "node", "id": 17, "lat": 48.12, "lon": -1.67,
                              "tags": {"name": "Galerie Exemple", "name:en": "Example Gallery"}}]}

    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", geocode)
    monkeypatch.setattr(_place_poi, "geocode", geocode)
    provider = FakeStreetviewProvider([{
        "id": "rennes-panorama", "geometry": {"type": "Point", "coordinates": [-1.67, 48.12]},
        "thumb_1024_url": "https://example.test/rennes.jpg",
    }])
    ctx = RuntimeContext(extras={"osm_query_provider": SimpleNamespace(query=osm_query)})
    query = "Example Gallery, Rennes, France"
    opened = _call("open", inputs={"area": query, "country_code": "FR"}, provider=provider, ctx=ctx)

    assert opened.ok and opened.result["coverage"]
    assert opened.result["viewpoint"]["image_id"] == "rennes-panorama"
    assert geocode_queries == [query, "Rennes, France"]
    assert len(provider.search_calls) == 1
    applied = opened.result["applied"]
    assert applied["poi_provider"] == "overpass"
    assert applied["center"] == {"lat": 48.12, "lon": -1.67}
    assert applied["place_scope"]["scope_query"] == "Rennes, France"


@pytest.mark.parametrize("cancelled", [False, True], ids=["valid-primary", "cancel-after-primary"])
def test_open_uses_exact_geocode_without_calling_fallback(monkeypatch, cancelled):
    from tool.streetview_query import _place_poi, _streetview

    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "test-places-key")
    monkeypatch.setattr(_streetview, "_google_place_candidates", lambda *args: pytest.fail("Google Places was called"))
    monkeypatch.setattr(_place_poi, "resolve_scoped_poi", lambda *args, **kwargs: pytest.fail("Overpass was called"))
    control = CallControl()

    def geocode(*, purpose, inputs, ctx):
        if cancelled:
            control.cancelled.set()
        row = {"name": "Seoul City Hall", "formatted_address": "Seoul, South Korea",
               "location": {"lat": 37.5665, "lon": 126.978}}
        return Observation(ok=True, result={"results": [row], "applied": {"provider": "opencage"}})

    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", geocode)
    provider = FakeStreetviewProvider()
    token = current_call.set(control)
    try:
        opened = _call("open", inputs={"area": "Seoul City Hall, Seoul"}, provider=provider)
    finally:
        current_call.reset(token)

    if cancelled:
        assert not opened.ok and opened.error_code == "cancelled"
        assert not opened.session and not provider.search_calls
    else:
        assert opened.ok and opened.session and len(provider.search_calls) == 1
        assert opened.result["applied"]["geocode_provider"] == "opencage"


def test_open_with_no_nearby_images_is_no_coverage() -> None:
    provider = FakeStreetviewProvider()
    observation = _call(
        "open",
        inputs={"coordinates": [10.0, 50.0]},
        provider=provider,
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["coverage"] is False
    assert observation.result["viewpoint"] is None
    assert "跳过当前视图的 capture" in observation.result["next_action"]
    assert observation.session == "sv_0001"


def test_capture_skips_uncovered_session_and_still_accepts_earlier_covered_one(tmp_path: Any) -> None:
    provider = FakeStreetviewProvider()
    ctx = RuntimeContext(extras={"streetview_query_provider": provider}, image_store=FilesystemImageStore(tmp_path))
    covered = _call("open", inputs={"coordinates": [113.67, 34.89]}, ctx=ctx)
    empty = _call("open", inputs={"coordinates": [10, 50]}, ctx=ctx)
    assert covered.result["coverage"] and not empty.result["coverage"]
    blocked = _call("capture", inputs={"session": empty.session}, ctx=ctx)
    assert blocked.error_code == "no_coverage"
    assert not provider.get_calls and not provider.fetch_calls
    captured = _call("capture", inputs={"session": covered.session}, ctx=ctx)
    assert captured.ok and captured.result["image_id"]
    assert len(provider.fetch_calls) == 1


def test_navigate_moves_along_sequence() -> None:
    provider = FakeStreetviewProvider()
    ctx = RuntimeContext(extras={"streetview_query_provider": provider})
    opened = _call("open", inputs={"coordinates": [113.67, 34.89]}, provider=provider, ctx=ctx)
    assert opened.result is not None
    assert opened.result["viewpoint"]["image_id"] == "img_a"
    moved = _call(
        "navigate",
        inputs={"session": opened.session, "direction": "东"},
        provider=provider,
        ctx=ctx,
    )
    assert moved.ok is True
    assert moved.result is not None
    assert moved.result["moved"] is True
    assert moved.result["viewpoint"]["image_id"] == "img_b"
    assert moved.session == opened.session


@pytest.mark.parametrize("continuation", ["available", "absent", "cycle"])
def test_mapillary_navigate_requires_confirmed_sequence_position(monkeypatch, continuation):
    provider = MapillaryStreetviewProvider(access_token="fixture", endpoint="https://example.test",
                                          timeout_sec=2, user_agent="test")
    images = FakeStreetviewProvider().images
    cursors = []

    def serve(path, params, **kwargs):
        if path == "/images":
            return {"data": [images["img_b"]]}
        if path != "/image_ids":
            return images[path[1:]]
        after = params.get("after")
        cursors.append(after)
        if after and continuation == "available":
            return {"data": [{"id":"img_b"}, {"id":"img_c"}]}
        page = {"data": [{"id":"img_a"}]}
        if continuation != "absent":
            page["paging"] = {"next": "/image_ids?after=second"}
        return page

    monkeypatch.setattr(provider, "_get_json", serve)
    ctx = RuntimeContext(extras={"streetview_query_provider": provider})
    opened = _call("open", inputs={"coordinates":list(_image_lonlat(images["img_b"]))}, ctx=ctx)
    move = _call("navigate", inputs={"session":opened.session, "direction":"forward"}, ctx=ctx)
    assert cursors == ([None] if continuation == "absent" else [None, "second"])
    if continuation == "available":
        assert move.ok and move.result["moved"] and move.result["viewpoint"]["image_id"] == "img_c"
    else:
        assert not move.ok and move.error_code == "incomplete_sequence"
        stay = _call("navigate", inputs={"session":opened.session, "direction":"forward", "distance_m":0}, ctx=ctx)
        assert stay.ok and not stay.result["moved"] and stay.result["viewpoint"]["image_id"] == "img_b"


@pytest.mark.parametrize("args", [{"direction": "west"}, {"direction": "forward", "distance_m": 0}])
def test_sequence_keeps_current_view_when_no_requested_movement(args):
    provider = FakeStreetviewProvider()
    ctx = RuntimeContext(extras={"streetview_query_provider": provider})
    opened = _call("open", inputs={"coordinates": [113.67, 34.89]}, ctx=ctx)
    result = _call("navigate", inputs={"session": opened.session, **args}, ctx=ctx)
    assert result.ok and not result.result["moved"]
    assert result.result["viewpoint"] == opened.result["viewpoint"]
    if "distance_m" in args:
        assert result.result["applied"]["displacement_m"] == 0 and not provider.sequence_calls


@pytest.mark.parametrize("time_range,after,expected", [
    ("2018", "page2", "old"), ("earliest", "page2", "old"), ("latest", "page2", "recent"),
    ("2018", None, "partial_coverage_search"), ("earliest", None, "partial_coverage_search"),
])
def test_mapillary_history_passes_dates_and_checks_continuations(monkeypatch, time_range, after, expected):
    provider = MapillaryStreetviewProvider(access_token="fixture", endpoint="https://example.test",
                                          timeout_sec=2, user_agent="test")
    requests = []
    def serve(path, params, **kwargs):
        requests.append(dict(params))
        page2 = params.get("after") == "page2"
        date = "2018-01-01" if page2 else "2024-01-01"
        row = {"id": "old" if page2 else "recent", "lat": 52.5, "lon": 13.4, "captured_at": date}
        if page2:
            return {"data": [row]}
        return {"data": [row], "paging": {"next": "/images?after=page2" if after else "/next"}}

    monkeypatch.setattr(provider, "_get_json", serve)
    ctx = RuntimeContext(extras={"streetview_query_provider": provider})
    selection = _call("change_time", inputs={"area": {"lat": 52.5, "lon": 13.4}, "time_range": time_range}, ctx=ctx)
    assert len(requests) == (2 if after else 1)
    if time_range == "2018":
        assert all(r["start_captured_at"].startswith("2018-01-01") and r["end_captured_at"].startswith("2018-12-31") for r in requests)
    if after:
        assert selection.ok and selection.result["viewpoint"]["image_id"] == expected
    else:
        assert not selection.ok and selection.error_code == expected


def test_change_time_hits_year_and_miss_does_not_keep_current() -> None:
    provider = FakeStreetviewProvider()
    ctx = RuntimeContext(extras={"streetview_query_provider": provider})
    opened = _call("open", inputs={"coordinates": [113.67, 34.89]}, provider=provider, ctx=ctx)
    assert opened.result is not None
    assert opened.result["viewpoint"]["image_id"] == "img_a"
    hit = _call(
        "change_time",
        inputs={"session": opened.session, "time_range": "2023"},
        provider=provider,
        ctx=ctx,
    )
    assert hit.ok is True
    assert hit.result is not None
    assert hit.result["coverage"] is True
    assert hit.result["viewpoint"]["image_id"] == "img_2023"
    assert hit.result["viewpoint"]["captured_at"] == "2023-01-08"
    assert "2015-03-01" in hit.result["available_dates"]
    miss = _call(
        "change_time",
        inputs={"session": opened.session, "time_range": "2010"},
        provider=provider,
        ctx=ctx,
    )
    assert miss.ok is True
    assert miss.result is not None
    assert miss.result["coverage"] is False
    assert miss.result["viewpoint"] is None
    assert "2010-01-01" not in miss.result["available_dates"]


def test_change_time_earliest_picks_oldest_captured_at() -> None:
    provider = FakeStreetviewProvider()
    observation = _call(
        "change_time",
        inputs={"area": {"lat": 34.89, "lon": 113.67}, "time_range": "earliest"},
        provider=provider,
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["coverage"] is True
    assert observation.result["viewpoint"]["image_id"] == "img_old"
    assert observation.result["viewpoint"]["captured_at"] == "2015-03-01"


def test_capture_writes_image_store_and_pano_heading(tmp_path: Any) -> None:
    provider = FakeStreetviewProvider()
    store = FilesystemImageStore(tmp_path / "store")
    ctx = RuntimeContext(
        extras={"streetview_query_provider": provider},
        image_store=store,
    )
    opened = _call("open", inputs={"coordinates": [113.67, 34.89]}, provider=provider, ctx=ctx)
    plain = _call(
        "capture",
        inputs={"session": opened.session},
        provider=provider,
        ctx=ctx,
    )
    assert plain.ok is True
    assert plain.result is not None
    assert plain.result["image_id"]
    assert "image_ids" in plain.artifacts
    assert any("不是全景" in item for item in plain.result["assumptions"])
    assert plain.result["applied"]["heading"] == 90.0
    assert provider.fetch_calls

    east = _call(
        "navigate",
        inputs={"session": opened.session, "direction": "forward", "distance_m": 200},
        provider=provider,
        ctx=ctx,
    )
    assert east.result is not None
    assert east.result["viewpoint"]["image_id"] == "img_c"
    pano = _call(
        "capture",
        inputs={"session": opened.session, "heading": 45, "pitch": 0, "fov": 80},
        provider=provider,
        ctx=ctx,
    )
    assert pano.ok is True
    assert pano.result is not None
    assert pano.result["applied"]["heading"] == 45
    assert pano.result["applied"]["pano"] is True
    assert pano.result["applied"]["width"] == 640
    assert pano.result["applied"]["height"] == 480
    leftover = list((tmp_path / "store").glob("img_*.*"))
    assert leftover == []


def test_capture_delivery_failure_discards_image(tmp_path: Any) -> None:
    store = FilesystemImageStore(tmp_path)
    received = []

    def consume(image_id: str) -> None:
        received.append(image_id)
        store.resolve(image_id)
        raise ValueError("private encoder details")

    provider = FakeStreetviewProvider()
    ctx = RuntimeContext(extras={"_streetview_image_consumer": consume}, image_store=store)
    opened = _call("open", inputs={"coordinates": [113.67, 34.89]}, provider=provider, ctx=ctx)
    captured = _call("capture", inputs={"session": opened.session}, ctx=ctx)
    assert not captured.ok and captured.error_code == "image_delivery_failed"
    assert captured.diagnostics == {"provider": "fake", "stage": "image_delivery"}
    assert captured.result is None and not captured.artifacts
    assert "private" not in captured.error
    assert len(received) == 1
    with pytest.raises(FileNotFoundError):
        store.resolve(received[0])


def test_allow_real_api_false_without_provider_is_unavailable() -> None:
    observation = execute(
        "streetview_query",
        "open",
        purpose="闸门",
        inputs={"coordinates": [113.67, 34.89]},
        ctx=RuntimeContext(),
    )
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"
    assert observation.error is not None
    assert "ALLOW_REAL_TOOL_API" in observation.error


def test_allow_real_api_true_mapillary_missing_token_is_unavailable(monkeypatch: Any) -> None:
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("STREETVIEW_PROVIDER", "mapillary")
    monkeypatch.setenv("MAPILLARY_ACCESS_TOKEN", "")
    monkeypatch.setenv("MAPILLARY_TOKEN", "")
    observation = execute(
        "streetview_query",
        "open",
        purpose="缺令牌",
        inputs={"coordinates": [113.67, 34.89]},
        ctx=RuntimeContext(),
    )
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"
    assert observation.error is not None
    assert "MAPILLARY" in observation.error


def test_mapillary_search_sends_radius_and_token(monkeypatch: Any) -> None:
    calls: list[str] = []

    class _FakeHttpResponse(BytesIO):
        def __init__(self, payload: Any) -> None:
            super().__init__(json.dumps(payload).encode("utf-8"))

    def fake_urlopen(request: Any, timeout: float = 0) -> _FakeHttpResponse:
        del timeout
        calls.append(request.full_url)
        return _FakeHttpResponse(
            {
                "data": [
                    {
                        "id": "mly_1",
                        "captured_at": 1_557_619_200_000,
                        "compass_angle": 12,
                        "geometry": {"type": "Point", "coordinates": [113.67, 34.89]},
                        "sequence": "seq",
                        "is_pano": False,
                        "thumb_1024_url": "https://example.test/m.jpg",
                    }
                ]
            }
        )

    monkeypatch.setattr("tool.streetview_query._streetview.urllib.request.urlopen", fake_urlopen)
    provider = MapillaryStreetviewProvider(
        access_token="test-token",
        endpoint="https://graph.mapillary.com",
        timeout_sec=5.0,
        user_agent="geoagent-test",
    )
    rows = provider.search_images(
        ImageSearchRequest(
            bbox=BBox(west=113.6, south=34.8, east=113.7, north=34.9),
            limit=20,
        )
    )
    assert rows and rows[0]["id"] == "mly_1"
    assert calls
    parsed = urlparse(calls[0])
    query = parse_qs(parsed.query)
    assert query["access_token"] == ["test-token"]
    assert "bbox" not in query
    assert query["lat"] == ["34.85"]
    assert query["lng"] == ["113.65"]
    assert query["radius"] == ["50"]
    assert query["limit"] == ["20"]
    fields = query["fields"][0]
    assert "id" in fields
    assert "geometry" in fields
    assert "thumb_1024_url" not in fields


@pytest.mark.parametrize("detail,expected", [
    ({"id": "candidate", "geometry": {"coordinates": [13.4002, 52.5]}}, "matched"),
    ({"id": "candidate", "geometry": {"coordinates": [13.5, 52.5]}}, "outside"),
    ({"id": "candidate"}, "unknown"),
    ({"id": "other", "geometry": {"coordinates": [13.4, 52.5]}}, "unknown"),
])
def test_mapillary_candidate_position_is_verified_by_id(monkeypatch, detail, expected):
    provider = MapillaryStreetviewProvider(access_token="fixture", endpoint="https://example.test",
                                           timeout_sec=2, user_agent="test")
    paths = []

    def fixture(path, params, **kwargs):
        paths.append(path)
        return {"data": [{"id": "candidate"}]} if path == "/images" else detail

    monkeypatch.setattr(provider, "_get_json", fixture)
    ctx = RuntimeContext(extras={"streetview_query_provider": provider})
    response = _call("open", inputs={"coordinates": [13.4, 52.5]}, ctx=ctx)
    assert paths == ["/images", "/candidate"]
    if expected == "unknown":
        assert response.error_code == "panorama_location_unknown" and "candidate" in response.error
    elif expected == "outside":
        assert response.ok and not response.result["coverage"]
    else:
        assert response.ok and response.result["viewpoint"]["lon"] == 13.4002
        assert response.result["applied"]["center"]["lon"] == 13.4


def test_mapillary_bbox_requests_and_filters_the_whole_rectangle(monkeypatch):
    provider = MapillaryStreetviewProvider(access_token="fixture", endpoint="https://example.test",
                                           timeout_sec=2, user_agent="test")
    rows = [{"id": "outside", "lat": 52.5011, "lon": 13.4},
            {"id": "inside", "lat": 52.5, "lon": 13.409}]

    def fixture(path, params, **kwargs):
        if "radius" in params:
            assert params["radius"] == "50"
            return {"data": []}
        assert params["bbox"] == "13.39,52.499,13.41,52.501" and "radius" not in params
        return {"data": rows}

    monkeypatch.setattr(provider, "_get_json", fixture)
    ctx = RuntimeContext(extras={"streetview_query_provider": provider})
    area = {"bbox": [13.39, 52.499, 13.41, 52.501]}
    response = _call("open", inputs={"area": area}, ctx=ctx)
    assert response.ok and response.result["viewpoint"]["image_id"] == "inside"
    rows.pop()
    response = _call("open", inputs={"area": area}, ctx=ctx)
    assert response.ok and not response.result["coverage"]


@pytest.mark.parametrize("truncation", ["limit", "next", "complete"])
def test_mapillary_small_rectangle_uses_enclosing_circle_and_handles_truncation(monkeypatch, truncation):
    provider = MapillaryStreetviewProvider(access_token="fixture", endpoint="https://example.test",
                                           timeout_sec=2, user_agent="test")

    def fixture(path, params, **kwargs):
        assert 30 < int(params["radius"]) <= 50 and "bbox" not in params
        n = int(params["limit"]) if truncation == "limit" else 1
        outside = [{"id": str(i), "lat": 52.51685, "lon": 13.37675} for i in range(n)]
        return {"data": outside, "paging": {"next": "cursor"} if truncation == "next" else {}}

    monkeypatch.setattr(provider, "_get_json", fixture)
    ctx = RuntimeContext(extras={"streetview_query_provider": provider})
    response = _call("open", inputs={"area": {"bbox": [13.3764, 52.5164, 13.3771, 52.5168]}}, ctx=ctx)
    if truncation == "complete":
        assert response.ok and not response.result["coverage"]
    else:
        assert response.error_code == "partial_coverage_search"


@pytest.mark.parametrize("first_page,expected_error", [
    ({"data": [{"id": "position_unknown"}]}, "panorama_location_unknown"),
    ({"data": [{"id": "beyond_box", "lat": 52.503, "lon": 13.4}], "paging": {"next": "cursor"}}, None),
])
def test_mapillary_large_rectangle_empty_full_query_after_partial_probe(monkeypatch, first_page, expected_error):
    provider = MapillaryStreetviewProvider(access_token="fixture", endpoint="https://example.test",
                                           timeout_sec=2, user_agent="test")
    paths = []

    def fixture(path, params, **kwargs):
        paths.append(path)
        if path != "/images":
            return {"id": "position_unknown"}
        return {"data": []} if "bbox" in params else first_page

    monkeypatch.setattr(provider, "_get_json", fixture)
    ctx = RuntimeContext(extras={"streetview_query_provider": provider})
    response = _call("open", inputs={"area": {"bbox": [13.39, 52.499, 13.41, 52.501]}}, ctx=ctx)
    assert paths.count("/images") == 2
    if expected_error:
        assert response.error_code == expected_error and "position_unknown" in response.error
    else:
        assert response.ok and response.result["coverage"] is False


@pytest.mark.parametrize("cross_segment", [False, True])
def test_baidu_second_navigation_fetches_destination_road_links(monkeypatch, cross_segment):
    from tool.streetview_query._baidu import BaiduPanoramaProvider, wgs84_to_bdmc

    provider = BaiduPanoramaProvider()
    positions = {name: wgs84_to_bdmc(113.67 + i * 0.0002, 34.89)
                 for i, name in enumerate(("A", "B", "C"))}
    hops = {"A": ["B"], "B": ["A", "C"], "C": ["B"]}
    details = []

    def row(pid):
        x, y = positions[pid]
        return {"PID": pid, "X": x * 100, "Y": y * 100}

    def fixture(params, **kwargs):
        if params["qt"] == "qsdata":
            return {"content": {"id": "A"}}
        sid = params["sid"]
        details.append(sid)
        neighbours = [row(pid) for pid in hops[sid]]
        if cross_segment:
            return {"content": [{**row(sid), "Roads": [{"IsCurrent": 1, "Panos": [row(sid)]},
                                                         {"IsCurrent": 0, "Panos": None}], "Links": neighbours}]}
        return {"content": [{**row(sid), "Roads": [{"Panos": neighbours}]}]}

    monkeypatch.setattr(provider, "_get_json", fixture)
    ctx = RuntimeContext(extras={"streetview_query_provider": provider})
    op = _call("open", inputs={"coordinates": [113.67, 34.89]}, ctx=ctx)
    assert op.ok and op.result["viewpoint"]["image_id"] == "A"
    for expected in ("B", "C"):
        nav = _call("navigate", inputs={"session": op.session, "direction": 90}, ctx=ctx)
        assert nav.ok and nav.result["moved"] and nav.result["viewpoint"]["image_id"] == expected
    assert details == ["A", "B"]


def test_baidu_sdata_exposes_immediate_road_neighbors_and_linked_segments():
    from tool.streetview_query._baidu import _record_from_sdata

    def point(pid, order):
        return {"PID": pid, "Order": order, "X": 1352060000 + order * 1000, "Y": 363999000}

    raw = {
        "Roads": [{"IsCurrent": 1, "Panos": [point("distant", 3), point("next", 2), point("current", 1), point("prev", 0)]},
                  {"IsCurrent": 0, "Panos": [point("unlinked", 0)]}],
        "Links": [point("turn", 0), point("next", 2), {"PID": "prev"}],
    }
    neighbors = _record_from_sdata(raw, panoid="current")["neighbors"]
    assert sorted(p["id"] for p in neighbors) == ["next", "prev", "turn"]


def test_mapillary_capture_keeps_the_opened_provider_when_google_is_default(monkeypatch: Any) -> None:
    record = {
        "id": "mly_1", "geometry": {"type": "Point", "coordinates": [139.7005, 35.6595]},
        "compass_angle": 12, "is_pano": False, "thumb_1024_url": "https://images.example.test/camera.jpg",
    }
    visited = []

    def fake_urlopen(request: Any, timeout: float = 0) -> BytesIO:
        url = urlparse(request.full_url)
        visited.append(url.path)
        if url.netloc == "images.example.test":
            return BytesIO(_jpeg_bytes())
        assert url.netloc == "graph.mapillary.com"
        return BytesIO(json.dumps({"data": [record]} if url.path == "/images" else record).encode())

    monkeypatch.setenv("MAPILLARY_ENDPOINT", "https://graph.mapillary.com")
    monkeypatch.setenv("MAPILLARY_ACCESS_TOKEN", "test-token")
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("STREETVIEW_PROVIDER", "google")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    ctx = RuntimeContext()
    opened = _call("open", inputs={"coordinates": [139.7005, 35.6595], "provider": "mapillary"}, ctx=ctx)
    assert opened.ok and opened.result["coverage"]
    captured = _call("capture", inputs={"session": opened.session, "heading": 90}, ctx=ctx)
    assert captured.ok and captured.result["applied"]["provider"] == "mapillary"
    assert captured.result["applied"]["heading"] == 12
    assert visited == ["/images", "/mly_1", "/camera.jpg"]


def test_mapillary_malformed_search_is_not_a_coverage_miss(monkeypatch: Any) -> None:
    monkeypatch.setenv("MAPILLARY_ACCESS_TOKEN", "test-token")
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: BytesIO(b'{"data":null}'))
    opened = _call("open", inputs={"coordinates": [139.7005, 35.6595], "provider": "mapillary"}, ctx=RuntimeContext())
    assert not opened.ok and opened.result is None and opened.error_code == "provider_error"


def _jpeg_bytes(color: tuple[int, int, int] = (40, 80, 120)) -> bytes:
    image = Image.new("RGB", (32, 24), color=color)
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


_FakeHttpResponse = BytesIO


def _google_ok_payload() -> list[Any]:
    panoid = "ABCDEFGHIJKLMNOPQRSTUV"
    hist_id = "HISTPANO1234567890123A"
    return [
        [0],
        [
            None,
            [None, panoid],
            None,
            [None, None, [["Shibuya"]]],
            None,
            [
                [
                    None,
                    [
                        [None, None, 35.6595, 139.7005],
                        None,
                        [47.0],
                    ],
                    None,
                    [
                        [
                            [
                                [None, hist_id],
                                None,
                                [[None, None, 35.6600, 139.7010]],
                            ]
                        ]
                    ],
                    None,
                    None,
                    None,
                    None,
                    [[0, [2018, 7]]],
                ]
            ],
            [None, None, None, None, None, None, None, [2019, 5]],
        ],
    ]


def test_google_area_time_selection_preserves_other_dates_and_distinguishes_no_panorama(monkeypatch: Any) -> None:
    points = []

    def lookup(url: str, *, data: bytes, **kwargs: Any) -> bytes:
        assert "SingleImageSearch" in url
        _, _, lat, lon = json.loads(data)[1][0]
        points.append((lon, lat))
        payload = _google_ok_payload() if lon == 139.7005 else [[5, "generic", "Search returned no images."]]
        return json.dumps(payload).encode()

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("STREETVIEW_PROVIDER", "google")
    monkeypatch.setattr("tool.streetview_query._google._http_bytes", lookup)
    ctx = RuntimeContext()
    first = _call("change_time", inputs={"area": {"lon": 139.7005, "lat": 35.6595}, "time_range": "earliest"}, ctx=ctx)
    assert first.ok and first.result["spatial_coverage"] and first.result["coverage"]
    assert first.result["viewpoint"]["captured_at"] == "2018-07"
    assert first.result["viewpoint"]["captured_at_precision"] == "month"
    for day in ("2018-07-01", "2018-07-02", {"start": "2018-06-28", "end": "2018-07-11"}):
        uncertain = _call("change_time", inputs={"session": first.session, "time_range": day}, ctx=ctx)
        assert not uncertain.ok and uncertain.error_code == "date_precision_insufficient"
    month = _call("change_time", inputs={"session": first.session, "time_range": "2018-07"}, ctx=ctx)
    assert month.ok and month.result["coverage"] and month.result["viewpoint"]["captured_at"] == "2018-07"
    assert first.diagnostics == {"stage": "time_selection", "provider": "google"}
    missed = _call("change_time", inputs={"session": first.session, "time_range": "2000"}, ctx=ctx)
    assert missed.ok and missed.result["spatial_coverage"] and not missed.result["coverage"]
    assert missed.result["available_dates"] == ["2018-07", "2019-05"]
    assert "available_dates" in missed.result["next_action"]
    assert missed.result["viewpoint"] is None
    assert _call("capture", inputs={"session": first.session}, ctx=ctx).error_code == "no_coverage"
    latest = _call("change_time", inputs={"session": first.session, "time_range": "latest"}, ctx=ctx)
    assert latest.ok and latest.result["viewpoint"]["image_id"] == "ABCDEFGHIJKLMNOPQRSTUV"
    empty = _call("change_time", inputs={"area": {"lon": 13.4, "lat": 52.5}, "time_range": "latest"}, ctx=ctx)
    assert empty.ok and not empty.result["spatial_coverage"] and not empty.result["coverage"]
    assert empty.result["available_dates"] == [] and empty.session != first.session
    assert points == [(139.7005, 35.6595), (13.4, 52.5)]


@pytest.mark.parametrize(("provider", "precision", "expected"), [
    ("google", None, "2018-07"),
    ("google", "day", "2018-07-01"),
    ("mapillary", None, "2018-07-01"),
])
def test_restore_capture_date_precision(provider, precision, expected):
    from tool.streetview_query._streetview import _load_session, restore_runtime_context

    ctx = RuntimeContext()
    viewpoint = {"image_id": "PHOTO0001", "lat": 35.6, "lon": 139.7, "captured_at": "2018-07-01"}
    if precision:
        viewpoint["captured_at_precision"] = precision
    restore_runtime_context({"session": "sv_0001", "coverage": True, "applied": {"provider": provider},
                             "viewpoint": viewpoint}, ctx)
    assert _load_session({"session": "sv_0001"}, ctx, required=True).captured_at == expected


@pytest.mark.parametrize("spatial_neighbor", [False, True])
def test_google_navigation_uses_spatial_neighbors_and_excludes_timeline(monkeypatch: Any, spatial_neighbor: bool) -> None:
    requests = []

    def lookup(url: str, **kwargs: Any) -> bytes:
        requests.append(url)
        payload = _google_ok_payload()
        metadata = payload[1][5][0]
        links = metadata[3][0]
        # A malformed unrelated link still occupies its original timeline index.
        links.insert(0, None)
        metadata[8][0][0] = 1
        if spatial_neighbor:
            links.append([[None, "SPATIAL_NEIGHBOR"], None, [[None, None, 35.6596, 139.7006]]])
        return json.dumps(payload).encode()

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("STREETVIEW_PROVIDER", "google")
    monkeypatch.setattr("tool.streetview_query._google._http_bytes", lookup)
    ctx = RuntimeContext()
    opened = _call("open", inputs={"coordinates": [139.7005, 35.6595]}, ctx=ctx)
    moved = _call("navigate", inputs={"session": opened.session, "direction": "forward"}, ctx=ctx)
    assert moved.ok and moved.result["moved"] is spatial_neighbor
    expected = "SPATIAL_NEIGHBOR" if spatial_neighbor else "ABCDEFGHIJKLMNOPQRSTUV"
    assert moved.result["viewpoint"]["image_id"] == expected
    assert moved.diagnostics == {"provider": "google", "stage": "navigation"}
    assert len(requests) == 1
    dated = _call("change_time", inputs={"session": opened.session, "time_range": "2018"}, ctx=ctx)
    if spatial_neighbor:
        # The mock resolves the new point to A again. B's history is unverified.
        assert dated.error_code == "panorama_metadata_unavailable"
        assert len(requests) == 2
    else:
        assert dated.ok and dated.result["spatial_coverage"] and dated.result["coverage"]
        assert len(requests) == 1


def test_google_navigation_loads_the_current_panorama_links_at_each_hop(monkeypatch):
    points = [139.7005, 139.7007, 139.7009]
    calls = []

    def lookup(url, *, data, **kwargs):
        _, _, _, lon = json.loads(data)[1][0]
        index = points.index(lon)
        calls.append(lon)
        payload = _google_ok_payload()
        body = payload[1]
        body[1][1] = "ABC"[index] * 22
        metadata = body[5][0]
        metadata[1][0][3] = lon
        links = []
        if index < 2:
            links.append([[None, "ABC"[index + 1] * 22], None, [[None, None, 35.6595, points[index + 1]]]])
        metadata[3][0] = links
        metadata[8] = []
        return json.dumps(payload).encode()

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr("tool.streetview_query._google._http_bytes", lookup)
    ctx = RuntimeContext()
    opened = _call("open", inputs={"coordinates": [points[0], 35.6595], "provider": "google"}, ctx=ctx)
    assert opened.ok
    for expected, moved in (("B", True), ("C", True), ("C", False), ("C", False)):
        obs = _call("navigate", inputs={"session": opened.session, "direction": "east"}, ctx=ctx)
        assert obs.ok and obs.result["moved"] is moved
        assert obs.result["viewpoint"]["image_id"] == expected * 22
    assert calls == points


def test_navigate_toward_east_uses_one_connected_link_even_if_shorter_than_requested():
    from tool.streetview_query import _streetview as street

    west = street.ImageRecord("west", lat=0, lon=-0.00018)
    east = street.ImageRecord("east", lat=0, lon=0.00018)
    view = street.StreetviewSession("view", "google", lat=0, lon=0, image_id="start",
                                    neighbors=[west, east], coverage=True)
    assert street._step_along_neighbors(view, bearing=90, step_sign=None, distance_m=30) == east
    view.neighbors = [west]
    assert street._step_along_neighbors(view, bearing=90, step_sign=None, distance_m=30) is None


def test_mapillary_positive_pitch_samples_above_the_horizon():
    from tool.streetview_query._streetview import _project_pano

    panorama = Image.new("RGB", (360, 180), "blue")
    panorama.paste("green", (0, 90, 360, 180))
    for angle, color in [(35, (0, 0, 255)), (-35, (0, 128, 0))]:
        view = _project_pano(panorama, heading=0, pitch=angle, fov=75, width=3, height=3)
        assert view.getpixel((1, 1)) == color


def test_baidu_change_time_by_area_queries_metadata_before_filtering(monkeypatch: Any) -> None:
    from tool.streetview_query import _baidu

    calls = []
    x, y = _baidu.wgs84_to_bdmc(113.67, 34.89)

    def get_json(url: str, **kwargs: Any) -> dict[str, Any]:
        operation = parse_qs(urlparse(url).query)["qt"][0]
        calls.append(operation)
        if operation == "qsdata":
            return {"content": {"id": "current"}}
        assert operation == "sdata"
        return {"content": [{"X": x * 100, "Y": y * 100, "Date": "20201001",
                             "TimeLine": [{"ID": "previous", "Date": "20150801"}]}]}

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("STREETVIEW_PROVIDER", "baidu")
    monkeypatch.setattr(_baidu, "_http_json", get_json)
    selected = _call("change_time", inputs={"area": {"lon": 113.67, "lat": 34.89}, "time_range": "2015"},
                     ctx=RuntimeContext())
    assert selected.ok and selected.result["spatial_coverage"] and selected.result["coverage"]
    assert selected.result["viewpoint"]["image_id"] == "previous"
    assert calls == ["qsdata", "sdata"]


def test_baidu_navigation_from_historical_edition_fetches_its_road_links(monkeypatch):
    from tool.streetview_query._baidu import BaiduPanoramaProvider, wgs84_to_bdmc

    provider = BaiduPanoramaProvider()
    x, y = wgs84_to_bdmc(113.67, 34.89)
    x_east, y_east = wgs84_to_bdmc(113.6702, 34.89)
    current = {"Date": "20241001", "TimeLine": [{"ID": "old", "Date": "20180801"}]}
    old = {"Date": "20180801", "Links": [{"PID": "east", "X": 100*x_east, "Y": 100*y_east}]}
    details = []
    def serve(params, **kwargs):
        if params["qt"] == "qsdata":
            return {"content": {"id": "current"}}
        details.append(params["sid"])
        data = {"current": current, "old": old}[params["sid"]]
        return {"content": [{"X": 100*x, "Y": 100*y, **data}]}

    monkeypatch.setattr(provider, "_get_json", serve)
    ctx = RuntimeContext(extras={"streetview_query_provider": provider})
    opened = _call("open", inputs={"coordinates": [113.67, 34.89]}, ctx=ctx)
    switched = _call("change_time", inputs={"session": opened.session, "time_range": "2018"}, ctx=ctx)
    moved = _call("navigate", inputs={"session": opened.session, "direction": 90}, ctx=ctx)
    assert switched.result["viewpoint"]["image_id"] == "old"
    assert moved.ok and moved.result["moved"] and moved.result["viewpoint"]["image_id"] == "east"
    assert details == ["current", "old"]


@pytest.mark.parametrize(("operation", "options"), [
    ("change_time", {"time_range": "earliest"}), ("navigate", {"direction": "forward"}),
])
def test_area_lookup_failure_preserves_panorama_diagnostics(monkeypatch: Any, operation: str, options: dict) -> None:
    from tool.streetview_query._streetview import EngineUnavailableError

    def failed_lookup(url: str, **kwargs: Any) -> bytes:
        raise EngineUnavailableError("Google 街景查询连接中断", "tls_eof", diagnostics={"retry_count": 1})

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("STREETVIEW_PROVIDER", "google")
    monkeypatch.setattr("tool.streetview_query._google._http_bytes", failed_lookup)
    outcome = _call(operation, inputs={"area": {"lon": 139.7005, "lat": 35.6595}, **options}, ctx=RuntimeContext())
    assert not outcome.ok and outcome.result is None and outcome.error_code == "tls_eof"
    assert outcome.diagnostics == {"provider": "google", "stage": "panorama_lookup", "retry_count": 1}


def test_zhengzhou_open_uses_baidu_and_navigate_does_not_rescan(monkeypatch: Any) -> None:
    calls: list[str] = []
    jpeg = _jpeg_bytes()

    def fake_urlopen(request: Any, timeout: float = 0) -> _FakeHttpResponse:
        del timeout
        url = request.full_url
        calls.append(url)
        parsed = urlparse(url)
        query = parse_qs(parsed.query)
        qt = (query.get("qt") or [""])[0]
        if qt == "qsdata":
            x = int(query["x"][0])
            y = int(query["y"][0])
            return _FakeHttpResponse(
                json.dumps({"content": {"id": "bd_1", "x": x * 100, "y": y * 100}}).encode("utf-8")
            )
        if qt == "sdata":
            base_x = 1_269_000_000
            base_y = 356_000_000
            for prior in calls:
                prior_q = parse_qs(urlparse(prior).query)
                if (prior_q.get("qt") or [""])[0] == "qsdata":
                    base_x = int(prior_q["x"][0]) * 100
                    base_y = int(prior_q["y"][0]) * 100
                    break
            payload = {
                "content": [
                    {
                        "Date": "20170920",
                        "X": base_x,
                        "Y": base_y,
                        "MoveDir": 90,
                        "Roads": [
                            {
                                "Panos": [
                                    {"PID": "bd_1", "X": base_x, "Y": base_y},
                                    {"PID": "bd_2", "X": base_x + 50_000, "Y": base_y},
                                ]
                            }
                        ],
                        "TimeLine": [],
                    }
                ]
            }
            return _FakeHttpResponse(json.dumps(payload).encode("utf-8"))
        if qt == "pr3d":
            assert "heading=45.0" in url or "heading=45" in url
            return _FakeHttpResponse(jpeg)
        raise AssertionError(url)

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("STREETVIEW_PROVIDER", "auto")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    ctx = RuntimeContext()
    opened = execute(
        "streetview_query",
        "open",
        purpose="郑州",
        inputs={"coordinates": [113.67, 34.89]},
        ctx=ctx,
    )
    assert opened.ok is True
    assert opened.result is not None
    assert opened.result["coverage"] is True
    assert opened.result["applied"]["provider"] == "baidu"
    assert opened.diagnostics == {"provider": "baidu", "stage": "panorama_lookup"}
    assert opened.result["viewpoint"]["image_id"] == "bd_1"
    assert opened.result["viewpoint"]["captured_at"] == "2017-09-20"
    assert all("mapsv0.bdimg.com" in item or "qt=qsdata" in item or "qt=sdata" in item for item in calls)
    assert any("qt=qsdata" in item for item in calls)
    assert any("qt=sdata" in item for item in calls)
    open_calls = len(calls)
    moved = execute(
        "streetview_query",
        "navigate",
        purpose="转向",
        inputs={"session": opened.session, "direction": "东"},
        ctx=ctx,
    )
    assert moved.ok is True
    assert moved.result is not None
    assert moved.result["moved"] is True
    assert moved.result["viewpoint"]["image_id"] == "bd_2"
    assert len(calls) == open_calls
    captured = execute(
        "streetview_query",
        "capture",
        purpose="截图",
        inputs={"session": opened.session, "heading": 45, "pitch": 0, "fov": 80},
        ctx=ctx,
    )
    assert captured.ok is True
    assert captured.result is not None
    assert captured.result["applied"]["heading"] == 45
    assert captured.diagnostics == {"provider": "baidu", "stage": "capture"}
    assert captured.result["applied"]["pano"] is True
    assert "images" not in captured.artifacts
    assert any("服务端按 heading" in item for item in captured.result["assumptions"])
    assert any("用后删除" in item for item in captured.result["assumptions"])
    assert any("qt=pr3d" in item for item in calls)


def test_tokyo_open_uses_google_and_capture_sends_heading(monkeypatch: Any) -> None:
    calls: list[tuple[str, str]] = []
    jpeg = _jpeg_bytes((90, 20, 20))

    def fake_urlopen(request: Any, timeout: float = 0) -> _FakeHttpResponse:
        del timeout
        url = request.full_url
        method = request.get_method()
        calls.append((method, url))
        if "SingleImageSearch" in url:
            body = json.dumps(_google_ok_payload()).encode("utf-8")
            return _FakeHttpResponse(body)
        if "streetviewpixels-pa.googleapis.com" in url:
            query = parse_qs(urlparse(url).query)
            assert query["yaw"] == ["90.0"]
            assert query["panoid"] == ["ABCDEFGHIJKLMNOPQRSTUV"]
            return _FakeHttpResponse(jpeg)
        raise AssertionError(url)

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("STREETVIEW_PROVIDER", "auto")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    ctx = RuntimeContext()
    opened = execute(
        "streetview_query",
        "open",
        purpose="东京",
        inputs={"coordinates": [139.7005, 35.6595]},
        ctx=ctx,
    )
    assert opened.ok is True
    assert opened.result is not None
    assert opened.result["applied"]["provider"] == "google"
    assert opened.diagnostics == {"provider": "google", "stage": "panorama_lookup"}
    assert opened.result["viewpoint"]["image_id"] == "ABCDEFGHIJKLMNOPQRSTUV"
    assert opened.result["viewpoint"]["captured_at"] == "2019-05"
    assert calls[0][0] == "POST"
    open_calls = len(calls)
    captured = execute(
        "streetview_query",
        "capture",
        purpose="截图",
        inputs={"session": opened.session, "heading": 90, "pitch": 10, "fov": 90},
        ctx=ctx,
    )
    assert captured.ok is True
    assert captured.result is not None
    assert captured.result["applied"]["heading"] == 90
    assert captured.diagnostics == {"provider": "google", "stage": "capture"}
    assert "images" not in captured.artifacts
    assert len(calls) == open_calls + 1
    assert calls[-1][0] == "GET"
    assert "streetviewpixels-pa.googleapis.com" in calls[-1][1]


def test_google_repeat_open_reuses_recent_metadata_in_its_runtime_session(monkeypatch: Any) -> None:
    from tool.streetview_query import _google

    calls = []
    now = [100.0]
    monkeypatch.setattr(_google, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    response = json.dumps(_google_ok_payload()).encode()

    def fake_urlopen(request, timeout=0):
        assert "SingleImageSearch" in request.full_url
        calls.append(request)
        return _FakeHttpResponse(response)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    args = {"coordinates": [139.7005, 35.6595], "provider": "google"}
    ctx = RuntimeContext()
    initial = _call("open", inputs=args, ctx=ctx)
    repeated = _call("open", inputs=args, ctx=ctx)
    assert initial.ok and repeated.ok
    assert initial.result["viewpoint"]["image_id"] == repeated.result["viewpoint"]["image_id"]
    assert len(calls) == 1
    assert _call("open", inputs=args, ctx=RuntimeContext()).ok
    assert len(calls) == 2
    now[0] += 61.0
    assert _call("open", inputs=args, ctx=ctx).ok
    assert len(calls) == 3


def test_seoul_place_name_and_coordinates_send_same_google_lookup(monkeypatch: Any) -> None:
    lon, lat = 126.9780, 37.5665
    geocoded = []
    requests = []

    def geocode(*, purpose: str, inputs: dict[str, Any], ctx: RuntimeContext) -> Observation:
        geocoded.append(inputs["query"])
        return Observation(ok=True, result={"results": [{"name": "Seoul City Hall", "location": {"lon": lon, "lat": lat}}]})

    def urlopen(request: Any, timeout: float = 0) -> _FakeHttpResponse:
        assert "SingleImageSearch" in request.full_url
        requests.append(json.loads(request.data)[1])
        payload = _google_ok_payload()
        payload[1][5][0][1][0] = [None, None, lat, lon]
        return _FakeHttpResponse(json.dumps(payload).encode())

    monkeypatch.setattr(importlib.import_module("tool.geocode.geocode"), "execute", geocode)
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("STREETVIEW_PROVIDER", "auto")
    monkeypatch.setenv("STREETVIEW_SEARCH_RADIUS_M", "75")
    for inputs in ({"area": "Seoul City Hall"}, {"coordinates": [lon, lat]}):
        # An earlier task used a Beijing bbox. The caller supplies a new point.
        ctx = RuntimeContext(active_area={"bbox": [116.0, 39.5, 116.7, 40.2]})
        opened = execute("streetview_query", "open", purpose="首尔市政厅", inputs=inputs, ctx=ctx)
        assert opened.ok and opened.result
        assert opened.result["applied"]["provider"] == "google"
        assert opened.result["applied"]["center"] == {"lat": lat, "lon": lon}
        assert opened.result["coverage"]
        assert opened.result["viewpoint"]["image_id"] == "ABCDEFGHIJKLMNOPQRSTUV"

    assert geocoded == ["Seoul City Hall"]
    assert requests == [[[None, None, lat, lon], 75]] * 2


def test_google_no_images_is_no_coverage(monkeypatch: Any) -> None:
    def fake_urlopen(request: Any, timeout: float = 0) -> _FakeHttpResponse:
        del timeout
        assert "SingleImageSearch" in request.full_url
        payload = [[5, "generic", "Search returned no images."]]
        return _FakeHttpResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    observation = execute(
        "streetview_query",
        "open",
        purpose="无覆盖",
        inputs={"coordinates": [139.7, 35.6], "provider": "google"},
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["coverage"] is False
    assert observation.result["viewpoint"] is None
    assert observation.diagnostics == {"provider": "google", "stage": "panorama_lookup"}


@pytest.mark.parametrize(("cause", "code", "calls"), [
    (urllib.error.URLError(ssl.SSLEOFError()), "tls_eof", 2),
    (urllib.error.URLError(ssl.SSLCertVerificationError()), "tls_certificate_failed", 1),
    (urllib.error.URLError(socket.gaierror(socket.EAI_NONAME, "private")), "dns_resolution_failed", 1),
    (IncompleteRead(b"private", 20), "remote_disconnected", 2),
])
def test_google_lookup_transport_diagnostics(monkeypatch: pytest.MonkeyPatch, cause: Exception,
                                            code: str, calls: int) -> None:
    requests = []

    class BrokenResponse(_FakeHttpResponse):
        def read1(self, size: int = -1) -> bytes:
            raise cause

    def urlopen(request: Any, timeout: float) -> _FakeHttpResponse:
        requests.append(request)
        if isinstance(cause, IncompleteRead):
            return BrokenResponse(b"")
        raise cause

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("STREETVIEW_SEARCH_RADIUS_M", "200")
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    opened = _call("open", inputs={"coordinates": [139.7, 35.6], "provider": "google"}, ctx=RuntimeContext())
    assert not opened.ok and opened.result is None and opened.error_code == code
    expected_stage = "response_body" if isinstance(cause, IncompleteRead) else "before_response_headers"
    assert opened.diagnostics == {"provider": "google", "stage": "panorama_lookup", "retry_count": calls - 1,
                                  "transport_stage": expected_stage}
    assert len(requests) == calls


def test_google_open_can_use_coverage_lookup_before_capture_and_resume_full_metadata(monkeypatch: Any) -> None:
    from tool.streetview_query._google import GoogleStreetviewProvider
    from tool.streetview_query._google_coverage import CoverageResult
    from tool.streetview_query._streetview import EngineUnavailableError, restore_runtime_context

    normal_lookup_available = False
    lon, lat = 139.7005, 35.6595
    pano_id = "ABCDEFGHIJKLMNOPQRSTUV"

    def fake_http(url, **kwargs):
        if "thumbnail" in url:
            assert parse_qs(urlparse(url).query)["panoid"] == [pano_id]
            return _jpeg_bytes()
        if normal_lookup_available:
            return json.dumps(_google_ok_payload()).encode()
        raise EngineUnavailableError("connection closed", "tls_eof",
                                     diagnostics={"transport_stage": "before_response_headers"})

    def coverage_lookup(self, query_lat, query_lon, radius):
        assert (query_lat, query_lon, radius) == (lat, lon, 50)
        rows = [{"id": pano_id, "lat": lat, "lon": lon, "is_pano": True}]
        return CoverageResult(rows, [])

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("STREETVIEW_SEARCH_RADIUS_M", "50")
    monkeypatch.setattr("tool.streetview_query._google._http_bytes", fake_http)
    monkeypatch.setattr(GoogleStreetviewProvider, "search_coverage", coverage_lookup)
    opened = _call("open", inputs={"coordinates": [lon, lat], "provider": "google"}, ctx=RuntimeContext())
    assert opened.ok and opened.result["coverage"] and opened.result["viewpoint"]["captured_at"] is None
    assert opened.diagnostics["stage"] == "coverage_lookup"
    assert opened.diagnostics["attempts"] == [{"stage": "panorama_lookup", "error_code": "tls_eof",
                                                "transport_stage": "before_response_headers"}]
    restored_ctx = RuntimeContext()
    restore_runtime_context(opened.result, restored_ctx)
    session = {"session": opened.session}
    assert _call("capture", inputs=session, ctx=restored_ctx).ok
    history = _call("change_time", inputs={**session, "time_range": "2018"}, ctx=restored_ctx)
    assert not history.ok and history.error_code == "tls_eof" and history.diagnostics["stage"] == "panorama_lookup"
    assert _call("capture", inputs=session, ctx=restored_ctx).ok
    normal_lookup_available = True
    history = _call("change_time", inputs={**session, "time_range": "2018"}, ctx=restored_ctx)
    assert history.ok and history.result["viewpoint"]["captured_at"] == "2018-07"

    full = _call("open", inputs={"coordinates": [lon, lat], "provider": "google"}, ctx=RuntimeContext())
    assert full.ok and full.result["viewpoint"]["sequence_id"] is not None
    restored_ctx = RuntimeContext()
    restore_runtime_context(full.result, restored_ctx)
    history = _call("change_time", inputs={"session": full.session, "time_range": "2018"}, ctx=restored_ctx)
    assert history.ok and history.result["viewpoint"]["captured_at"] == "2018-07"


@pytest.mark.parametrize("lookup_error", ["tls_eof", "rate_limited", "tls_certificate_failed"])
def test_google_open_preserves_primary_error_when_no_coverage_fallback_can_be_used(
    monkeypatch: Any, lookup_error: str,
) -> None:
    from tool.streetview_query._google import GoogleStreetviewProvider
    from tool.streetview_query._google_coverage import CoverageResult
    from tool.streetview_query._streetview import EngineUnavailableError

    calls = []

    def failing_http(*args, **kwargs):
        raise EngineUnavailableError("first request failed", lookup_error)

    def coverage_lookup(self, lat, lon, radius):
        calls.append((lat, lon, radius))
        return CoverageResult([], [])

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("STREETVIEW_SEARCH_RADIUS_M", "50")
    monkeypatch.setattr("tool.streetview_query._google._http_bytes", failing_http)
    monkeypatch.setattr(GoogleStreetviewProvider, "search_coverage", coverage_lookup)
    failed = _call("open", inputs={"coordinates": [139.7005, 35.6595], "provider": "google"}, ctx=RuntimeContext())
    assert not failed.ok and failed.error_code == lookup_error and failed.result is None
    assert failed.diagnostics["stage"] == "panorama_lookup"
    if lookup_error == "tls_eof":
        assert calls == [(35.6595, 139.7005, 50)]
        assert failed.diagnostics["attempts"][-1] == {"stage": "coverage_lookup", "error_code": "no_candidate"}
    else:
        assert calls == [] and "attempts" not in failed.diagnostics


def test_custom_google_metadata_endpoint_does_not_send_coordinates_to_coverage_endpoint(monkeypatch: Any) -> None:
    from tool.streetview_query._streetview import EngineUnavailableError

    def failing_http(url, **kwargs):
        assert url == "https://geo.example.test/panorama"
        raise EngineUnavailableError("lookup stalled", "timeout")

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("custom metadata must not trigger the public coverage lookup")

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("STREETVIEW_GOOGLE_META_ENDPOINT", "https://geo.example.test/panorama")
    monkeypatch.setattr("tool.streetview_query._google._http_bytes", failing_http)
    monkeypatch.setattr("tool.streetview_query._google.GoogleStreetviewProvider.search_coverage", unexpected_fallback)
    failed = _call("open", inputs={"coordinates": [139.7005, 35.6595], "provider": "google"}, ctx=RuntimeContext())
    assert not failed.ok and failed.error_code == "timeout"
    assert "attempts" not in failed.diagnostics


@pytest.mark.parametrize(("status", "code", "calls"), [
    (403, "permission_denied", 1), (429, "rate_limited", 1), (503, "provider_error", 2),
])
def test_google_capture_http_diagnostics(monkeypatch: pytest.MonkeyPatch, status: int, code: str, calls: int) -> None:
    thumbnails = []

    def urlopen(request: Any, timeout: float) -> _FakeHttpResponse:
        if "SingleImageSearch" in request.full_url:
            return _FakeHttpResponse(json.dumps(_google_ok_payload()).encode())
        thumbnails.append(request)
        raise urllib.error.HTTPError(request.full_url, status, "private", {}, BytesIO(b"private"))

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    ctx = RuntimeContext()
    opened = _call("open", inputs={"coordinates": [139.7005, 35.6595], "provider": "google"}, ctx=ctx)
    assert opened.ok and opened.session
    captured = _call("capture", inputs={"session": opened.session}, ctx=ctx)
    assert not captured.ok and captured.result is None and captured.error_code == code
    assert "private" not in (captured.error or "")
    assert captured.diagnostics == {"provider": "google", "stage": "capture",
                                    "http_status": status, "retry_count": calls - 1}
    assert len(thumbnails) == calls


def test_google_unreadable_reply_is_engine_unavailable(monkeypatch: Any) -> None:
    def fake_urlopen(request: Any, timeout: float = 0) -> _FakeHttpResponse:
        del timeout
        return _FakeHttpResponse(b"<<<not-json>>>")

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    observation = execute(
        "streetview_query",
        "open",
        purpose="坏回执",
        inputs={"coordinates": [139.7, 35.6], "provider": "google"},
        ctx=RuntimeContext(),
    )
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"
    assert observation.error is not None
    assert "JSON" in observation.error


def test_baidu_empty_content_is_no_coverage(monkeypatch: Any) -> None:
    def fake_urlopen(request: Any, timeout: float = 0) -> _FakeHttpResponse:
        del timeout
        return _FakeHttpResponse(json.dumps({"content": None}).encode("utf-8"))

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    observation = execute(
        "streetview_query",
        "open",
        purpose="无覆盖",
        inputs={"coordinates": [113.67, 34.89], "provider": "baidu"},
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["coverage"] is False


def test_provider_google_override_in_china(monkeypatch: Any) -> None:
    calls: list[str] = []

    def fake_urlopen(request: Any, timeout: float = 0) -> _FakeHttpResponse:
        del timeout
        calls.append(request.full_url)
        return _FakeHttpResponse(json.dumps(_google_ok_payload()).encode("utf-8"))

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    observation = execute(
        "streetview_query",
        "open",
        purpose="强制谷歌",
        inputs={"coordinates": [113.67, 34.89], "provider": "google"},
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["applied"]["provider"] == "google"
    assert any("SingleImageSearch" in item for item in calls)
    assert all("mapsv0.bdimg.com" not in item for item in calls)
