"""Resolve a qualified landmark against OpenStreetMap within its named locality."""

from __future__ import annotations

import re
import unicodedata

from tool._region import is_mainland_china
from tool.contract import Observation, RuntimeContext
from tool.geocode.geocode import execute as geocode
from tool.osm_query import _query as osm
from tool.poi_search._amap import _haversine_m, _valid_point
from tool.poi_search._osm import is_overpass_poi_id


# Scope lookups must return a locality, not a country, province, or arbitrary address.
_LOCALITIES = {"city", "town", "village", "municipality", "borough", "suburb", "neighbourhood",
               "city_district", "quarter", "hamlet", "locality"}
_ADMIN_OR_SETTLEMENT = _LOCALITIES | {"continent", "country", "territory", "state", "region",
                                      "province", "district", "county"}
_ALT_NAME_KEYS = ("alt_name", "alt_name:en", "alt_name:zh", "alt_name:zh-Hans", "alt_name:zh-Hant")
_NAME_KEYS = ("name", "name:en", "name:zh", "name:zh-Hans", "name:zh-Hant", "int_name",
              "official_name", "short_name", "loc_name", *_ALT_NAME_KEYS)
_RADIUS_M = 15000
_LIMIT = 16
_MEMORY_BYTES = 64 * 1024 * 1024


def _norm(text):
    return " ".join(unicodedata.normalize("NFKC", str(text or "")).casefold().split())


def _error(code, message, *, stage="place_resolution", provider="overpass"):
    return Observation(ok=False, error_code=code, error=message, diagnostics={"provider": provider, "stage": stage})


def _locality_center(rows, qualifiers, country_code):
    locality, *parents = map(_norm, qualifiers)
    centers = set()
    for row in rows:
        if not isinstance(row, dict) or _norm(row.get("match_level")) not in _LOCALITIES:
            continue
        address = [_norm(part) for part in re.split("[,，]", row.get("formatted_address") or "")]
        if locality not in {_norm(row.get("name")), address[0]}:
            continue
        if any(part not in address and part != _norm(country_code) for part in parents):
            continue
        location = row.get("location") or {}
        point = _valid_point(location.get("lat"), location.get("lon"))
        if point is not None:
            centers.add(point)
    return centers.pop() if len(centers) == 1 else None


def _landmarks(landmark, locality, center, ctx):
    scope = osm.QueryScope(kind=osm._KIND_AROUND_POINT, center=osm.GeoPoint(center.lat, center.lon), radius_m=_RADIUS_M)
    bounds = scope.routing_bounds()
    if bounds is None:  # A circle crossing 180° or a pole cannot use a single rectangular box.
        _, spatial_filter = osm._scope_prefix_and_filter(scope)
    else:
        west, south, east, north = bounds
        spatial_filter = f"({south:.7f},{west:.7f},{north:.7f},{east:.7f})"
    label = osm._ql_escape(landmark)
    city = osm._ql_escape(locality)
    # Ordinary names use the value index. OSM alternative-name tags may contain
    # a semicolon list; inspect only elements carrying that key inside the bbox.
    candidates = "".join(
        f'nwr["{key}"]{spatial_filter}(if:lrs_in("{label}",t["{key}"]));'
        if key in _ALT_NAME_KEYS else f'nwr["{key}"="{label}"]{spatial_filter};'
        for key in _NAME_KEYS
    )
    boundaries = "".join(f'area.regions["boundary"="administrative"]["admin_level"!="2"]["{key}"="{city}"];'
                         for key in ("name", "name:en", "name:zh", "int_name", "official_name"))
    # Regional mirrors deliberately fail over on an empty payload. A real locality node
    # proves this extract contains the search area even when it has no matching landmark.
    coverage = "".join(f'node["{key}"="{city}"]["place"]{spatial_filter};' for key in ("name", "name:en", "name:zh"))
    timeout = osm._env_timeout_int()
    # A circle alone could include a homonymous POI in a neighbouring municipality.
    # Require a containing named boundary or the POI's own matching addr:city as well.
    ql = (f"[out:json][timeout:{timeout}][maxsize:{_MEMORY_BYTES}];"
          f"({candidates})->.near;if(near.count(nwr)>0){{"
          f"is_in({center.lat:.7f},{center.lon:.7f})->.regions;"
          f"({boundaries})->.local;"
          f'(nwr.near(area.local);nwr.near["addr:city"="{city}"];);out center {_LIMIT};}}'
          f"else{{({coverage});out ids 1;}}")
    payload = osm._resolve_provider(ctx, scope=scope).query(osm.OsmQueryRequest(ql=ql, timeout_sec=timeout, operation="query"))
    rows = payload.get("elements") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return _error("provider_error", "Overpass 未返回有效地点列表")
    matches = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        identifier = f"{row.get('type')}/{row.get('id')}"
        tags = row.get("tags") or {}
        if not isinstance(tags, dict) or not is_overpass_poi_id(identifier):
            continue
        if tags.get("boundary") or tags.get("place") in _ADMIN_OR_SETTLEMENT:
            continue
        alias = next((v.strip() for key, value in tags.items() if key in _NAME_KEYS and isinstance(value, str)
                      for v in value.split(";") if _norm(v) == _norm(landmark)), None)
        location = row.get("center") or row
        point = _valid_point(location.get("lat"), location.get("lon"))
        if not alias or point is None or _haversine_m(center.lat, center.lon, point.lat, point.lon) > _RADIUS_M:
            continue
        matches[identifier] = {"provider_id": identifier, "source": "overpass", "name": tags.get("name") or alias,
                               "matched_name": alias, "location": {"lat": point.lat, "lon": point.lon, "crs": "wgs84"}}
    if len(rows) >= _LIMIT or len(matches) > 1:
        return _error("ambiguous_place", "指定区域内的同名地点无法唯一确定")
    if not matches:
        return _error("no_result", "指定区域内未找到名称完全匹配的 OpenStreetMap 地点")
    return Observation(ok=True, result={"results": list(matches.values()), "applied": {
        "provider": "overpass", "scope_query": locality, "scope_center": {"lat": center.lat, "lon": center.lon},
        "scope_radius_m": _RADIUS_M,
    }})


def resolve_scoped_poi(query: str, *, country_code: str | None, ctx: RuntimeContext | None, purpose: str) -> Observation:
    """Search a qualified 'landmark, city[, region, country]' if its scope can be verified."""
    parts = [part.strip() for part in re.split("[,，]", query)]
    if len(parts) < 2 or not all(parts) or country_code == "CN":
        return _error("missing_area", "海外地标名称缺少可独立核实的城市或地区")
    landmark, *qualifiers = parts
    scope_query = ", ".join(qualifiers)
    try:
        osm._check_call_control()
        inputs = {"query": scope_query, "direction": "forward", "provider": "global"}
        if country_code:
            inputs["country_code"] = country_code
        obs = geocode(purpose=purpose or "核对街景候选的搜索区域", inputs=inputs, ctx=ctx)
        osm._check_call_control()
        if not obs.ok and obs.error_code != "no_result":
            return obs
        center = _locality_center((obs.result or {}).get("results") or [], qualifiers, country_code)
        if center is None or is_mainland_china(center.lon, center.lat):
            return _error("missing_area", "未能核实唯一的海外城市或村镇搜索范围")
        outcome = _landmarks(landmark, qualifiers[0], center, ctx)
        osm._check_call_control()
        if outcome.ok:
            outcome.result["applied"]["scope_query"] = scope_query
        return outcome
    except osm.EngineUnavailableError as exc:
        diagnostics = {"provider": "overpass", "stage": "place_resolution", **exc.diagnostics}
        if exc.http_status:
            diagnostics["http_status"] = exc.http_status
        return Observation(ok=False, error_code=exc.error_code, error=str(exc), diagnostics=diagnostics)
