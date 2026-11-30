"""Bounded OpenStreetMap POI searches using the shared Overpass provider."""

from __future__ import annotations

import math
import re
from dataclasses import asdict
from typing import Any

from tool.contract import RuntimeContext
from tool.osm_query import _query as osm
from tool.osm_query._overpass import _FEATURE_TAGS
from tool.osm_query._regional import circle_bounds
from tool.poi_search._amap import (
    CRS_WGS84,
    BBox,
    EngineUnavailableError,
    GeoPoint,
    ParsedArea,
    PoiSearchRequest,
    SearchInputError,
    _clamp_radius,
    _AROUND_RADIUS_MAX,
    _DEFAULT_AROUND_RADIUS_M,
    _haversine_m,
    _MODE_AROUND,
    _MODE_DETAIL,
    _MODE_POLYGON,
    _MODE_TEXT,
    _previous_results,
    _valid_point,
)

_PROVIDER = "overpass"
_EARTH_RADIUS_M = 6_371_000
_NAME_SEED_RADIUS_M = 500
_OSM_ID = re.compile(r"(node|way|relation)/([1-9][0-9]{0,18})")
_TAG_KEY = re.compile(r"[A-Za-z0-9_:-]+")
_REGEX_META = re.compile(r"([.\\^$*+?{}\[\]()|])")
_NAME_KEYS = re.compile(r"^(name(:.*)?|official_name|alt_name|short_name|brand(:.*)?)$")
_POI_KEYS = "^(amenity|shop|tourism|leisure|office|craft|healthcare|historic|public_transport)$"
_CATEGORY_TAGS = {
    "cafe": {"amenity": "cafe"}, "coffee_shop": {"amenity": "cafe"},
    "咖啡馆": {"amenity": "cafe"}, "咖啡店": {"amenity": "cafe"},
    "restaurant": {"amenity": "restaurant"}, "餐厅": {"amenity": "restaurant"},
    "fast_food": {"amenity": "fast_food"}, "快餐": {"amenity": "fast_food"},
    "bar": {"amenity": "bar"}, "酒吧": {"amenity": "bar"}, "pub": {"amenity": "pub"},
    "pharmacy": {"amenity": "pharmacy"}, "药店": {"amenity": "pharmacy"},
    "hospital": {"amenity": "hospital"}, "医院": {"amenity": "hospital"},
    "bank": {"amenity": "bank"}, "银行": {"amenity": "bank"}, "atm": {"amenity": "atm"},
    "fuel": {"amenity": "fuel"}, "gas_station": {"amenity": "fuel"}, "加油站": {"amenity": "fuel"},
    "parking": {"amenity": "parking"}, "停车场": {"amenity": "parking"},
    "library": {"amenity": "library"}, "图书馆": {"amenity": "library"},
    "supermarket": {"shop": "supermarket"}, "超市": {"shop": "supermarket"},
    "convenience_store": {"shop": "convenience"}, "便利店": {"shop": "convenience"},
    "bakery": {"shop": "bakery"}, "面包店": {"shop": "bakery"},
    "shopping_mall": {"shop": "mall"}, "购物中心": {"shop": "mall"},
    "store": {"shop": "*"}, "shop": {"shop": "*"}, "商店": {"shop": "*"},
    "hotel": {"tourism": "hotel"}, "lodging": {"tourism": "hotel"}, "酒店": {"tourism": "hotel"},
    "museum": {"tourism": "museum"}, "博物馆": {"tourism": "museum"},
    "tourist_attraction": {"tourism": "attraction"}, "attraction": {"tourism": "attraction"},
    "景点": {"tourism": "attraction"}, "viewpoint": {"tourism": "viewpoint"},
    "train_station": {"railway": "station"}, "火车站": {"railway": "station"},
    "bus_station": {"amenity": "bus_station"}, "公交站": {"highway": "bus_stop"},
}
_CATEGORY_RESULT_KEYS = (
    "amenity", "shop", "tourism", "leisure", "office", "craft", "healthcare",
    "historic", "public_transport", "railway", "aeroway", "man_made", "building",
)


def is_overpass_poi_id(value: str) -> bool:
    return isinstance(value, str) and _OSM_ID.fullmatch(value) is not None


def overpass_request(
    area: ParsedArea,
    query: str,
    categories: str,
    radius_m: float | None,
    top_k: int,
    country_code: str | None,
    language: Any,
) -> PoiSearchRequest:
    if area.bbox is not None or area.polygon is not None:
        mode = _MODE_POLYGON
    elif area.center is not None:
        mode = _MODE_AROUND
    else:
        mode = _MODE_TEXT
    # A geocoded POI name gives a tighter seed than the center of a named city.
    default_radius = _NAME_SEED_RADIUS_M if mode == _MODE_TEXT and query and not area.text else _DEFAULT_AROUND_RADIUS_M
    used_radius = None if mode == _MODE_POLYGON else _clamp_radius(
        radius_m if radius_m is not None else area.radius_m,
        default=default_radius,
    )
    return PoiSearchRequest(
        mode=mode, top_k=top_k, keywords=query or None, types=categories or None,
        city=area.text, center=area.center, bbox=area.bbox, scope_polygon=area.polygon,
        radius_m=used_radius, language=language.strip() if isinstance(language, str) and language.strip() else None,
        country_code=country_code,
    )


class OverpassPoiSearchProvider:
    name = _PROVIDER
    max_top_k = 50

    def __init__(self, ctx: RuntimeContext | None) -> None:
        self._ctx = ctx

    def search(self, request: PoiSearchRequest) -> dict[str, Any]:
        timeout = osm._env_timeout_int()
        center = request.center
        bbox = request.bbox
        scope_geocode = None
        radius = None
        selectors: list[str] = []
        limit = request.top_k
        if request.mode == _MODE_DETAIL:
            selectors = _detail_selectors(request.poi_ids or "")
            if bbox is None and center is not None:
                bbox = _circle_bounds(center, 1)
            if bbox is None:
                bbox = _previous_detail_bounds(request.poi_ids or "", self._ctx)
        else:
            names = _terms(request.keywords)
            category_filters = _category_filters(request.types)
            if request.scope_polygon is not None:
                points = request.scope_polygon
                if len(set(points)) < 3:
                    raise SearchInputError("Overpass POI 多边形至少需要三个不同坐标", "invalid_area")
                lons, lats = zip(*points, strict=True)
                bbox = BBox(min(lons), min(lats), max(lons), max(lats))
                _validate_bounds(bbox, broad=not names and not request.types)
                spatial_scope = osm.QueryScope(kind=osm._KIND_POLY, polygon=points)
            elif bbox is not None:
                _validate_bounds(bbox, broad=not names and not request.types)
                spatial_scope = osm.QueryScope(kind=osm._KIND_BBOX, bbox=_osm_bbox(bbox))
            else:
                if center is None:
                    seed = request.city or (names[0] if names else "")
                    if not seed:
                        raise SearchInputError("海外 POI 分类查询需要 area、bbox 或 center", "missing_area")
                    center, scope_geocode = _seed_point(seed, request, self._ctx)
                radius = int(request.radius_m if request.radius_m is not None else _DEFAULT_AROUND_RADIUS_M)
                bbox = _circle_bounds(center, radius)
                spatial_scope = osm.QueryScope(
                    kind=osm._KIND_AROUND_POINT, center=osm.GeoPoint(lat=center.lat, lon=center.lon), radius_m=radius,
                )
            _, spatial = osm._scope_prefix_and_filter(spatial_scope)
            name_filter = _name_filter(names)
            selectors = [f"nwr{tags}{name_filter}{spatial};" for tags in category_filters if tags or name_filter]
            if not selectors:
                selectors = [f'nwr[~"{_POI_KEYS}"~"."]{spatial};']
            # Overpass orders its output by type/ID, not by distance or name match.
            # Read the full bounded candidate set before local filtering/ranking.
            if center is not None or names:
                limit = osm._LIMIT_MAX + 1

        selection = selectors[0] if len(selectors) == 1 else f"({''.join(selectors)});"
        ql = f"[out:json][timeout:{timeout}][maxsize:{osm._DEFAULT_MAXSIZE}];{selection}out center {limit};"
        routing_scope = None if bbox is None else osm.QueryScope(kind=osm._KIND_BBOX, bbox=_osm_bbox(bbox))
        try:
            provider = osm._resolve_provider(self._ctx, scope=routing_scope)
            payload = provider.query(osm.OsmQueryRequest(ql=ql, timeout_sec=timeout, operation="query"))
        except osm.EngineUnavailableError as exc:
            error = EngineUnavailableError(str(exc), exc.error_code, provider=self.name, http_status=exc.http_status)
            error.diagnostics.update(exc.diagnostics)
            raise error from exc

        rows = payload.get("elements") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise EngineUnavailableError("Overpass POI 回执缺少 elements 列表", provider=self.name)
        if len(rows) > osm._LIMIT_MAX:
            raise SearchInputError(
                f"Overpass POI 候选超过 {osm._LIMIT_MAX} 个，无法完整筛选；请缩小范围或细化类别",
                "needs_acquisition",
            )
        hits = _poi_rows(rows, request, center=center, radius=radius)
        applied: dict[str, Any] = {}
        if bbox is not None:
            applied["bbox"] = asdict(bbox)
        if center is not None:
            applied["center"] = _location(center)
        if radius is not None:
            applied["radius_m"] = radius
        if scope_geocode is not None:
            applied["scope_geocode"] = scope_geocode
        return {"results": hits[:request.top_k], "applied": applied}


def _terms(text: str | None) -> list[str]:
    return [cleaned for term in (text or "").split("|") if (cleaned := " ".join(term.split()))]


def _category_filters(categories: str | None) -> list[str]:
    selectors: list[str] = []
    for term in _terms(categories):
        name = term.lower().replace(" ", "_")
        tags = _CATEGORY_TAGS.get(name)
        tag_choices = [tags] if tags else _FEATURE_TAGS.get(name)
        if not tag_choices:
            key, separator, value = term.partition("=")
            if not (separator and _TAG_KEY.fullmatch(key.strip()) and value.strip()):
                raise SearchInputError(f"Overpass POI 尚未映射类别 {term!r}；可用 OSM key=value", "invalid_category")
            tag_choices = [{key.strip(): value.strip()}]
        selectors.extend(osm._tag_filters(tags) for tags in tag_choices)
    return list(dict.fromkeys(selectors)) or [""]


def _name_filter(names: list[str]) -> str:
    if not names:
        return ""
    # Escape regexp metacharacters and then escape the quoted Overpass string.
    aliases = [alias for name in names if (alias := name.split(",", 1)[0].strip()) and alias != name]
    pattern = "|".join(_REGEX_META.sub(r"\\\1", term) for term in dict.fromkeys([*names, *aliases]))
    return f'[~"{_NAME_KEYS.pattern}"~"{osm._ql_escape(pattern)}",i]'


def _detail_selectors(poi_ids: str) -> list[str]:
    by_type: dict[str, list[str]] = {}
    for identifier in poi_ids.split("|"):
        match = _OSM_ID.fullmatch(identifier)
        if match is None:
            raise SearchInputError("Overpass poi_id 必须为 node/数字、way/数字或 relation/数字", "invalid_filters")
        kind, osm_id = match.groups()
        by_type.setdefault(kind, []).append(osm_id)
    return [f"{kind}(id:{','.join(ids)});" for kind, ids in by_type.items()]


def _previous_detail_bounds(poi_ids: str, ctx: RuntimeContext | None) -> BBox | None:
    wanted = set(poi_ids.split("|"))
    points = {}
    for row in _previous_results(ctx):
        provider_id = row.get("provider_id")
        location = row.get("location")
        if not isinstance(provider_id, str) or provider_id not in wanted:
            continue
        if not isinstance(location, dict) or location.get("crs") != CRS_WGS84:
            continue
        if point := _valid_point(location.get("lat"), location.get("lon")):
            points[provider_id] = point
    if set(points) != wanted:
        return None
    corners = [_circle_bounds(point, 1) for point in points.values()]
    if any(corner is None for corner in corners):
        return None
    boxes = [corner for corner in corners if corner is not None]
    return BBox(
        min(box.west for box in boxes), min(box.south for box in boxes),
        max(box.east for box in boxes), max(box.north for box in boxes),
    )


def _seed_point(
    label: str, request: PoiSearchRequest, ctx: RuntimeContext | None,
) -> tuple[GeoPoint, dict[str, Any]]:
    from tool.geocode.geocode import execute as geocode

    inputs = {"query": label, "provider": "global", "direction": "forward", "top_k": 1}
    if request.country_code:
        inputs["country_code"] = request.country_code
    if request.language:
        inputs["language"] = request.language
    observation = geocode(purpose="确定 Overpass POI 的有界查询范围", inputs=inputs, ctx=ctx)
    if not observation.ok:
        diagnostics = observation.diagnostics or {}
        error = EngineUnavailableError(
            "无法定位 POI 查询范围；可直接传 bbox 或 center。" + (observation.error or ""),
            observation.error_code or "engine_unavailable", provider=diagnostics.get("provider") or "opencage",
            stage="scope_geocode",
        )
        error.diagnostics.update(diagnostics)
        error.diagnostics["stage"] = "scope_geocode"
        raise error
    result = observation.result or {}
    for row in result.get("results") or []:
        location = row.get("location") if isinstance(row, dict) else None
        if not isinstance(location, dict):
            continue
        point = _valid_point(location.get("lat"), location.get("lon", location.get("lng")))
        if point is not None:
            applied = result.get("applied")
            provider = applied.get("provider") if isinstance(applied, dict) else None
            return point, {"query": label, "provider": provider or "opencage"}
    raise SearchInputError("地理编码未找到 POI 查询范围；请传 bbox、center 或更明确的地名", "missing_area")


def _circle_bounds(center: GeoPoint, radius: int) -> BBox | None:
    bounds = circle_bounds(center.lat, center.lon, radius)
    return BBox(*bounds) if bounds is not None else None


def _validate_bounds(bbox: BBox, *, broad: bool) -> None:
    if bbox.south >= bbox.north or bbox.west == bbox.east:
        raise SearchInputError("Overpass POI 查询需要有效范围", "invalid_area")
    # Area-only browsing scans many tag classes. Limit it to the same maximum
    # span as an around search, even though its final result count is capped.
    if not broad:
        return
    width_degrees = bbox.east - bbox.west
    if width_degrees < 0:
        width_degrees += 360
    min_latitude = 0 if bbox.south <= 0 <= bbox.north else min(abs(bbox.south), abs(bbox.north))
    width = math.radians(width_degrees) * _EARTH_RADIUS_M * math.cos(math.radians(min_latitude))
    height = math.radians(bbox.north - bbox.south) * _EARTH_RADIUS_M
    if max(width, height) > 2 * _AROUND_RADIUS_MAX:
        raise SearchInputError("公共 Overpass POI 请将 bbox 或多边形缩小到 100 公里以内", "invalid_area")


def _osm_bbox(bbox: BBox) -> osm.BBox:
    return osm.BBox(bbox.west, bbox.south, bbox.east, bbox.north)


def _location(point: GeoPoint) -> dict[str, float | str]:
    return {"lat": point.lat, "lon": point.lon, "crs": CRS_WGS84}


def _poi_rows(
    rows: list[Any], request: PoiSearchRequest, *, center: GeoPoint | None, radius: int | None,
) -> list[dict[str, Any]]:
    candidates: list[tuple[int, float, dict[str, Any]]] = []
    names = {name.casefold() for name in _terms(request.keywords)}
    languages = request.language.lower().replace("_", "-") if request.language else ""
    display_keys = (f"name:{languages}", f"name:{languages.partition('-')[0]}") if languages else ()
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        provider_id = f"{row.get('type')}/{row.get('id')}"
        if not is_overpass_poi_id(provider_id) or provider_id in seen:
            continue
        location = row.get("center") if isinstance(row.get("center"), dict) else row
        point = _valid_point(location.get("lat"), location.get("lon"))
        if point is None:
            continue
        distance = _haversine_m(center.lat, center.lon, point.lat, point.lon) if center is not None else 0.0
        if radius is not None and distance > radius:
            continue
        tags = row.get("tags") if isinstance(row.get("tags"), dict) else {}
        name = next((tags[key] for key in (*display_keys, "name", "name:en", "brand") if tags.get(key)), "")
        hit = {"name": name, "location": _location(point), "provider_id": provider_id, "source": _PROVIDER}
        if category := next((tags[key] for key in _CATEGORY_RESULT_KEYS if tags.get(key)), None):
            hit["category"] = category
        if address := _osm_address(tags):
            hit["address"] = address
        exact = any(isinstance(key, str) and isinstance(value, str) and value.casefold() in names and _NAME_KEYS.fullmatch(key)
                    for key, value in tags.items())
        candidates.append((0 if exact else 1, distance, hit))
        seen.add(provider_id)
    return [row for _, _, row in sorted(candidates, key=lambda item: (item[0], item[1]))]


def _osm_address(tags: dict[str, Any]) -> str:
    if full := tags.get("addr:full"):
        return str(full)
    street = " ".join(str(tags[key]) for key in ("addr:housenumber", "addr:street") if tags.get(key))
    parts = (street or tags.get("addr:place"), tags.get("addr:city"), tags.get("addr:postcode"))
    return ", ".join(dict.fromkeys(str(part) for part in parts if part))
