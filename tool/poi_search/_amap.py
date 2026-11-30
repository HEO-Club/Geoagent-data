"""POI 公共执行器和高德适配器，候选统一返回 WGS84 坐标。"""

from __future__ import annotations

import json
import math
from http.client import HTTPException, IncompleteRead
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from tool._call_control import begin_overpass_poi_search, current_call
from tool._crs import (
    CRS_WGS84,
    is_gcj02,
    location_to_wgs84,
    shift_amap_coord_string,
    to_wgs84,
    transform_bbox,
)
from tool._gate import allow_real_api as _allow_real_api
from tool._gate import load_tool_dotenv as _load_dotenv
from tool._http_retry import read_with_retry
from tool._network_errors import classify_network_error
from tool.contract import Observation, RuntimeContext, declared_inputs

_DEFAULT_TOP_K = 10
_TOP_K_MIN = 1
_TOP_K_MAX = 500
_AMAP_PAGE_SIZE = 25
_AMAP_MAX_PAGES = 20
_DEFAULT_AROUND_RADIUS_M = 3000
_AROUND_RADIUS_MIN = 0
_AROUND_RADIUS_MAX = 50_000
_PROVIDER_AMAP = "amap"
_PROVIDER_OVERPASS = "overpass"
_PROVIDERS = frozenset({_PROVIDER_AMAP, _PROVIDER_OVERPASS})
_CRS_GCJ02 = "gcj02"
_MODE_TEXT = "text"
_MODE_AROUND = "around"
_MODE_POLYGON = "polygon"
_MODE_DETAIL = "detail"
_MODE_LOCAL = "local_browse"
_DEFAULT_ENDPOINT = "https://restapi.amap.com/v3/place"
_DEFAULT_TIMEOUT_SEC = 30.0
_FORBIDDEN_KEYS = frozenset(
    {
        "answer",
        "body",
        "confirmed_location",
        "confirmed_place",
        "content",
        "full_text",
        "location_confirmed",
        "markdown",
        "raw_content",
        "taken_at",
    }
)
_ASSUMPTIONS = [
    "检索命中不授予再分发或训练使用权",
    "本步只返回地点列表，未打开街景或地图会话",
]

class SearchInputError(Exception):
    """area / query / categories / radius_m / filters 无法按合同解析。"""

    def __init__(self, message: str, error_code: str) -> None:
        super().__init__(message)
        self.error_code = error_code

class EngineUnavailableError(Exception):
    """真实 POI 服务未配置、被闸门拒绝或调用失败。"""

    def __init__(
        self, message: str, error_code: str = "engine_unavailable", *,
        provider: str | None = None, stage: str = "poi_search",
        http_status: int | None = None, provider_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.diagnostics: dict[str, Any] = {}
        if provider is not None:
            self.diagnostics.update(provider=provider, stage=stage, retry_count=0)
        if http_status is not None:
            self.diagnostics["http_status"] = http_status
        if provider_code is not None:
            self.diagnostics["provider_code"] = provider_code

@dataclass(frozen=True)
class GeoPoint:
    """Agent 可见 WGS84 点；高德线上坐标在适配器边界转换。"""

    lat: float
    lon: float

@dataclass(frozen=True)
class BBox:
    """轴对齐矩形，顺序为 west, south, east, north。"""

    west: float
    south: float
    east: float
    north: float

@dataclass(frozen=True)
class ParsedArea:
    """解析后的检索范围。"""

    text: str | None = None
    center: GeoPoint | None = None
    radius_m: float | None = None
    bbox: BBox | None = None
    polygon: tuple[tuple[float, float], ...] | None = None
    unsupported: Any = None
    applied: Any = None

@dataclass(frozen=True)
class PoiSearchRequest:
    """组装后的 POI 检索请求。"""

    mode: str
    top_k: int
    keywords: str | None = None
    types: str | None = None
    city: str | None = None
    location: str | None = None
    radius_m: float | None = None
    polygon: str | None = None
    poi_ids: str | None = None
    center: GeoPoint | None = None
    bbox: BBox | None = None
    language: str | None = None
    country_code: str | None = None
    scope_polygon: tuple[tuple[float, float], ...] | None = None
    allow_amap_retry: bool = False

@runtime_checkable
class PoiSearchProvider(Protocol):
    """可注入的 POI 后端；测试用 extras['poi_search_provider'] 替换。"""

    def search(self, request: PoiSearchRequest) -> dict[str, Any]:
        """提交检索，返回高德风格 `{pois: [...]}` 或 `{results: [...]}`。"""

class AmapPoiSearchProvider:
    """高德 Web 服务 POI 适配器；密钥与端点只读环境变量。"""

    name = _PROVIDER_AMAP
    max_top_k = _TOP_K_MAX

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str,
        timeout_sec: float,
    ) -> None:
        self._api_key = api_key
        self._endpoint = endpoint.rstrip("/")
        self._timeout_sec = timeout_sec

    def search(self, request: PoiSearchRequest) -> dict[str, Any]:
        if request.mode == _MODE_DETAIL:
            return self._get(request, page=1, offset=min(_AMAP_PAGE_SIZE, max(1, request.top_k)))

        collected: list[dict[str, Any]] = []
        deadline = time.monotonic() + self._timeout_sec if request.allow_amap_retry else None
        page = 1
        remaining = request.top_k
        while remaining > 0 and page <= _AMAP_MAX_PAGES:
            offset = min(_AMAP_PAGE_SIZE, remaining)
            payload = self._get(request, page=page, offset=offset, deadline=deadline)
            pois = payload.get("pois")
            if not isinstance(pois, list) or not pois:
                break
            for item in pois:
                if isinstance(item, dict):
                    collected.append(item)
            if len(pois) < offset:
                break
            remaining = request.top_k - len(collected)
            page += 1
        return {"pois": collected[: request.top_k], "count": str(len(collected))}

    def _get(self, request: PoiSearchRequest, *, page: int, offset: int,
             deadline: float | None = None) -> dict[str, Any]:
        params: dict[str, str] = {
            "key": self._api_key,
            "output": "json",
            "extensions": "base",
            "offset": str(offset),
            "page": str(page),
        }
        if request.keywords:
            params["keywords"] = request.keywords
        if request.types:
            params["types"] = request.types
        if request.mode == _MODE_TEXT:
            if request.city:
                params["city"] = request.city
                params["citylimit"] = "true"
        elif request.mode == _MODE_AROUND:
            if not request.location:
                raise EngineUnavailableError("周边检索缺少 location")
            params["location"] = shift_amap_coord_string(request.location)
            params["radius"] = str(
                request.radius_m if request.radius_m is not None else _DEFAULT_AROUND_RADIUS_M
            )
        elif request.mode == _MODE_POLYGON:
            if not request.polygon:
                raise EngineUnavailableError("多边形检索缺少 polygon")
            params["polygon"] = shift_amap_coord_string(request.polygon)
        elif request.mode == _MODE_DETAIL:
            if not request.poi_ids:
                raise EngineUnavailableError("详情查询缺少 id")
            params["id"] = request.poi_ids
        else:
            raise EngineUnavailableError(f"未知检索模式: {request.mode}")

        url = _append_query(f"{self._endpoint}/{request.mode}", urllib.parse.urlencode(params))
        return self._read_page(url, deadline)

    def _read_page(self, url: str, deadline: float | None) -> dict[str, Any]:
        def fetch(timeout: float, attempt_info: dict[str, Any] | None = None) -> dict[str, Any]:
            raw, http_status = _http_json(
                url, headers={"Accept": "application/json"}, timeout_sec=timeout,
                provider=self.name, attempt_info=attempt_info,
            )
            if str(raw.get("status")) != "1":
                raise _provider_failure(self.name, raw, http_status)
            return raw

        if deadline is None:
            return fetch(self._timeout_sec)

        control = current_call.get()
        if control is not None and control.deadline is not None:
            deadline = min(deadline, control.deadline)
        previous_error = None
        for attempt in (1, 2):
            if control is not None and control.cancelled.is_set():
                raise EngineUnavailableError("工具调用已取消", "cancelled", provider=self.name)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EngineUnavailableError("高德 POI 查询已达到时间上限", "timeout", provider=self.name)
            info = {"previous_error": previous_error}
            try:
                # Leave time for a new connection after the first failure.
                return fetch(remaining / 2 if attempt == 1 else remaining, info)
            except EngineUnavailableError as exc:
                if not info.get("sent"):
                    raise
                if previous_error is not None:
                    exc.diagnostics.update(retry_count=1, attempts=[previous_error])
                if not self._retryable_page_error(exc, info):
                    raise
                if attempt == 2:
                    # Authorize failover only after two actual, transient failures.
                    exc.diagnostics["amap_attempt_count"] = 2
                    raise
                previous_error = {"provider": self.name, "endpoint_host": urllib.parse.urlsplit(url).hostname,
                                  "error_code": exc.error_code, "retry_count": 0}
                if exc.error_code in {"provider_error", "engine_unavailable"} and "http_status" in exc.diagnostics:
                    previous_error["stage"] = "response"
                elif info.get("transport_stage"):
                    previous_error["transport_stage"] = info["transport_stage"]
                for key in ("http_status", "provider_code"):
                    if key in exc.diagnostics:
                        previous_error[key] = exc.diagnostics[key]
                delay = min(0.25, max(0, deadline - time.monotonic()) / 4)
                if control is None:
                    time.sleep(delay)
                else:
                    control.cancelled.wait(delay)
        raise AssertionError("missing AMap page result")

    @staticmethod
    def _retryable_page_error(exc: EngineUnavailableError, info: dict[str, Any]) -> bool:
        if exc.error_code in {"dns_resolution_failed", "connection_refused", "remote_disconnected",
                              "tls_eof", "timeout"}:
            return True
        status = exc.diagnostics.get("http_status")
        if status is not None and 400 <= status < 500 and status != 408:
            return False
        code = exc.diagnostics.get("provider_code")
        if code is not None:
            return code in {"10016", "20003"}  # SERVER_IS_BUSY, UNKNOWN_ERROR
        if info.get("amap_info"):
            return info["amap_info"] in {"SERVER_IS_BUSY", "UNKNOWN_ERROR"}
        return status in {408, 500, 502, 503, 504}

def execute_poi_search(
    *,
    purpose: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
) -> Observation:
    """按名称、类别和区域搜索兴趣点。"""

    del purpose
    return _run("poi_search", inputs, ctx)

def execute_browse(
    *,
    purpose: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
) -> Observation:
    """对已有候选分页、筛选或展开详情；必要时在区域内重新检索。"""

    del purpose
    return _run("browse", inputs, ctx)

def _run(
    operation: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None,
) -> Observation:
    control = current_call.get()
    fallback_error = None
    try:
        if operation == "browse":
            inputs = declared_inputs(
                inputs,
                "area",
                "bbox",
                "center",
                "query",
                "categories",
                "filters",
                "provider",
                "country_code",
                "radius_m",
                "top_k",
            )
        else:
            inputs = declared_inputs(
                inputs,
                "area",
                "query",
                "bbox",
                "center",
                "categories",
                "filters",
                "radius_m",
                "language",
                "provider",
                "country_code",
                "top_k",
            )
        query = _parse_query(inputs.get("query"))
        area = _input_area(inputs, ctx)
        country_code = _country_code(inputs.get("country_code"))
        provider_hint = inputs.get("provider", "auto")
        provider_hint = provider_hint.strip().lower() if isinstance(provider_hint, str) else ""
        if provider_hint != "auto" and provider_hint not in _PROVIDERS:
            raise SearchInputError("provider 必须为 auto、amap 或 overpass", "invalid_provider")
        requested_top_k = _parse_top_k(inputs.get("top_k"))
        categories = _parse_categories(inputs.get("categories"))
        radius_m, radius_error = _parse_radius_m(inputs.get("radius_m"))
        if radius_error is not None:
            raise radius_error
        source = None
        if operation == "browse":
            filters = _parse_filters(inputs.get("filters"))
            previous_result = _previous_poi_result(ctx)
            scope = {"area": area.applied, "country_code": country_code, "radius_m": radius_m,
                     "categories": categories or None, "provider": None if provider_hint == "auto" else provider_hint}
            if ctx is not None and previous_result is not None and area.unsupported is None:
                source = _browse_source(ctx, previous_result, scope)
            previous = previous_result["results"] if source is not None else []
            detail_ids = _detail_ids(filters, previous)
        else:
            filters = {}
            detail_ids: list[str] = []
        # 显式展开详情优先于本地翻页，避免带着上一页列表却无法看单点。
        if operation == "browse" and detail_ids:
            if any(row.get("source") == "google" and row.get("provider_id") in detail_ids for row in previous):
                raise SearchInputError("该历史候选的来源已移除，请按名称或坐标重新搜索", "invalid_filters")
            if provider_hint == "auto":
                sources = {
                    row["source"] for row in previous
                    if row.get("provider_id") in detail_ids
                    and isinstance(row.get("source"), str) and row["source"] in _PROVIDERS
                }
                if len(sources) > 1:
                    raise SearchInputError("展开详情时请分别指定各来源的 poi_id", "invalid_filters")
                provider_hint = next(iter(sources), "auto")
                if provider_hint == "auto":
                    from tool.poi_search._osm import is_overpass_poi_id

                    if all(is_overpass_poi_id(poi_id) for poi_id in detail_ids):
                        provider_hint = _PROVIDER_OVERPASS
            provider = _resolve_provider(ctx, _select_provider(provider_hint, country_code, area))
            top_k = _capped_top_k(requested_top_k, provider)
            detail_ids = detail_ids[:min(20, top_k)]
            request = PoiSearchRequest(
                mode=_MODE_DETAIL,
                top_k=top_k,
                poi_ids="|".join(detail_ids),
                center=area.center,
                bbox=area.bbox,
            )
            payload = provider.search(request)
            hits = _normalize_results(payload, provider_name=_provider_name(provider))
            detail_area = area.applied if area.applied is not None else area.unsupported
            return _ok(
                operation,
                hits[:top_k],
                provider_name=_provider_name(provider),
                mode=_MODE_DETAIL,
                query=query,
                categories="",
                area=ParsedArea(),  # An ID lookup selects a record without a spatial filter.
                radius_m=None,
                top_k=top_k,
                extra_applied={"poi_ids": detail_ids},
                unsupported={"area": detail_area} if detail_area is not None else {},
            )

        # 已有候选时只做本地分页/筛选，不模拟拖动地图，也不重新打搜索。
        if operation == "browse" and source is not None:
            source_applied = source.get("applied") or {}
            if source_applied.get("search_mode") == _MODE_LOCAL:
                raise SearchInputError("缺少原始 POI 候选列表，请重新执行 poi_search 后翻页", "missing_source")
            page_hits = _local_browse(source["results"], query=query, filters=filters, top_k=requested_top_k)
            extra: dict[str, Any] = {"source": "previous_results"}
            if source_applied.get("area") is not None:
                extra["area"] = source_applied["area"]
            if filters:
                extra["filters"] = dict(filters)
            page = _ok(
                operation,
                page_hits,
                provider_name="previous_results",
                mode=_MODE_LOCAL,
                query=query,
                categories="",
                area=area,
                radius_m=None,
                top_k=requested_top_k,
                extra_applied=extra,
                unsupported=_unsupported(area, None, has_coords=_has_coords(area)),
            )
            ctx.extras["_poi_browse_page"] = {"page": page.result, "source": source}
            return page
        if operation == "browse" and filters and (
            _browse_skip(filters, requested_top_k) or set(filters) - {"page", "offset"}
        ):
            raise SearchInputError("请先在目标范围执行 poi_search，再对返回的候选分页或筛选", "missing_source")
        if operation == "poi_search":
            if not query and not categories and area.text is None and not _has_coords(area):
                if area.unsupported is not None:
                    raise SearchInputError("area 无法解析且缺少 query/categories", "invalid_area")
                raise SearchInputError("缺少必填输入 area、query 或 categories", "missing_input")
        else:
            if area.text is None and not _has_coords(area):
                if area.unsupported is not None:
                    raise SearchInputError("area 无法解析", "invalid_area")
                raise SearchInputError("缺少必填输入 area", "missing_input")

        selected = _select_provider(provider_hint, country_code, area)
        if operation == "poi_search" and control and control.poi_fallback_error:
            fallback_error = control.poi_fallback_error
            selected = _PROVIDER_OVERPASS
        while True:
            provider = _resolve_provider(ctx, selected, require_selected=bool(fallback_error))
            top_k = _capped_top_k(requested_top_k, provider)
            provider_name = _provider_name(provider)
            if selected == _PROVIDER_OVERPASS:
                from tool.poi_search._osm import overpass_request

                request = overpass_request(area, query, categories, radius_m, top_k, country_code, inputs.get("language"))
                if operation == "poi_search" and provider_name == _PROVIDER_OVERPASS:
                    begin_overpass_poi_search()
            else:
                mode, fields, _ = _route_search(area, query, categories, radius_m)
                request = PoiSearchRequest(mode=mode, top_k=top_k, allow_amap_retry=operation == "poi_search", **fields)
            try:
                payload = provider.search(request)
                break
            except EngineUnavailableError as exc:
                if (operation != "poi_search" or selected != _PROVIDER_AMAP or provider_name != _PROVIDER_AMAP
                        or exc.diagnostics.get("amap_attempt_count") != 2):
                    raise
                if control and (stop := control.stop_reason()):
                    raise EngineUnavailableError(*stop, provider=provider_name) from exc
                fallback_error = exc.error_code
                if control:
                    control.poi_fallback_error = fallback_error
                selected = _PROVIDER_OVERPASS
        hits = _normalize_results(payload, provider_name=provider_name)
        applied = _request_applied(request)
        if country_code:
            applied["country_code"] = country_code
        if provider_name == _PROVIDER_OVERPASS and isinstance(payload.get("applied"), dict):
            applied.update(payload["applied"])
        observation = _ok(
            operation,
            hits[:top_k],
            provider_name=provider_name,
            mode=request.mode,
            query=query,
            categories=categories,
            area=area,
            radius_m=request.radius_m,
            top_k=top_k,
            extra_applied=applied,
            unsupported=_unsupported(area, radius_m, has_coords=request.radius_m is not None or "radius_m" in applied),
        )
    except SearchInputError as exc:
        observation = _fail(str(exc), exc.error_code)
    except EngineUnavailableError as exc:
        observation = Observation(ok=False, error=str(exc), error_code=exc.error_code, diagnostics=exc.diagnostics)
    if fallback_error:
        transition = {"fallback_from": _PROVIDER_AMAP, "amap_attempt_count": 2, "fallback_error_code": fallback_error}
        observation.diagnostics = {"provider": _PROVIDER_OVERPASS, **(observation.diagnostics or {}), **transition}
        if observation.ok:
            observation.result["applied"].update(transition)
    return observation

def _ok(
    operation: str,
    results: list[dict[str, Any]],
    *,
    provider_name: str,
    mode: str,
    query: str,
    categories: str,
    area: ParsedArea,
    radius_m: float | None,
    top_k: int,
    extra_applied: dict[str, Any],
    unsupported: dict[str, Any],
) -> Observation:
    numbered: list[dict[str, Any]] = []
    for item in results:
        row = dict(item)
        row["result_id"] = f"poi_{len(numbered) + 1}"
        numbered.append(row)
    applied: dict[str, Any] = {
        "provider": provider_name,
        "search_mode": mode,
        "top_k": top_k,
        "crs": CRS_WGS84,
    }
    if query:
        applied["query"] = query
    if categories:
        applied["categories"] = categories
    if area.applied is not None:
        applied["area"] = area.applied
    if radius_m is not None:
        applied["radius_m"] = radius_m
    applied.update(extra_applied)
    if unsupported:
        applied["unsupported"] = unsupported
    assumptions = list(_ASSUMPTIONS)
    has_osm_results = provider_name == _PROVIDER_OVERPASS or any(row.get("source") == _PROVIDER_OVERPASS for row in numbered)
    if has_osm_results:
        assumptions[0] = "OpenStreetMap 数据遵循 ODbL 1.0，覆盖取决于当地已收录的要素"
    if mode != _MODE_LOCAL:
        coord_note = (
            "OpenStreetMap 返回 WGS84 坐标" if provider_name == _PROVIDER_OVERPASS
            else "高德 GCJ-02 坐标已近似转换为 WGS84"
        )
        assumptions.insert(0, coord_note)
    result: dict[str, Any] = {
        "operation": operation,
        "results": numbered,
        "applied": applied,
        "assumptions": assumptions,
    }
    if has_osm_results:
        result["attribution"] = "© OpenStreetMap contributors"
    return Observation(ok=True, result=_strip_forbidden(result))

def _request_applied(request: PoiSearchRequest) -> dict[str, Any]:
    applied: dict[str, Any] = {}
    if request.city:
        applied["city"] = request.city
    if request.location:
        applied["location"] = request.location
    if request.polygon:
        applied["polygon"] = request.polygon
    if request.country_code:
        applied["country_code"] = request.country_code
    return applied

def _unsupported(
    area: ParsedArea,
    radius_m: float | None,
    *,
    has_coords: bool,
) -> dict[str, Any]:
    unsupported: dict[str, Any] = {}
    if area.unsupported is not None:
        unsupported["area"] = area.unsupported
    # 有半径但没有坐标时不静默 geocode，半径不发送。
    if radius_m is not None and not has_coords:
        unsupported["radius_m"] = radius_m
    return unsupported

def _has_coords(area: ParsedArea) -> bool:
    return area.center is not None or area.bbox is not None or area.polygon is not None

def _route_search(
    area: ParsedArea,
    query: str,
    categories: str,
    radius_m: float | None,
) -> tuple[str, dict[str, Any], int | None]:
    """按 area 形态选择 text/around/polygon；禁止为 around 去猜坐标。"""

    keywords = query or None
    types = categories or None
    fields: dict[str, Any] = {"keywords": keywords, "types": types}
    if area.polygon:
        fields["polygon"] = _format_polygon(area.polygon)
        return _MODE_POLYGON, fields, None
    if area.bbox is not None:
        fields["polygon"] = _format_bbox(area.bbox)
        return _MODE_POLYGON, fields, None
    if area.center is not None:
        used_radius = _clamp_radius(
            radius_m if radius_m is not None else area.radius_m,
            default=_DEFAULT_AROUND_RADIUS_M,
        )
        fields["location"] = _format_location(area.center)
        fields["radius_m"] = used_radius
        return _MODE_AROUND, fields, used_radius
    if area.text:
        fields["city"] = area.text
    return _MODE_TEXT, fields, None

def _local_browse(
    previous: list[dict[str, Any]],
    *,
    query: str,
    filters: dict[str, Any],
    top_k: int,
) -> list[dict[str, Any]]:
    name_filter = _optional_str(filters.get("name")) or query
    category_filter = _join_str_or_list(
        filters.get("category", filters.get("categories", filters.get("type"))),
        joiner="|",
    )
    center, filter_radius = _filter_geo(filters)
    matched: list[dict[str, Any]] = []
    for item in previous:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "")
        category = str(item.get("category") or "")
        if name_filter and name_filter.lower() not in name.lower():
            continue
        if category_filter:
            tokens = [part.strip().lower() for part in category_filter.split("|") if part.strip()]
            if tokens and not any(token in category.lower() for token in tokens):
                continue
        if center is not None and filter_radius is not None:
            loc = item.get("location")
            if not isinstance(loc, dict):
                continue
            lat = _as_float(loc.get("lat"))
            lon = _as_float(loc.get("lon", loc.get("lng")))
            if lat is None or lon is None:
                continue
            if _haversine_m(center.lat, center.lon, lat, lon) > filter_radius:
                continue
        row = dict(item)
        loc = row.get("location")
        if isinstance(loc, dict):
            lat = _as_float(loc.get("lat"))
            lon = _as_float(loc.get("lon", loc.get("lng")))
            if lat is not None and lon is not None:
                row["location"] = location_to_wgs84(lon, lat, loc.get("crs") or _CRS_GCJ02)
        matched.append(row)
    skip = _browse_skip(filters, top_k)
    return matched[skip : skip + top_k]

def _browse_skip(filters: dict[str, Any], top_k: int) -> int:
    offset = filters.get("offset")
    if offset is not None and offset != "":
        value = _as_int(offset)
        if value is None or value < 0:
            raise SearchInputError("filters.offset 必须是非负整数", "invalid_filters")
        return value
    page = filters.get("page")
    if page is None or page == "":
        return 0
    value = _as_int(page)
    if value is None or value < 1:
        raise SearchInputError("filters.page 必须是从 1 起的整数", "invalid_filters")
    return (value - 1) * top_k

def _filter_geo(filters: dict[str, Any]) -> tuple[GeoPoint | None, int | None]:
    radius_raw = filters.get("radius_m", filters.get("radius"))
    lat = _as_float(filters.get("lat", filters.get("latitude")))
    lon = _as_float(filters.get("lon", filters.get("lng", filters.get("longitude"))))
    center_raw = filters.get("center")
    if isinstance(center_raw, dict) and (lat is None or lon is None):
        lat = _as_float(center_raw.get("lat", center_raw.get("latitude")))
        lon = _as_float(center_raw.get("lon", center_raw.get("lng", center_raw.get("longitude"))))
    if lat is None or lon is None:
        return None, None
    if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
        return None, None
    radius = _DEFAULT_AROUND_RADIUS_M
    if radius_raw is not None and radius_raw != "":
        parsed, error = _parse_radius_m(radius_raw)
        if error is not None:
            raise error
        if parsed is not None:
            radius = _clamp_radius(parsed, default=_DEFAULT_AROUND_RADIUS_M)
    return GeoPoint(lat=lat, lon=lon), radius

def _detail_ids(
    filters: dict[str, Any],
    previous: list[dict[str, Any]],
) -> list[str]:
    raw_ids = filters.get("poi_id", filters.get("poi_ids", filters.get("id")))
    ids = _as_id_list(raw_ids)
    expand = filters.get("expand")
    if _is_truthy(expand) and not ids:
        for item in previous:
            if not isinstance(item, dict):
                continue
            provider_id = item.get("provider_id")
            if isinstance(provider_id, str) and provider_id.strip():
                ids.append(provider_id.strip())
    if _is_truthy(expand) or ids:
        if not ids:
            raise SearchInputError("展开详情缺少 poi_id", "missing_input")
        return ids
    return []

def _as_id_list(raw: Any) -> list[str]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.replace(",", "|").split("|")]
        return [part for part in parts if part]
    if isinstance(raw, list):
        ids: list[str] = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                raise SearchInputError("poi_id 必须是字符串或字符串列表", "invalid_filters")
            ids.append(item.strip())
        return ids
    raise SearchInputError("poi_id 必须是字符串或字符串列表", "invalid_filters")

def _is_truthy(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return raw != 0
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on", "all"}
    return False

def _previous_poi_result(ctx: RuntimeContext | None) -> dict[str, Any] | None:
    if ctx is None or not isinstance(ctx.previous_tool_result, dict):
        return None
    raw = ctx.previous_tool_result
    if isinstance(raw.get("result"), dict):
        raw = raw["result"]
    rows = raw.get("results")
    if not isinstance(rows, list):
        return None
    if raw.get("operation") in {"poi_search", "browse"}:
        return raw
    # Older POI receipts lack the operation field but retain provider-specific IDs.
    if "operation" not in raw and rows and all(
        isinstance(row, dict) and row.get("provider_id") and row.get("source") in {"amap", "overpass", "google"}
        for row in rows
    ):
        return raw
    return None

def _browse_source(ctx: RuntimeContext, previous: dict[str, Any], scope: dict[str, Any]) -> dict[str, Any] | None:
    # A visible page governs expand; pagination always runs over the full original candidate set.
    cached = ctx.extras.get("_poi_browse_page")
    source = cached["source"] if cached and cached["page"] == previous else previous
    applied = source.get("applied") or {}
    if any(value is not None and value != applied.get(key) for key, value in scope.items()):
        return None
    return source

def _previous_results(ctx: RuntimeContext | None) -> list[dict[str, Any]]:
    source = _previous_poi_result(ctx)
    return source["results"] if source is not None else []

def _parse_query(raw: Any) -> str:
    return _join_str_or_list(raw, joiner="|", error_code="invalid_query", field="query")

def _parse_categories(raw: Any) -> str:
    return _join_str_or_list(raw, joiner="|", error_code="invalid_query", field="categories")

def _join_str_or_list(
    raw: Any,
    *,
    joiner: str,
    error_code: str = "invalid_query",
    field: str = "value",
) -> str:
    if raw is None or raw == "":
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if not isinstance(item, str):
                raise SearchInputError(f"{field} 必须是字符串或字符串列表", error_code)
            stripped = item.strip()
            if stripped:
                parts.append(stripped)
        return joiner.join(parts)
    raise SearchInputError(f"{field} 必须是字符串或字符串列表", error_code)

def _parse_filters(raw: Any) -> dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if not isinstance(raw, dict):
        raise SearchInputError("filters 必须是对象", "invalid_filters")
    return dict(raw)

def _resolve_area(raw: Any, ctx: RuntimeContext | None) -> Any:
    if raw == "$active_area" and ctx is not None:
        return ctx.active_area
    return raw

def _input_area(inputs: dict[str, Any], ctx: RuntimeContext | None) -> ParsedArea:
    if inputs.get("bbox") is not None:
        area = _parse_area({"bbox": inputs["bbox"]})
        if area.bbox is None:
            raise SearchInputError("bbox 需要 [west,south,east,north]", "invalid_area")
        return area
    if inputs.get("center") is not None:
        center = inputs["center"]
        if isinstance(center, (list, tuple)) and len(center) == 2:
            center = {"lat": center[0], "lon": center[1]}
        area = _parse_area(center)
        if area.center is None:
            raise SearchInputError("center 需要 WGS84 [lat,lon] 或坐标对象", "invalid_area")
        return area
    return _parse_area(_resolve_area(inputs.get("area"), ctx))

def _country_code(raw: Any) -> str | None:
    if raw is None or raw == "":
        return None
    code = raw.strip().upper() if isinstance(raw, str) else ""
    if len(code) != 2 or not code.isascii() or not code.isalpha():
        raise SearchInputError("country_code 必须是两字母国家或地区代码", "invalid_country_code")
    return code

def _select_provider(hint: str, country_code: str | None, area: ParsedArea) -> str:
    if hint != "auto":
        return hint
    if country_code:
        return _PROVIDER_AMAP if country_code == "CN" else _PROVIDER_OVERPASS
    if area.center:
        lon, lat = area.center.lon, area.center.lat
    elif area.bbox:
        lon = (area.bbox.west + area.bbox.east) / 2
        lat = (area.bbox.south + area.bbox.north) / 2
    elif area.polygon:
        lon, lat = area.polygon[0]
    else:
        _load_dotenv()
        geocoder = _env_value("GEOCODE_PROVIDER", "amap").lower()
        default = _env_value(
            "POI_DEFAULT_PROVIDER", _PROVIDER_OVERPASS if geocoder in {"global", "serpapi_maps"} else _PROVIDER_AMAP
        ).lower()
        if default == "google":
            # Keep older deployments on the supported overseas backend.
            return _PROVIDER_OVERPASS
        if default not in _PROVIDERS:
            raise EngineUnavailableError("POI_DEFAULT_PROVIDER 必须为 amap 或 overpass")
        return default
    from tool._region import is_mainland_china

    return _PROVIDER_AMAP if is_mainland_china(lon, lat) else _PROVIDER_OVERPASS

def _parse_area(raw: Any) -> ParsedArea:
    if raw is None or raw == "":
        return ParsedArea()
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return ParsedArea()
        return ParsedArea(text=text, applied=text)
    if isinstance(raw, (list, tuple)):
        polygon = _polygon_from_points(raw)
        if polygon is not None:
            return ParsedArea(polygon=polygon, applied=_polygon_applied(polygon))
        if len(raw) == 4:
            bbox = _bbox_from_values(list(raw))
            if bbox is not None:
                return ParsedArea(bbox=bbox, applied=_bbox_applied(bbox))
        return ParsedArea(unsupported=raw)
    if isinstance(raw, dict):
        polygon_raw = raw.get("polygon")
        if polygon_raw is not None:
            polygon = _polygon_from_points(polygon_raw)
            if polygon is not None:
                return ParsedArea(polygon=polygon, applied=_polygon_applied(polygon))
            return ParsedArea(unsupported=raw)
        bbox = _bbox_from_mapping(raw)
        if bbox is not None:
            return ParsedArea(bbox=bbox, applied=_bbox_applied(bbox))
        center = _center_from_mapping(raw)
        if center is not None:
            radius_raw = raw.get("radius_m", raw.get("radius"))
            radius: float | None = None
            if radius_raw is not None and radius_raw != "":
                parsed, error = _parse_radius_m(radius_raw)
                if error is not None:
                    raise error
                radius = parsed
            applied: dict[str, Any] = {"lat": center.lat, "lon": center.lon}
            if radius is not None:
                applied["radius_m"] = radius
            return ParsedArea(center=center, radius_m=radius, applied=applied)
        text = _optional_str(raw.get("city", raw.get("text", raw.get("name", raw.get("area")))))
        if text:
            return ParsedArea(text=text, applied=text)
        return ParsedArea(unsupported=raw)
    return ParsedArea(unsupported=raw)

def _center_from_mapping(raw: dict[str, Any]) -> GeoPoint | None:
    lat = _as_float(raw.get("lat", raw.get("latitude")))
    lon = _as_float(raw.get("lon", raw.get("lng", raw.get("longitude"))))
    nested = raw.get("center")
    if isinstance(nested, dict) and (lat is None or lon is None):
        lat = _as_float(nested.get("lat", nested.get("latitude")))
        lon = _as_float(nested.get("lon", nested.get("lng", nested.get("longitude"))))
    if lat is None or lon is None:
        return None
    if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
        return None
    crs = _crs_of_mapping(raw)
    if isinstance(nested, dict) and crs is None:
        crs = _crs_of_mapping(nested)
    lon, lat = to_wgs84(lon, lat, crs)
    return GeoPoint(lat=lat, lon=lon)

def _crs_of_mapping(raw: dict[str, Any]) -> str | None:
    value = raw.get("crs", raw.get("datum"))
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None

def _bbox_to_wgs84(bbox: BBox | None, crs: str | None) -> BBox | None:
    if bbox is None:
        return None
    if not is_gcj02(crs):
        return bbox
    west, south, east, north = transform_bbox(
        bbox.west,
        bbox.south,
        bbox.east,
        bbox.north,
        from_crs=_CRS_GCJ02,
        to_crs=CRS_WGS84,
    )
    return BBox(west=west, south=south, east=east, north=north)

def _bbox_from_mapping(raw: dict[str, Any]) -> BBox | None:
    bbox = raw.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        parsed = _bbox_from_values(list(bbox))
        return _bbox_to_wgs84(parsed, _crs_of_mapping(raw))
    west = _as_float(raw.get("west", raw.get("min_lon")))
    south = _as_float(raw.get("south", raw.get("min_lat")))
    east = _as_float(raw.get("east", raw.get("max_lon")))
    north = _as_float(raw.get("north", raw.get("max_lat")))
    if None in (west, south, east, north):
        return None
    return _bbox_to_wgs84(_validated_bbox(west, south, east, north), _crs_of_mapping(raw))

def _bbox_from_values(values: list[Any]) -> BBox | None:
    nums = [_as_float(item) for item in values]
    if any(item is None for item in nums):
        return None
    first, second, third, fourth = nums[0], nums[1], nums[2], nums[3]
    # GeoJSON [min_lon, min_lat, max_lon, max_lat]：经度绝对值常大于纬度。
    if abs(first) <= 90 and abs(third) <= 90 and (abs(second) > 90 or abs(fourth) > 90):
        return _validated_bbox(second, first, fourth, third)
    return _validated_bbox(first, second, third, fourth)

def _validated_bbox(west: float, south: float, east: float, north: float) -> BBox | None:
    if not -90.0 <= south <= 90.0 or not -90.0 <= north <= 90.0:
        return None
    if not -180.0 <= west <= 180.0 or not -180.0 <= east <= 180.0:
        return None
    return BBox(west=west, south=south, east=east, north=north)

def _polygon_from_points(raw: Any) -> tuple[tuple[float, float], ...] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        return None
    if len(raw) == 4 and all(_as_float(item) is not None for item in raw):
        return None
    points: list[tuple[float, float]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            return None
        lon = _as_float(item[0])
        lat = _as_float(item[1])
        if lon is None or lat is None:
            return None
        if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
            return None
        points.append((lon, lat))
    if len(points) < 2:
        return None
    return tuple(points)

def _parse_radius_m(raw: Any) -> tuple[float | None, SearchInputError | None]:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None, None
    value = _as_float(raw)
    if value is None or not math.isfinite(value) or value < 0:
        return None, SearchInputError("radius_m 必须是非负数", "invalid_radius")
    return value, None

def _clamp_radius(raw: float | None, *, default: int) -> int:
    if raw is None:
        return default
    return max(_AROUND_RADIUS_MIN, min(_AROUND_RADIUS_MAX, round(raw)))

def _parse_top_k(raw: Any) -> int:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return _DEFAULT_TOP_K
    value = _as_int(raw)
    if value is None:
        raise SearchInputError("top_k 必须是整数", "invalid_top_k")
    return max(_TOP_K_MIN, min(_TOP_K_MAX, value))

def _capped_top_k(requested: int, provider: PoiSearchProvider) -> int:
    raw = getattr(provider, "max_top_k", _TOP_K_MAX)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = _TOP_K_MAX
    if value < _TOP_K_MIN:
        value = _TOP_K_MAX
    return min(requested, min(value, _TOP_K_MAX))

def _resolve_provider(ctx: RuntimeContext | None, selected: str, *, require_selected: bool = False) -> PoiSearchProvider:
    extras = ctx.extras if ctx is not None else {}
    injected = extras.get("poi_search_provider")
    if injected is not None and (not require_selected or _provider_name(injected) == selected):
        if not isinstance(injected, PoiSearchProvider):
            raise EngineUnavailableError("poi_search_provider 必须提供 search(request)")
        return injected
    _load_dotenv()
    if not _allow_real_api():
        raise EngineUnavailableError(
            "ALLOW_REAL_TOOL_API=false，禁止调用真实 POI API", provider=selected, stage="configuration",
        )
    if selected == _PROVIDER_OVERPASS:
        from tool.poi_search._osm import OverpassPoiSearchProvider

        return OverpassPoiSearchProvider(ctx)
    api_key = _amap_api_key()
    if not api_key:
        raise EngineUnavailableError("未配置 AMAP_WEB_KEY 或 AMAP_API_KEY", provider=selected, stage="configuration")
    return AmapPoiSearchProvider(
        api_key=api_key,
        endpoint=_env_value("AMAP_POI_ENDPOINT", _DEFAULT_ENDPOINT),
        timeout_sec=_env_timeout(),
    )

def _provider_name(provider: PoiSearchProvider) -> str:
    return str(getattr(provider, "name", "injected"))

def _amap_api_key() -> str:
    return (
        os.environ.get("AMAP_WEB_KEY", "").strip()
        or os.environ.get("AMAP_API_KEY", "").strip()
    )

def _env_value(name: str, default: str) -> str:
    raw = os.environ.get(name, "").strip()
    return raw or default

def _env_timeout() -> float:
    raw = os.environ.get("AMAP_TIMEOUT_SEC", "").strip()
    if raw:
        try:
            value = float(raw)
        except ValueError:
            value = 0.0
        if value > 0:
            return value
    return _DEFAULT_TIMEOUT_SEC

_PROVIDER_LABELS = {"amap": "高德 POI", "google": "Google Places"}
_AMAP_ERROR_NAMES = frozenset({
    "UNKNOWN_ERROR", "INVALID_USER_KEY", "INVALID_USER_IP", "INVALID_USER_DOMAIN",
    "INSUFFICIENT_PRIVILEGES", "USERKEY_PLAT_NOMATCH", "DAILY_QUERY_OVER_LIMIT",
    "ACCESS_TOO_FREQUENT", "SERVICE_NOT_AVAILABLE", "INVALID_PARAMS",
    "MISSING_REQUIRED_PARAMS", "INVALID_REQUEST",
})
_GOOGLE_ERROR_NAMES = frozenset({
    "CANCELLED", "UNKNOWN", "INVALID_ARGUMENT", "DEADLINE_EXCEEDED", "NOT_FOUND",
    "ALREADY_EXISTS", "PERMISSION_DENIED", "RESOURCE_EXHAUSTED", "FAILED_PRECONDITION",
    "ABORTED", "OUT_OF_RANGE", "UNIMPLEMENTED", "INTERNAL", "UNAVAILABLE",
    "DATA_LOSS", "UNAUTHENTICATED",
})


def _provider_failure(
    provider: str, payload: Any, http_status: int | None, *, http_error: bool = False,
) -> EngineUnavailableError:
    # Provider messages and proxy pages may echo URLs, request parameters or credentials.
    data = payload if isinstance(payload, dict) else {}
    label = _PROVIDER_LABELS[provider]
    message = f"{label} HTTP {http_status}" if http_error else f"{label} 调用失败"
    provider_code = None
    if provider == "amap":
        info = data.get("info")
        if isinstance(info, str) and info in _AMAP_ERROR_NAMES:
            message += f"：{info}"
        code = data.get("infocode")
        if isinstance(code, (str, int)) and not isinstance(code, bool):
            digits = str(code)
            if len(digits) == 5 and digits.isascii() and digits.isdecimal():
                provider_code = digits
                message += f" (infocode={digits})"
    else:
        error = data.get("error")
        name = error.get("status") if isinstance(error, dict) else None
        if isinstance(name, str) and name in _GOOGLE_ERROR_NAMES:
            provider_code = name
            message += f"：{name}"
    return EngineUnavailableError(
        message, "engine_unavailable" if http_error else "provider_error",
        provider=provider, http_status=http_status, provider_code=provider_code,
    )


def _http_json(
    url: str,
    *,
    headers: dict[str, str],
    timeout_sec: float,
    provider: str,
    body: dict[str, Any] | None = None,
    attempt_info: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], int | None]:
    label = _PROVIDER_LABELS[provider]
    http_status = None
    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8") if body is not None else None
    )
    for key, value in headers.items():
        request.add_unredirected_header(key, value)

    def read_response(response):
        nonlocal http_status
        status = getattr(response, "status", None)
        if isinstance(status, int) and 100 <= status <= 599:
            http_status = status
        return response.read()

    diagnostics = {} if attempt_info is None else attempt_info

    def open_attempt(outgoing, *, timeout):
        diagnostics["sent"] = True
        if (previous := diagnostics.get("previous_error")) and (control := current_call.get()):
            control.record_retry(previous)
        return urllib.request.urlopen(outgoing, timeout=timeout)

    def record_amap_info(payload):
        if attempt_info is not None and isinstance(payload, dict):
            info = payload.get("info")
            if isinstance(info, str) and info in (_AMAP_ERROR_NAMES | {"SERVER_IS_BUSY"}):
                diagnostics["amap_info"] = info

    try:
        # The POI search owns its retry across transport, HTTP and provider errors.
        # Other callers keep the conservative transport-only reconnect.
        data = read_with_retry(request, timeout=timeout_sec, read=read_response,
                               replay_after_send=False, diagnostics=diagnostics,
                               opener=open_attempt if attempt_info is not None else None,
                               max_attempts=1 if attempt_info is not None else 2)
        raw = json.loads(data.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        payload = None
        try:
            with exc:
                if exc.fp is not None:
                    payload = json.loads(exc.read(8192))
        except (OSError, IncompleteRead, ValueError, RecursionError):
            pass
        record_amap_info(payload)
        error = _provider_failure(provider, payload, exc.code, http_error=True)
        error.diagnostics["retry_count"] = diagnostics["retry_count"]
        raise error from exc
    except (HTTPException, OSError) as exc:
        code, detail = classify_network_error(exc)
        error = EngineUnavailableError(f"{label}：{detail}", code, provider=provider, http_status=http_status)
        error.diagnostics["retry_count"] = diagnostics.get("retry_count", 0)
        raise error from exc
    except (ValueError, RecursionError) as exc:
        raise EngineUnavailableError(f"{label} 返回无效 JSON", provider=provider, http_status=http_status) from exc
    if not isinstance(raw, dict):
        raise EngineUnavailableError(f"{label} 回执不是 JSON 对象", provider=provider, http_status=http_status)
    record_amap_info(raw)
    if raw.get("error"):
        raise _provider_failure(provider, raw, http_status)
    return raw, http_status

def _append_query(endpoint: str, query: str) -> str:
    separator = "&" if urllib.parse.urlparse(endpoint).query else "?"
    return f"{endpoint}{separator}{query}"

def _normalize_results(payload: dict[str, Any], *, provider_name: str) -> list[dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        hits: list[dict[str, Any]] = []
        for item in payload["results"]:
            if not isinstance(item, dict):
                continue
            hit = _normalize_hit(item, provider_name=provider_name)
            if hit is not None:
                hits.append(hit)
        return hits
    pois = payload.get("pois") if isinstance(payload, dict) else None
    if not isinstance(pois, list):
        return []
    hits = []
    for item in pois:
        if not isinstance(item, dict):
            continue
        hit = _normalize_amap_poi(item, provider_name=provider_name)
        if hit is not None:
            hits.append(hit)
    return hits

def _normalize_hit(item: dict[str, Any], *, provider_name: str) -> dict[str, Any] | None:
    name = _amap_text(item.get("name"))
    provider_id = _amap_text(item.get("provider_id", item.get("id")))
    if not name and not provider_id:
        return None
    hit: dict[str, Any] = {
        "name": name or "",
        "source": _amap_text(item.get("source")) or provider_name,
    }
    address = _amap_text(item.get("address"))
    if address:
        hit["address"] = address
    category = _amap_text(item.get("category", item.get("type")))
    if category:
        hit["category"] = category
    location = item.get("location")
    parsed = None
    if isinstance(location, dict):
        point = _valid_point(location.get("lat"), location.get("lon", location.get("lng")))
        if point is not None:
            parsed = location_to_wgs84(point.lon, point.lat, location.get("crs") or _CRS_GCJ02)
    elif isinstance(location, str):
        parsed = _parse_location_string(location)
    if parsed is not None:
        hit["location"] = parsed
    if provider_id:
        hit["provider_id"] = provider_id
    return hit

def _normalize_amap_poi(item: dict[str, Any], *, provider_name: str) -> dict[str, Any] | None:
    name = _amap_text(item.get("name"))
    provider_id = _amap_text(item.get("id"))
    if not name and not provider_id:
        return None
    hit: dict[str, Any] = {
        "name": name or "",
        "source": provider_name,
    }
    address = _amap_text(item.get("address"))
    if address:
        hit["address"] = address
    category = _amap_text(item.get("type"))
    if category:
        hit["category"] = category
    parsed = _parse_location_string(item.get("location"))
    if parsed is not None:
        hit["location"] = parsed
    if provider_id:
        hit["provider_id"] = provider_id
    return hit

def _amap_text(raw: Any) -> str:
    if raw is None or isinstance(raw, bool):
        return ""
    if isinstance(raw, list):
        return ""
    if isinstance(raw, str):
        return raw.strip()
    return str(raw).strip()

def _parse_location_string(raw: Any) -> dict[str, float | str] | None:
    if not isinstance(raw, str) or not raw.strip() or raw.strip() == "[]":
        return None
    parts = raw.split(",")
    if len(parts) != 2:
        return None
    point = _valid_point(parts[1], parts[0])
    if point is None:
        return None
    lon, lat = to_wgs84(point.lon, point.lat, _CRS_GCJ02)
    return {"lon": lon, "lat": lat, "crs": CRS_WGS84}

def _valid_point(raw_lat: Any, raw_lon: Any) -> GeoPoint | None:
    lat, lon = _as_float(raw_lat), _as_float(raw_lon)
    if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return GeoPoint(lat=lat, lon=lon)

def _format_location(point: GeoPoint) -> str:
    return f"{_fmt_coord(point.lon)},{_fmt_coord(point.lat)}"

def _format_bbox(bbox: BBox) -> str:
    # 高德矩形：左上 | 右下。
    return (
        f"{_fmt_coord(bbox.west)},{_fmt_coord(bbox.north)}|"
        f"{_fmt_coord(bbox.east)},{_fmt_coord(bbox.south)}"
    )

def _format_polygon(points: tuple[tuple[float, float], ...]) -> str:
    coords = list(points)
    if len(coords) > 2 and coords[0] != coords[-1]:
        coords.append(coords[0])
    return "|".join(f"{_fmt_coord(lon)},{_fmt_coord(lat)}" for lon, lat in coords)

def _bbox_applied(bbox: BBox) -> dict[str, float]:
    return {"west": bbox.west, "south": bbox.south, "east": bbox.east, "north": bbox.north}

def _polygon_applied(points: tuple[tuple[float, float], ...]) -> list[list[float]]:
    return [[lon, lat] for lon, lat in points]

def _fmt_coord(value: float) -> str:
    return f"{value:.6f}"

def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * radius * math.asin(min(1.0, math.sqrt(a)))

def _optional_str(raw: Any) -> str | None:
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None

def _as_float(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            return float(raw.strip())
        except ValueError:
            return None
    return None

def _as_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and raw.is_integer():
        return int(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            return int(raw.strip())
        except ValueError:
            return None
    return None

def _strip_forbidden(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_forbidden(item)
            for key, item in value.items()
            if key not in _FORBIDDEN_KEYS
        }
    if isinstance(value, list):
        return [_strip_forbidden(item) for item in value]
    return value

def _fail(message: str, error_code: str) -> Observation:
    return Observation(ok=False, result=None, error=message, error_code=error_code)
