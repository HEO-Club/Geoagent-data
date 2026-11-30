"""streetview_query 共享执行器：默认百度全景 / Google 街景网页取图。"""

from __future__ import annotations

import json
import math
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from calendar import monthrange
from http.client import HTTPException, IncompleteRead
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

from PIL import Image
from shapely import intersects_xy
from shapely.geometry import Polygon

from tool._call_control import current_call
from tool._gate import allow_real_api as _allow_real_api
from tool._gate import load_tool_dotenv as _load_dotenv
from tool._network_errors import classify_network_error
from tool._region import is_mainland_china
from tool.contract import Observation, RuntimeContext, declared_inputs
from tool.runtime.image_store import put_image

_PROVIDER_AUTO = "auto"
_PROVIDER_MAPILLARY = "mapillary"
_PROVIDER_BAIDU = "baidu"
_PROVIDER_GOOGLE = "google"
_CRS_WGS84 = "wgs84"
_OP_OPEN = "open"
_OP_NAVIGATE = "navigate"
_OP_CHANGE_TIME = "change_time"
_OP_CAPTURE = "capture"
_DEFAULT_ENDPOINT = "https://graph.mapillary.com"
_DEFAULT_TIMEOUT_SEC = 30.0
_DEFAULT_UA = "geoagent-dataset/1.0 (streetview_query; local)"
_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_DEFAULT_SEARCH_RADIUS_M = 50
_SEARCH_RADIUS_MIN = 1
_SEARCH_RADIUS_MAX = 5000
_RADIUS_API_MAX_M = 50
_GOOGLE_COVERAGE_FALLBACK_MAX_M = 150
_LOOKUP_TRANSIENT_CODES = frozenset({
    "dns_resolution_failed", "network_error", "remote_disconnected", "timeout", "tls_eof",
})
_DEFAULT_IMAGE_LIMIT = 50
_SEARCH_RESULT_MAX = 20
_HISTORY_PAGE_LIMIT = 4
_LIMIT_MIN = 1
_LIMIT_MAX = 200
_DEFAULT_CAPTURE_WIDTH = 640
_DEFAULT_CAPTURE_HEIGHT = 480
_DEFAULT_FOV = 90.0
_EARTH_RADIUS_M = 6_371_000.0
_METERS_PER_DEG_LAT = 111_320.0
_YEAR_MIN = 1000
_YEAR_MAX = 2100
_SESSIONS_KEY = "streetview_sessions"
_SESSION_COUNTER_KEY = "streetview_session_counter"
_SEARCH_FIELDS = "id,captured_at,compass_angle,geometry,sequence,is_pano"
_IMAGE_FIELDS = (
    "id,captured_at,compass_angle,computed_compass_angle,"
    "computed_geometry,geometry,sequence,is_pano,"
    "thumb_1024_url,thumb_2048_url"
)
_YEAR_RE = re.compile(r"^(\d{4})$")
_YEAR_RANGE_RE = re.compile(r"^(\d{4})\s*[-–—至到]\s*(\d{4})$")
_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})$")
_DATE_RANGE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})\s*to\s*(\d{4}-\d{2}-\d{2})$",
    re.IGNORECASE,
)
_COORD_SPLIT_RE = re.compile(r"[,;，、\s]+")
_BEARING_ALIASES: dict[str, float] = {
    "n": 0.0,
    "north": 0.0,
    "北": 0.0,
    "正北": 0.0,
    "ne": 45.0,
    "northeast": 45.0,
    "东北": 45.0,
    "e": 90.0,
    "east": 90.0,
    "东": 90.0,
    "正东": 90.0,
    "se": 135.0,
    "southeast": 135.0,
    "东南": 135.0,
    "s": 180.0,
    "south": 180.0,
    "南": 180.0,
    "正南": 180.0,
    "sw": 225.0,
    "southwest": 225.0,
    "西南": 225.0,
    "w": 270.0,
    "west": 270.0,
    "西": 270.0,
    "正西": 270.0,
    "nw": 315.0,
    "northwest": 315.0,
    "西北": 315.0,
}
_FORWARD_ALIASES = frozenset(
    {"forward", "ahead", "next", "along", "along_road", "along the road", "前", "向前", "沿道路", "沿路"}
)
_BACK_ALIASES = frozenset({"back", "backward", "prev", "previous", "后", "向后", "回头"})
_EARLIEST_ALIASES = frozenset(
    {"earliest", "earliest available", "最早", "最早可用", "最早的", "check_earliest_available_streetview"}
)
_LATEST_ALIASES = frozenset({"latest", "newest", "最晚", "最新", "最晚可用"})
_MAPILLARY_ALIASES = frozenset({"mapillary", "mapillary.com"})
_BAIDU_ALIASES = frozenset(
    {"baidu", "baidu_pano", "baidu_panorama", "baidu panorama", "百度", "百度全景"}
)
_GOOGLE_ALIASES = frozenset(
    {"google", "google_street_view", "google street view", "streetview", "gsw"}
)
_AUTO_ALIASES = frozenset({"auto", "default", "auto_detect"})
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
    "拍摄日期来自该点已返回的 captured_at，不是网站上可选的任意年份",
    "指定年代没有覆盖时返回无覆盖，不会用当前街景证明过去",
    "默认国内走百度全景网页接口，国外走 Google 街景网页接口；Mapillary 仅在显式指定时使用",
    "无法唯一判定时，坐标串按 lon,lat 解析",
    "open 按名称核对地理编码候选，具体地标可附城市、国家；place_match 描述用于查询全景的地点",
    "open 默认查询最近全景，覆盖瓦片回退时返回实际查得的最近视点",
    "接口报错或回执无法解析不是无覆盖",
    "available_dates 仅来自当前点已返回的拍摄，不是全局完整编年史",
    "街景截图只供本次查看，用后删除本地文件",
]

class StreetviewInputError(Exception):
    """area / coordinates / session / time_range 无法按合同解析。"""

    def __init__(self, message: str, error_code: str) -> None:
        super().__init__(message)
        self.error_code = error_code

class EngineUnavailableError(Exception):
    """真实街景服务未配置、被闸门拒绝或调用失败。"""

    def __init__(self, message: str, error_code: str = "engine_unavailable", *,
                 diagnostics: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.diagnostics = diagnostics or {}

@dataclass(frozen=True)
class GeoPoint:
    """WGS84 点；本执行器不转换坐标系。"""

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
    """解析后的查询范围。"""

    text: str | None = None
    center: GeoPoint | None = None
    radius_m: int | None = None
    bbox: BBox | None = None
    polygon: tuple[tuple[float, float], ...] | None = None
    unsupported: Any = None
    applied: Any = None

@dataclass(frozen=True)
class TimeWindow:
    """闭区间日期窗，只用于过滤 captured_at。"""

    start: date
    end: date

@dataclass(frozen=True)
class TimeSpec:
    """change_time 的可执行时间条件。"""

    window: TimeWindow | None = None
    earliest: bool = False
    latest: bool = False
    applied: Any = None

@dataclass(frozen=True)
class ImageSearchRequest:
    """街景查询范围和最近点检索参数。"""

    bbox: BBox
    start_captured_at: str | None = None
    end_captured_at: str | None = None
    limit: int = _DEFAULT_IMAGE_LIMIT
    center: GeoPoint | None = None
    radius_m: int | None = None
    follow_paging: bool = False

    @property
    def search_center(self) -> GeoPoint:
        return self.center or GeoPoint(
            lat=(self.bbox.south + self.bbox.north) / 2.0,
            lon=(self.bbox.west + self.bbox.east) / 2.0,
        )

@dataclass(frozen=True)
class ImageRecord:
    """归一化后的街景视点。"""

    image_id: str
    lat: float | None = None
    lon: float | None = None
    captured_at: str | None = None
    captured_date: date | None = None
    compass_angle: float | None = None
    sequence_id: str | None = None
    is_pano: bool = False
    thumb_url: str | None = None
    neighbors: tuple[ImageRecord, ...] = ()
    history: tuple[ImageRecord, ...] = ()

@dataclass
class StreetviewSession:
    """一次街景会话；无覆盖时只保留查询点。"""

    session_id: str
    provider: str
    lat: float | None = None
    lon: float | None = None
    image_id: str | None = None
    sequence_id: str | None = None
    captured_at: str | None = None
    compass_angle: float | None = None
    is_pano: bool = False
    thumb_url: str | None = None
    coverage: bool = False
    neighbors: list[ImageRecord] = field(default_factory=list)
    history: list[ImageRecord] = field(default_factory=list)
    renders_perspective: bool = False
    needs_metadata: bool = False

@runtime_checkable
class StreetviewProvider(Protocol):
    """可注入的街景后端；测试用 extras['streetview_query_provider'] 替换。"""

    def search_images(self, request: ImageSearchRequest) -> list[dict[str, Any]]:
        """按 bbox 检索影像，返回可归一化的 JSON 对象列表。"""

    def get_image(self, image_id: str) -> dict[str, Any]:
        """按影像 ID 取元数据。"""

    def list_sequence(self, sequence_id: str) -> list[str]:
        """返回序列中按行驶顺序排列的影像 ID。"""

    def fetch_image_bytes(self, url: str) -> bytes:
        """下载缩略图字节。"""

class _MapillaryPage(list[dict[str, Any]]):
    """List-compatible search response retaining whether the upstream result was truncated."""

    def __init__(self, rows: list[dict[str, Any]], *, truncated: bool) -> None:
        super().__init__(rows)
        self.truncated = truncated


def _after_cursor(paging: dict[str, Any], next_url: str) -> str | None:
    cursors = paging.get("cursors")
    cursor = cursors.get("after") if isinstance(cursors, dict) else None
    if isinstance(cursor, str) and cursor:
        return cursor
    try:
        query = urllib.parse.urlsplit(next_url).query
    except ValueError:
        return None
    return urllib.parse.parse_qs(query).get("after", [None])[0]


class MapillaryStreetviewProvider:
    """Mapillary Graph API 适配器；访问令牌与端点只读环境变量。"""

    name = _PROVIDER_MAPILLARY
    crs = _CRS_WGS84

    def __init__(
        self,
        *,
        access_token: str,
        endpoint: str,
        timeout_sec: float,
        user_agent: str,
    ) -> None:
        self._access_token = access_token
        self._endpoint = endpoint.rstrip("/")
        self._timeout_sec = timeout_sec
        self._user_agent = user_agent

    def search_images(self, request: ImageSearchRequest) -> list[dict[str, Any]]:
        """可用半径覆盖时按中心检索，大范围用 bbox。"""
        limit = max(_LIMIT_MIN, min(_SEARCH_RESULT_MAX, request.limit))
        params: dict[str, str] = {
            "access_token": self._access_token,
            "fields": _SEARCH_FIELDS,
            "limit": str(limit),
        }
        box = request.bbox
        if request.radius_m is not None and request.radius_m > _RADIUS_API_MAX_M:
            params["bbox"] = ",".join(_coord_param(value) for value in (box.west, box.south, box.east, box.north))
        else:
            center = request.search_center
            radius = request.radius_m if request.radius_m is not None else min(_RADIUS_API_MAX_M, _bbox_radius(box, center))
            params.update(lat=_coord_param(center.lat), lng=_coord_param(center.lon), radius=str(max(1, radius)))
        if request.start_captured_at:
            params["start_captured_at"] = request.start_captured_at
        if request.end_captured_at:
            params["end_captured_at"] = request.end_captured_at
        rows = []
        seen_cursors = set()
        pages = _HISTORY_PAGE_LIMIT if request.follow_paging else 1
        for _ in range(pages):
            payload = self._get_json("/images", params, error_prefix="Mapillary 影像检索")
            data = payload.get("data")
            if not isinstance(data, list):
                raise EngineUnavailableError("Mapillary 影像检索回执缺少影像列表", "provider_error")
            rows.extend(item for item in data if isinstance(item, dict))
            paging = payload.get("paging")
            next_url = paging.get("next") if isinstance(paging, dict) else None
            truncated = bool(next_url) or len(data) >= limit
            if not request.follow_paging or not isinstance(next_url, str) or not next_url:
                break
            cursor = _after_cursor(paging, next_url)
            if not cursor or cursor in seen_cursors:
                break
            seen_cursors.add(cursor)
            params["after"] = cursor
        return _MapillaryPage(rows, truncated=truncated)

    def get_image(self, image_id: str) -> dict[str, Any]:
        token = image_id.strip()
        if not token:
            raise EngineUnavailableError("Mapillary 影像 ID 为空")
        params = {
            "access_token": self._access_token,
            "fields": _IMAGE_FIELDS,
        }
        payload = self._get_json(f"/{urllib.parse.quote(token)}", params, error_prefix="Mapillary 影像")
        if not isinstance(payload, dict):
            raise EngineUnavailableError("Mapillary 影像回执不是 JSON 对象")
        return payload

    def list_sequence(self, sequence_id: str) -> list[str]:
        token = sequence_id.strip()
        if not token:
            return []
        params = {
            "access_token": self._access_token,
            "sequence_id": token,
        }
        ids: list[str] = []
        seen_cursors: set[str] = set()
        deadline = time.monotonic() + self._timeout_sec
        while True:
            if time.monotonic() >= deadline:
                raise EngineUnavailableError("Mapillary 序列分页超时", "timeout")
            payload = self._get_json("/image_ids", params, error_prefix="Mapillary 序列")
            data = payload.get("data")
            if not isinstance(data, list):
                raise EngineUnavailableError("Mapillary 序列回执缺少影像列表", "provider_error")
            for item in data:
                value = item.get("id") if isinstance(item, dict) else item
                if not isinstance(value, str) or not value.strip():
                    raise EngineUnavailableError("Mapillary 序列回执中的影像编号无效", "provider_error")
                image_id = value.strip()
                if not ids or ids[-1] != image_id:
                    ids.append(image_id)
            paging = payload.get("paging")
            next_url = paging.get("next") if isinstance(paging, dict) else None
            if not next_url:
                return ids
            cursor = _after_cursor(paging, next_url) if isinstance(next_url, str) else None
            if not cursor or cursor in seen_cursors:
                raise EngineUnavailableError("Mapillary 序列分页缺少可继续的游标", "incomplete_sequence")
            seen_cursors.add(cursor)
            params["after"] = cursor

    def fetch_image_bytes(self, url: str) -> bytes:
        return _http_bytes(
            url,
            headers={"User-Agent": self._user_agent},
            timeout_sec=self._timeout_sec,
            error_prefix="Mapillary 缩略图",
        )

    def _get_json(self, path: str, params: dict[str, str], *, error_prefix: str) -> dict[str, Any]:
        url = _append_query(f"{self._endpoint}{path}", urllib.parse.urlencode(params))
        raw = _http_json(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": self._user_agent,
            },
            timeout_sec=self._timeout_sec,
            error_prefix=error_prefix,
        )
        if not isinstance(raw, dict):
            raise EngineUnavailableError(f"{error_prefix} 回执不是 JSON 对象")
        return raw

def execute_open(
    *,
    purpose: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
) -> Observation:
    """打开指定地点或坐标的街景会话。"""

    diagnostics: dict[str, Any] = {}
    try:
        inputs = declared_inputs(inputs, "area", "coordinates", "provider", "country_code")
        requested = inputs.get("provider")
        _reject_unsupported_provider(requested)
        country = inputs.get("country_code")
        if country is not None:
            if not isinstance(country, str) or not re.fullmatch(r"[a-zA-Z]{2}", country.strip()):
                raise StreetviewInputError("country_code 应为两位国家或地区代码", "invalid_country_code")
            inputs["country_code"] = country.strip().upper()
        location = _resolve_search_location(
            inputs,
            ctx,
            require_geometry=True,
            geocode_place_names=True,
            purpose=purpose,
            diagnostics=diagnostics,
        )
        diagnostics["stage"] = "panorama_lookup"
        provider = _resolve_provider(ctx, requested=requested, location=location)
        diagnostics["provider"] = _provider_name(provider)
        chosen = _open_viewpoint(provider, location, diagnostics)
        session = _new_session(
            ctx,
            provider_name=_provider_name(provider),
            lat=location.center.lat,
            lon=location.center.lon,
            renders_perspective=_provider_renders_perspective(provider),
        )
        _apply_record(session, chosen)
        session.needs_metadata = diagnostics["stage"] == "coverage_lookup"
        _store_session(ctx, session)
        return _ok(
            _OP_OPEN,
            session,
            coverage=chosen is not None,
            diagnostics=diagnostics,
            applied=_applied(
                provider,
                location=location,
                extra={
                    "search_radius_m": diagnostics.get("center_probe_radius_m", location.radius_m),
                    **location.geocode_applied,
                },
            ),
            ctx=ctx,
        )
    except StreetviewInputError as exc:
        return _fail(str(exc), exc.error_code, diagnostics)
    except EngineUnavailableError as exc:
        return _fail(str(exc), exc.error_code, {**diagnostics, **exc.diagnostics})

def execute_navigate(
    *,
    purpose: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
) -> Observation:
    """沿道路或方向移动街景视点。"""

    diagnostics: dict[str, Any] = {"stage": "navigation"}
    try:
        inputs = declared_inputs(inputs, "session", "area", "direction", "distance_m")
        direction_raw = inputs.get("direction")
        if direction_raw is None or direction_raw == "":
            raise StreetviewInputError("缺少必填输入 direction", "missing_input")
        bearing, step_sign = _parse_direction(direction_raw)
        distance_m = _parse_distance_m(inputs.get("distance_m"))
        session, location = _resolve_session_or_location(inputs, ctx, purpose, diagnostics)
        provider = _resolve_provider(
            ctx,
            location=location,
            session=session,
        )
        session.provider = _provider_name(provider)
        diagnostics.update(provider=session.provider, stage="navigation")
        session.renders_perspective = session.renders_perspective or _provider_renders_perspective(provider)
        if distance_m != 0:
            _resolve_coverage_metadata(provider, session, diagnostics)
        if session.image_id is None:
            diagnostics["stage"] = "panorama_lookup"
            records = _search_records(provider, location)
            chosen = _closest_record(records, location.center)
            _apply_record(session, chosen)
            diagnostics["stage"] = "navigation"
        moved = False
        start_point = GeoPoint(session.lat, session.lon) if session.lat is not None and session.lon is not None else None
        if session.image_id is not None and distance_m != 0:
            if session.neighbors or session.provider in {_PROVIDER_GOOGLE, _PROVIDER_BAIDU}:
                target = _step_along_neighbors(
                    session,
                    bearing=bearing,
                    step_sign=step_sign,
                    distance_m=distance_m,
                )
            else:
                target = _step_along_sequence(
                    provider,
                    session,
                    bearing=bearing,
                    step_sign=step_sign,
                    distance_m=distance_m,
                )
            if target is not None and target.image_id != session.image_id:
                # Adjacency and history belong to the panorama that supplied them.
                _apply_record(session, target)
                # Road links contain the destination ID and position only.
                # Fetch its own links/history when the next operation needs them.
                session.needs_metadata = session.provider in {_PROVIDER_GOOGLE, _PROVIDER_BAIDU}
                moved = True
        _store_session(ctx, session)
        extra: dict[str, Any] = {"direction": _stringify(direction_raw)}
        if bearing is not None:
            extra["bearing"] = bearing
        if step_sign is not None:
            extra["step"] = "forward" if step_sign > 0 else "back"
        if distance_m is not None:
            extra["distance_m"] = distance_m
            if start_point is not None and session.lat is not None and session.lon is not None:
                extra["displacement_m"] = _haversine_m(start_point, GeoPoint(session.lat, session.lon))
        return _ok(
            _OP_NAVIGATE,
            session,
            coverage=session.coverage,
            moved=moved,
            diagnostics=diagnostics,
            applied=_applied(provider, location=location, extra=extra),
            ctx=ctx,
        )
    except StreetviewInputError as exc:
        return _fail(str(exc), exc.error_code, diagnostics)
    except EngineUnavailableError as exc:
        return _fail(str(exc), exc.error_code, {**diagnostics, **exc.diagnostics})

def execute_change_time(
    *,
    purpose: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
) -> Observation:
    """切换街景年份：只从实际 captured_at 中选择。"""

    diagnostics: dict[str, Any] = {"stage": "time_selection"}
    try:
        inputs = declared_inputs(inputs, "session", "area", "time_range")
        if inputs.get("time_range") is None or inputs.get("time_range") == "":
            raise StreetviewInputError("缺少必填输入 time_range", "missing_input")
        spec = _parse_time_spec(inputs.get("time_range"))
        session, location = _resolve_session_or_location(inputs, ctx, purpose, diagnostics)
        provider = _resolve_provider(ctx, location=location, session=session)
        session.provider = _provider_name(provider)
        diagnostics.update(provider=session.provider, stage="time_selection")
        session.renders_perspective = session.renders_perspective or _provider_renders_perspective(provider)
        if not session.history:
            _resolve_coverage_metadata(provider, session, diagnostics)
        if session.renders_perspective and not session.image_id and not session.history:
            diagnostics["stage"] = "panorama_lookup"
            nearby = _search_records(provider, location)
            _apply_record(session, _closest_record(nearby, location.center))
        if session.history or session.renders_perspective:
            records = _session_time_records(session)
        else:
            diagnostics["stage"] = "panorama_lookup"
            records = _search_records(provider, location, time_spec=spec)
            # An empty date window alone says nothing about imagery from other years.
            if isinstance(provider, MapillaryStreetviewProvider) and spec.window and not records:
                records = _session_time_records(session) or _search_records(provider, location)
        diagnostics["stage"] = "time_selection"
        available_dates = _available_dates(records)
        chosen = _select_by_time(records, spec, location.center)
        if chosen is None:
            _clear_image_evidence(session)
        else:
            resolve_baidu_links = session.provider == _PROVIDER_BAIDU and (
                chosen.image_id != session.image_id or session.needs_metadata
            )
            _apply_record(session, chosen)
            session.needs_metadata = resolve_baidu_links
        if session.renders_perspective:
            # Keep the full set of editions at this point, including the original
            # panorama after a switch or a date miss. A miss still clears capture.
            session.history = [row for row in records if row.image_id != session.image_id]
        _store_session(ctx, session)
        extra: dict[str, Any] = {"time_range": spec.applied}
        return _ok(
            _OP_CHANGE_TIME,
            session,
            coverage=chosen is not None,
            spatial_coverage=bool(records),
            diagnostics=diagnostics,
            available_dates=available_dates,
            applied=_applied(provider, location=location, extra=extra),
            ctx=ctx,
        )
    except StreetviewInputError as exc:
        return _fail(str(exc), exc.error_code, diagnostics)
    except EngineUnavailableError as exc:
        return _fail(str(exc), exc.error_code, {**diagnostics, **exc.diagnostics})

def execute_capture(
    *,
    purpose: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
) -> Observation:
    """从街景会话获取指定视角画面。"""

    del purpose
    diagnostics: dict[str, Any] = {"stage": "capture"}
    try:
        inputs = declared_inputs(inputs, "session", "heading", "pitch", "fov")
        session = _load_session(inputs, ctx, required=True)
        diagnostics["provider"] = session.provider
        if not session.coverage or not session.image_id:
            raise StreetviewInputError("当前会话没有可截图的影像。请选择有坐标依据的附近视点重新 open，或选取有影像的日期，再用 coverage=true 的会话截图。", "no_coverage")
        heading = _parse_angle(inputs.get("heading"), "heading", 0.0, 360.0)
        pitch = _parse_angle(inputs.get("pitch"), "pitch", -90.0, 90.0)
        fov = _parse_angle(inputs.get("fov"), "fov", 1.0, 180.0)
        provider = _resolve_provider(ctx, session=session)
        diagnostics["provider"] = _provider_name(provider)
        applied_heading = heading
        applied_pitch = 0.0 if pitch is None else pitch
        applied_fov = _DEFAULT_FOV if fov is None else fov
        perspective = session.renders_perspective or _provider_renders_perspective(provider)
        record: ImageRecord | None = None
        if not perspective:
            record = _image_record(provider, session.image_id, {})
            if record.thumb_url:
                session.thumb_url = record.thumb_url
        pano = bool(session.is_pano or (record.is_pano if record is not None else False))
        if perspective:
            if applied_heading is None:
                applied_heading = session.compass_angle if session.compass_angle is not None else 0.0
            renderer = getattr(provider, "render_view", None)
            if not callable(renderer):
                raise EngineUnavailableError("街景后端未提供按朝向截图")
            image_bytes = renderer(
                session.image_id,
                heading=applied_heading,
                pitch=applied_pitch,
                fov=applied_fov,
                width=_DEFAULT_CAPTURE_WIDTH,
                height=_DEFAULT_CAPTURE_HEIGHT,
            )
            pano = True
        else:
            image_bytes = provider.fetch_image_bytes(
                (record.thumb_url if record is not None else None) or session.thumb_url or ""
            )
        if not image_bytes:
            raise EngineUnavailableError("街景缩略图为空")
        try:
            pil = Image.open(BytesIO(image_bytes))
            pil.load()
        except OSError as exc:
            raise EngineUnavailableError("街景截图无法解码", "invalid_image") from exc
        if pano and not perspective:
            if applied_heading is None:
                applied_heading = session.compass_angle if session.compass_angle is not None else 0.0
            pil = _project_pano(
                pil,
                heading=applied_heading,
                pitch=applied_pitch,
                fov=applied_fov,
            )
        elif not pano:
            applied_heading = session.compass_angle
            applied_pitch = None
            applied_fov = None
        extra: dict[str, Any] = {
            "pano": pano,
            "width": pil.width,
            "height": pil.height,
        }
        if applied_heading is not None:
            extra["heading"] = applied_heading
        if applied_pitch is not None:
            extra["pitch"] = applied_pitch
        if applied_fov is not None:
            extra["fov"] = applied_fov
        image_id, path = put_image(pil, source_id=session.image_id, suffix="jpeg", ctx=ctx)
        try:
            # Trusted transport hook, never supplied by Tool inputs. Encode while
            # pixels exist, then delete even if delivery preparation fails.
            consumer = ctx.extras.get('_streetview_image_consumer') if ctx is not None else None
            if callable(consumer):
                consumer(image_id)
        except (OSError, ValueError) as exc:
            raise EngineUnavailableError(
                "街景截图未能交付图像", "image_delivery_failed", diagnostics={"stage": "image_delivery"}
            ) from exc
        finally:
            _discard_captured_image(ctx, image_id, path)
        return _ok(
            _OP_CAPTURE,
            session,
            coverage=True,
            image_id=image_id,
            applied=_applied(provider, extra=extra),
            artifacts={"image_ids": [image_id]},
            ctx=ctx,
            pano=pano,
            perspective=perspective,
            diagnostics=diagnostics,
        )
    except StreetviewInputError as exc:
        return _fail(str(exc), exc.error_code, diagnostics)
    except EngineUnavailableError as exc:
        return _fail(str(exc), exc.error_code, {**diagnostics, **exc.diagnostics})

def _ok(
    operation: str,
    session: StreetviewSession,
    *,
    coverage: bool,
    spatial_coverage: bool | None = None,
    applied: dict[str, Any],
    ctx: RuntimeContext | None,
    moved: bool | None = None,
    available_dates: list[str] | None = None,
    image_id: str | None = None,
    artifacts: dict[str, Any] | None = None,
    pano: bool | None = None,
    perspective: bool | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> Observation:
    result: dict[str, Any] = {
        "operation": operation,
        "coverage": coverage,
        "session": session.session_id,
        "viewpoint": _viewpoint(session) if coverage and session.image_id else None,
        "applied": applied,
        "assumptions": _assumptions(pano=pano, perspective=perspective),
    }
    if moved is not None:
        result["moved"] = moved
    if spatial_coverage is not None:
        result["spatial_coverage"] = spatial_coverage
    if not coverage:
        result["next_action"] = (
            "跳过当前视图的 capture。从 available_dates 选择有影像的日期并调用 change_time。"
            if spatial_coverage and available_dates
            else "跳过当前视图的 capture。若有附近公共道路的坐标依据，用新视点 open；否则记录街景证据缺口。"
        )
    if available_dates is not None:
        result["available_dates"] = available_dates
    if image_id is not None:
        result["image_id"] = image_id
    if ctx is not None:
        ctx.active_session = session.session_id
    return Observation(
        ok=True,
        result=_strip_forbidden(result),
        artifacts=artifacts or {},
        session=session.session_id,
        diagnostics=diagnostics,
    )

def _assumptions(*, pano: bool | None, perspective: bool | None = None) -> list[str]:
    items = list(_ASSUMPTIONS)
    if pano is False:
        items.append("当前影像不是全景，capture 返回原图朝向，不能按任意 heading/pitch 重投影")
    elif pano is True and perspective:
        items.append("全景由服务端按 heading/pitch/fov 截透视图片")
    elif pano is True:
        items.append("全景按 heading/pitch/fov 从等距柱状图投影，不是服务端任意年份截图")
    return items

def _applied(
    provider: StreetviewProvider,
    *,
    location: _SearchLocation | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "provider": _provider_name(provider),
        "crs": _CRS_WGS84,
    }
    if location is not None:
        payload["bbox"] = _bbox_applied(location.bbox)
        payload["center"] = {"lat": location.center.lat, "lon": location.center.lon}
        if location.area.applied is not None:
            payload["area"] = location.area.applied
        if location.area.unsupported is not None:
            payload["unsupported"] = {"area": location.area.unsupported}
    if extra:
        payload.update(extra)
    return payload

def _viewpoint(session: StreetviewSession) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "image_id": session.image_id,
        "sequence_id": session.sequence_id,
        "lat": session.lat,
        "lon": session.lon,
        "captured_at": session.captured_at,
        "compass_angle": session.compass_angle,
        "is_pano": session.is_pano,
    }
    if session.captured_at:
        payload["captured_at_precision"] = "month" if len(session.captured_at) == 7 else "day"
    return payload

def _search_records(
    provider: StreetviewProvider,
    location: _SearchLocation,
    *,
    probe_radius_m: int | None = None,
    time_spec: TimeSpec | None = None,
) -> list[ImageRecord]:
    window = time_spec.window if time_spec else None
    payload = provider.search_images(
        ImageSearchRequest(
            bbox=location.bbox,
            center=location.center,
            radius_m=location.radius_m if probe_radius_m is None else probe_radius_m,
            limit=_image_limit(),
            start_captured_at=f"{window.start}T00:00:00Z" if window else None,
            end_captured_at=f"{window.end}T23:59:59.999Z" if window else None,
            follow_paging=time_spec is not None,
        )
    )
    records = _scoped_records(provider, location, payload)
    if time_spec and isinstance(payload, _MapillaryPage) and payload.truncated:
        # A verified hit satisfies a date window. Extremes and absence require the complete set.
        if not window or _select_by_time(records, time_spec, location.center) is None:
            raise EngineUnavailableError("Mapillary 日期检索未取全候选，无法确认该时间条件。", "partial_coverage_search")
    return records


def _scoped_records(provider: StreetviewProvider, location: _SearchLocation, payload: list[dict[str, Any]]) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    unresolved = []
    detail_failure = None
    bbox = location.bbox
    polygon = Polygon(location.area.polygon) if location.area.polygon else None
    for item in payload:
        record = _normalize_image(item)
        if record is None:
            continue
        point = _record_point(record)
        if point is None:
            try:
                detail = _normalize_image(provider.get_image(record.image_id))
            except EngineUnavailableError as exc:
                if exc.error_code in {"cancelled", "timeout"}:
                    raise
                detail_failure = exc
                detail = None
            if detail is None or detail.image_id != record.image_id or (point := _record_point(detail)) is None:
                unresolved.append(record.image_id)
                continue
            record = detail
        if polygon is not None:
            inside = intersects_xy(polygon, point.lon, point.lat)
        elif location.area.bbox is not None:
            inside = bbox.west <= point.lon <= bbox.east and bbox.south <= point.lat <= bbox.north
        else:
            inside = _haversine_m(location.center, point) <= max(1, location.radius_m)
        if inside:
            records.append(record)
    if not records and unresolved:
        message = f"候选影像 {', '.join(unresolved[:3])} 的拍摄位置未知，无法确认范围内覆盖。"
        if detail_failure is not None:
            raise EngineUnavailableError(message, detail_failure.error_code, diagnostics=detail_failure.diagnostics)
        raise EngineUnavailableError(message, "panorama_location_unknown")
    if not records and isinstance(payload, _MapillaryPage) and payload.truncated:
        raise EngineUnavailableError("Mapillary 候选已截断，尚不能确认指定范围内是否有街景。", "partial_coverage_search")
    if not records and (location.area.bbox is not None or polygon is not None):
        nearest_only = _provider_name(provider) in {_PROVIDER_GOOGLE, _PROVIDER_BAIDU}
        capped = location.radius_m > getattr(provider, "max_search_radius_m", math.inf)
        if nearest_only and (payload or capped or _provider_name(provider) == _PROVIDER_BAIDU):
            raise EngineUnavailableError("最近点查询未确认指定区域内的全景。", "partial_coverage_search")
    return records


def _open_viewpoint(
    provider: StreetviewProvider, location: _SearchLocation, diagnostics: dict[str, Any],
) -> ImageRecord | None:
    center, radius = location.center, location.radius_m
    unverified = None
    if isinstance(provider, MapillaryStreetviewProvider) and radius > _RADIUS_API_MAX_M:
        # For open, one verified point inside the requested scope is sufficient.
        # A miss in this cheaper centre probe must fall through to the full query.
        try:
            central = _search_records(provider, location, probe_radius_m=_RADIUS_API_MAX_M)
        except EngineUnavailableError as exc:
            if exc.error_code == "panorama_location_unknown":
                unverified = exc
            elif exc.error_code != "partial_coverage_search":
                raise
        else:
            if central:
                diagnostics["center_probe_radius_m"] = _RADIUS_API_MAX_M
                return _closest_record(central, center)
    try:
        found = _closest_record(_search_records(provider, location), center)
        if found is None and unverified is not None:
            raise unverified
        return found
    except EngineUnavailableError as error:
        fallback = getattr(provider, "search_coverage", None)
        transient = error.error_code in _LOOKUP_TRANSIENT_CODES or error.diagnostics.get("http_status") in {502, 503, 504}
        control = current_call.get()
        if (
            _provider_name(provider) != _PROVIDER_GOOGLE or not callable(fallback)
            or not getattr(provider, "supports_coverage_fallback", False)
            or not transient or radius > _GOOGLE_COVERAGE_FALLBACK_MAX_M
            or (control is not None and control.stop_reason())
        ):
            raise

        attempts = list(diagnostics.get("attempts", ()))
        attempts.append({**error.diagnostics, "stage": "panorama_lookup", "error_code": error.error_code})
        diagnostics["attempts"] = attempts
        try:
            coverage = fallback(center.lat, center.lon, radius)
        except EngineUnavailableError as fallback_error:
            attempts.append({**fallback_error.diagnostics, "stage": "coverage_lookup",
                             "error_code": fallback_error.error_code})
            if fallback_error.error_code == "cancelled":
                raise
        else:
            attempts.extend({**problem.diagnostics, "stage": "coverage_lookup", "error_code": problem.error_code}
                            for problem in coverage.failures)
            if control is not None and (stopped := control.stop_reason()):
                raise EngineUnavailableError(*stopped) from error
            cancelled = next((problem for problem in coverage.failures if problem.error_code == "cancelled"), None)
            if cancelled is not None:
                raise cancelled from error
            records = _scoped_records(provider, location, coverage.records)
            chosen = _closest_record(records, center)
            if chosen is not None:
                diagnostics["stage"] = "coverage_lookup"
                return chosen
            if not coverage.failures:
                attempts.append({"stage": "coverage_lookup", "error_code": "no_candidate"})
        # A failed or empty secondary query does not establish that the normal source had no coverage.
        raise


def _resolve_coverage_metadata(
    provider: StreetviewProvider, session: StreetviewSession, diagnostics: dict[str, Any],
) -> None:
    # A tile-only or restored view has no in-memory history and road links.
    resolve = getattr(provider, "resolve_opened_panorama", None)
    if (
        not session.needs_metadata or not callable(resolve) or not session.image_id
        or session.lat is None or session.lon is None
    ):
        return
    previous_stage = diagnostics["stage"]
    diagnostics["stage"] = "panorama_lookup"
    record = _normalize_image(resolve(session.image_id, session.lat, session.lon))
    if record is None or record.image_id != session.image_id:
        raise EngineUnavailableError("街景服务无法确认当前视点的日期或道路连接", "panorama_metadata_unavailable")
    retained = {item.image_id: item for item in session.history}
    _apply_record(session, record)
    retained.update((item.image_id, item) for item in session.history)
    session.history = list(retained.values())
    diagnostics["stage"] = previous_stage

def _closest_record(records: list[ImageRecord], center: GeoPoint) -> ImageRecord | None:
    best: ImageRecord | None = None
    best_dist = math.inf
    for record in records:
        point = _record_point(record)
        if point is None:
            continue
        dist = _haversine_m(center, point)
        if dist < best_dist:
            best = record
            best_dist = dist
    return best


def _session_time_records(session: StreetviewSession) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    if session.image_id:
        captured_at, captured_date = _parse_captured_at(session.captured_at)
        records.append(
            ImageRecord(
                image_id=session.image_id,
                lat=session.lat,
                lon=session.lon,
                captured_at=captured_at,
                captured_date=captured_date,
                compass_angle=session.compass_angle,
                sequence_id=session.sequence_id,
                is_pano=session.is_pano,
                thumb_url=session.thumb_url,
                neighbors=tuple(session.neighbors),
            )
        )
    records.extend(session.history)
    return records


def _step_along_neighbors(
    session: StreetviewSession,
    *,
    bearing: float | None,
    step_sign: int | None,
    distance_m: float | None,
) -> ImageRecord | None:
    """在 open 已保存的相邻点中走一步，不再重新检索。"""

    origin = (
        GeoPoint(lat=session.lat, lon=session.lon)
        if session.lat is not None and session.lon is not None
        else None
    )
    wanted = bearing
    if step_sign is not None:
        base = wanted if wanted is not None else session.compass_angle
        if base is None:
            return None
        wanted = base if step_sign > 0 else (base + 180.0) % 360.0
    remaining = [item for item in session.neighbors if item.image_id != session.image_id]
    if not remaining or distance_m == 0:
        return None
    if wanted is None or origin is None:
        return None
    # Only these outgoing links are known. Siblings need not connect to each other.
    best = None
    best_score = (90.0, math.inf)
    for item in remaining:
        dest = _record_point(item)
        if dest is None or dest == origin:
            continue
        deviation = _angle_diff(_bearing_deg(origin, dest), wanted)
        if deviation >= 90:
            continue
        score = (deviation, abs(_haversine_m(origin, dest) - (distance_m or 0)))
        if score < best_score:
            best, best_score = item, score
    return best

def _select_by_time(
    records: list[ImageRecord],
    spec: TimeSpec,
    center: GeoPoint,
) -> ImageRecord | None:
    dated = [item for item in records if item.captured_date is not None]
    if not dated:
        return None
    if spec.earliest:
        oldest = min(dated, key=lambda item: item.captured_date or date.max)
        return _closest_record(
            [item for item in dated if item.captured_date == oldest.captured_date],
            center,
        )
    if spec.latest:
        newest = max(dated, key=lambda item: item.captured_date or date.min)
        return _closest_record(
            [item for item in dated if item.captured_date == newest.captured_date],
            center,
        )
    window = spec.window
    if window is None:
        return None
    matched = []
    uncertain_months: set[str] = set()
    for item in dated:
        start = item.captured_date
        assert start is not None
        end = start
        if item.captured_at and len(item.captured_at) == 7:
            end = start.replace(day=monthrange(start.year, start.month)[1])
        if window.start <= start and end <= window.end:
            matched.append(item)
        elif item.captured_at and start <= window.end and window.start <= end:
            uncertain_months.add(item.captured_at)
    if not matched and uncertain_months:
        months = "、".join(sorted(uncertain_months))
        raise StreetviewInputError(
            f"可用影像的拍摄日期只精确到月（{months}），无法确认所查日期。可按完整月份查询。",
            "date_precision_insufficient",
        )
    return _closest_record(matched, center)

def _available_dates(records: list[ImageRecord]) -> list[str]:
    dates = sorted({item.captured_at[:10] for item in records if item.captured_at})
    return dates

def _step_along_sequence(
    provider: StreetviewProvider,
    session: StreetviewSession,
    *,
    bearing: float | None,
    step_sign: int | None,
    distance_m: float | None,
) -> ImageRecord | None:
    current_id = session.image_id
    if current_id is None:
        return None
    cache: dict[str, ImageRecord] = {}
    current = _image_record(provider, current_id, cache)
    sequence_id = current.sequence_id or session.sequence_id
    if not sequence_id:
        return None
    sequence = provider.list_sequence(sequence_id)
    if current_id not in sequence:
        raise EngineUnavailableError("街景序列未包含当前影像，无法确认相邻视点", "incomplete_sequence")
    index = sequence.index(current_id)
    direction = _sequence_direction(
        provider,
        sequence,
        index,
        current,
        cache,
        bearing=bearing,
        step_sign=step_sign,
    )
    if direction is None:
        return None
    if distance_m is None:
        nxt = index + direction
        if not 0 <= nxt < len(sequence):
            return None
        return _image_record(provider, sequence[nxt], cache)
    traveled = 0.0
    cursor = index
    last: ImageRecord | None = None
    while True:
        nxt = cursor + direction
        if not 0 <= nxt < len(sequence):
            break
        here = _image_record(provider, sequence[cursor], cache)
        there = _image_record(provider, sequence[nxt], cache)
        a = _record_point(here)
        b = _record_point(there)
        if a is not None and b is not None:
            traveled += _haversine_m(a, b)
        else:
            traveled += 1.0
        last = there
        cursor = nxt
        if traveled >= distance_m:
            break
    return last

def _sequence_direction(
    provider: StreetviewProvider,
    sequence: list[str],
    index: int,
    current: ImageRecord,
    cache: dict[str, ImageRecord],
    *,
    bearing: float | None,
    step_sign: int | None,
) -> int | None:
    if step_sign is not None:
        nxt = index + step_sign
        if 0 <= nxt < len(sequence):
            return step_sign
        return None
    wanted = bearing
    if wanted is None:
        wanted = current.compass_angle
    if wanted is None:
        if index + 1 < len(sequence):
            return 1
        if index - 1 >= 0:
            return -1
        return None
    best_sign: int | None = None
    best_diff = 90.0
    origin = _record_point(current)
    for sign in (1, -1):
        nxt = index + sign
        if not 0 <= nxt < len(sequence):
            continue
        neighbor = _image_record(provider, sequence[nxt], cache)
        dest = _record_point(neighbor)
        if origin is None or dest is None or dest == origin:
            continue
        diff = _angle_diff(_bearing_deg(origin, dest), wanted)
        if diff < best_diff:
            best_diff = diff
            best_sign = sign
    return best_sign

def _image_record(
    provider: StreetviewProvider,
    image_id: str,
    cache: dict[str, ImageRecord],
) -> ImageRecord:
    cached = cache.get(image_id)
    if cached is not None:
        return cached
    raw = provider.get_image(image_id)
    record = _normalize_image(raw, image_id=image_id)
    if record is None:
        raise EngineUnavailableError(f"无法解析街景影像: {image_id}")
    cache[image_id] = record
    return record

def _normalize_image(
    raw: dict[str, Any],
    *,
    image_id: str | None = None,
    nested: bool = False,
) -> ImageRecord | None:
    token = image_id or _optional_str(raw.get("id", raw.get("image_id")))
    if not token:
        return None
    lat, lon = _geometry_point(raw)
    captured_at, captured_date = _parse_captured_at(
        raw.get("captured_at", raw.get("captured_date"))
    )
    compass = _as_float(raw.get("computed_compass_angle", raw.get("compass_angle")))
    sequence = _optional_str(raw.get("sequence", raw.get("sequence_id")))
    thumb = _optional_str(raw.get("thumb_2048_url") or raw.get("thumb_1024_url") or raw.get("thumb_url"))
    is_pano = bool(raw.get("is_pano", False))
    neighbors: tuple[ImageRecord, ...] = ()
    history: tuple[ImageRecord, ...] = ()
    if not nested:
        neighbor_rows: list[ImageRecord] = []
        for item in raw.get("neighbors") or []:
            if isinstance(item, dict):
                parsed = _normalize_image(item, nested=True)
                if parsed is not None:
                    neighbor_rows.append(parsed)
        neighbors = tuple(neighbor_rows)
        history_rows: list[ImageRecord] = []
        for item in raw.get("history") or []:
            if isinstance(item, dict):
                parsed = _normalize_image(item, nested=True)
                if parsed is not None:
                    history_rows.append(parsed)
        history = tuple(history_rows)
    return ImageRecord(
        image_id=token,
        lat=lat,
        lon=lon,
        captured_at=captured_at,
        captured_date=captured_date,
        compass_angle=compass,
        sequence_id=sequence,
        is_pano=is_pano,
        thumb_url=thumb,
        neighbors=neighbors,
        history=history,
    )

def _geometry_point(raw: dict[str, Any]) -> tuple[float | None, float | None]:
    lat = _as_float(raw.get("lat", raw.get("latitude")))
    lon = _as_float(raw.get("lon", raw.get("lng", raw.get("longitude"))))
    if lat is not None and lon is not None:
        return lat, lon
    for key in ("computed_geometry", "geometry"):
        geom = raw.get(key)
        if not isinstance(geom, dict):
            continue
        coords = geom.get("coordinates")
        if isinstance(coords, (list, tuple)) and len(coords) >= 2:
            parsed_lon = _as_float(coords[0])
            parsed_lat = _as_float(coords[1])
            if parsed_lat is not None and parsed_lon is not None:
                return parsed_lat, parsed_lon
    return None, None

def _parse_captured_at(raw: Any) -> tuple[str | None, date | None]:
    if raw is None or raw == "":
        return None, None
    if isinstance(raw, datetime):
        moment = raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
        return moment.date().isoformat(), moment.date()
    if isinstance(raw, date):
        return raw.isoformat(), raw
    if isinstance(raw, bool):
        return None, None
    if isinstance(raw, (int, float)):
        millis = float(raw)
        seconds = millis / 1000.0 if millis > 10_000_000_000 else millis
        moment = datetime.fromtimestamp(seconds, tz=timezone.utc)
        return moment.date().isoformat(), moment.date()
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None, None
        if text.isdigit():
            if len(text) == 8:
                parsed = _parse_iso_date(f"{text[0:4]}-{text[4:6]}-{text[6:8]}")
                if parsed is not None:
                    return parsed.isoformat(), parsed
            return _parse_captured_at(int(text))
        month_window = _month_window(text)
        if month_window:
            return text, month_window.start
        iso = text.replace("Z", "+00:00")
        try:
            moment = datetime.fromisoformat(iso)
        except ValueError:
            parsed = _parse_iso_date(text[:10])
            if parsed is None:
                return None, None
            return parsed.isoformat(), parsed
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.date().isoformat(), moment.date()
    return None, None

def _record_point(record: ImageRecord) -> GeoPoint | None:
    if (record.lat is None or record.lon is None or not -90 <= record.lat <= 90
            or not -180 <= record.lon <= 180):
        return None
    return GeoPoint(lat=record.lat, lon=record.lon)

def _apply_record(
    session: StreetviewSession,
    record: ImageRecord | None,
) -> None:
    if record is None:
        _clear_image_evidence(session)
        return
    if _record_point(record) is None:
        raise EngineUnavailableError(f"候选影像 {record.image_id} 的拍摄位置未知。", "panorama_location_unknown")
    session.image_id = record.image_id
    session.sequence_id = record.sequence_id
    session.lat, session.lon = record.lat, record.lon
    session.captured_at = record.captured_at
    session.compass_angle = record.compass_angle
    session.is_pano = record.is_pano
    session.thumb_url = record.thumb_url
    session.coverage = True
    session.needs_metadata = False
    session.neighbors = list(record.neighbors)
    session.history = list(record.history)

def _clear_image_evidence(session: StreetviewSession) -> None:
    session.image_id = None
    session.sequence_id = None
    session.captured_at = None
    session.compass_angle = None
    session.is_pano = False
    session.thumb_url = None
    session.coverage = False
    session.needs_metadata = False
    session.neighbors = []
    session.history = []

def _new_session(
    ctx: RuntimeContext | None,
    *,
    provider_name: str,
    lat: float | None,
    lon: float | None,
    renders_perspective: bool = False,
) -> StreetviewSession:
    extras = _extras(ctx)
    extras[_SESSION_COUNTER_KEY] = int(extras.get(_SESSION_COUNTER_KEY) or 0) + 1
    session_id = f"sv_{int(extras[_SESSION_COUNTER_KEY]):04d}"
    return StreetviewSession(
        session_id=session_id,
        provider=provider_name,
        lat=lat,
        lon=lon,
        renders_perspective=renders_perspective,
    )

def _store_session(ctx: RuntimeContext | None, session: StreetviewSession) -> None:
    extras = _extras(ctx)
    sessions = extras.setdefault(_SESSIONS_KEY, {})
    if not isinstance(sessions, dict):
        sessions = {}
        extras[_SESSIONS_KEY] = sessions
    sessions[session.session_id] = session

def restore_runtime_context(result: dict[str, Any], ctx: RuntimeContext) -> None:
    """Rebuild a street-view session from its durable public result."""

    session_id = _optional_str(result.get("session"))
    if session_id is None:
        return
    viewpoint = result.get("viewpoint") if isinstance(result.get("viewpoint"), dict) else {}
    applied = result.get("applied") if isinstance(result.get("applied"), dict) else {}
    provider_name = str(applied.get("provider") or _PROVIDER_AUTO)
    image_id = _optional_str(viewpoint.get("image_id"))
    captured_at = _optional_str(viewpoint.get("captured_at"))
    if (provider_name == _PROVIDER_GOOGLE and captured_at and "captured_at_precision" not in viewpoint
            and re.fullmatch(r"\d{4}-\d{2}-01", captured_at)):
        # Older Google receipts represented a known month by appending "-01".
        captured_at = captured_at[:7]
    session = StreetviewSession(
        session_id=session_id,
        provider=provider_name,
        lat=_as_float(viewpoint.get("lat")),
        lon=_as_float(viewpoint.get("lon")),
        image_id=image_id,
        sequence_id=_optional_str(viewpoint.get("sequence_id")),
        captured_at=captured_at,
        compass_angle=_as_float(viewpoint.get("compass_angle")),
        is_pano=bool(viewpoint.get("is_pano", False)),
        coverage=bool(result.get("coverage", False)),
        renders_perspective=provider_name in {_PROVIDER_BAIDU, _PROVIDER_GOOGLE},
        needs_metadata=provider_name in {_PROVIDER_GOOGLE, _PROVIDER_BAIDU} and image_id is not None,
    )
    _store_session(ctx, session)
    suffix = session_id.rsplit("_", 1)[-1]
    if suffix.isdigit():
        ctx.extras[_SESSION_COUNTER_KEY] = max(
            int(ctx.extras.get(_SESSION_COUNTER_KEY) or 0),
            int(suffix),
        )

def _load_session(
    inputs: dict[str, Any],
    ctx: RuntimeContext | None,
    *,
    required: bool,
) -> StreetviewSession:
    token = _resolve_session_id(inputs.get("session"), ctx)
    if not token:
        if required:
            raise StreetviewInputError("缺少必填输入 session；没有会话时先执行 open", "missing_input")
        raise StreetviewInputError("缺少 session 或 area", "missing_input")
    extras = _extras(ctx)
    sessions = extras.get(_SESSIONS_KEY)
    if isinstance(sessions, dict):
        found = sessions.get(token)
        if isinstance(found, StreetviewSession):
            return found
    raise StreetviewInputError("找不到街景会话，请先 open", "missing_input")

def _resolve_session_id(raw: Any, ctx: RuntimeContext | None) -> str | None:
    if raw is None or raw == "" or raw == "$active_session":
        if ctx is not None and ctx.active_session:
            return str(ctx.active_session).strip() or None
        return None
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None

@dataclass(frozen=True)
class _SearchLocation:
    bbox: BBox
    center: GeoPoint
    radius_m: int
    area: ParsedArea
    geocode_applied: dict[str, Any] = field(default_factory=dict)

def _resolve_session_or_location(
    inputs: dict[str, Any],
    ctx: RuntimeContext | None,
    purpose: str,
    diagnostics: dict[str, Any],
) -> tuple[StreetviewSession, _SearchLocation]:
    has_area = _has_location_input(inputs)
    raw_session = inputs.get("session")
    session_token = None if has_area and raw_session in (None, "") else _resolve_session_id(raw_session, ctx)
    if not session_token and not has_area:
        raise StreetviewInputError("需要 session 或 area", "missing_input")
    session: StreetviewSession | None = None
    if session_token:
        try:
            session = _load_session(inputs, ctx, required=False)
        except StreetviewInputError:
            if not has_area:
                raise
    if session is not None and session.lat is not None and session.lon is not None:
        center = GeoPoint(lat=session.lat, lon=session.lon)
        radius = _search_radius()
        bbox = _bbox_from_center(center, radius)
        location = _SearchLocation(
            bbox=bbox,
            center=center,
            radius_m=radius,
            area=ParsedArea(center=center, radius_m=radius, applied={"lat": center.lat, "lon": center.lon}),
        )
        return session, location
    location = _resolve_search_location(
        inputs, ctx, require_geometry=True, geocode_place_names=True, purpose=purpose, diagnostics=diagnostics,
    )
    if session is None:
        session = _new_session(
            ctx,
            provider_name=_PROVIDER_AUTO,
            lat=location.center.lat,
            lon=location.center.lon,
        )
    return session, location

def _has_location_input(inputs: dict[str, Any]) -> bool:
    return inputs.get("area") not in (None, "")

def _resolve_search_location(
    inputs: dict[str, Any],
    ctx: RuntimeContext | None,
    *,
    require_geometry: bool,
    geocode_place_names: bool = False,
    purpose: str = "",
    diagnostics: dict[str, Any] | None = None,
) -> _SearchLocation:
    point = _parse_coordinates(inputs.get("coordinates"))
    raw_area = inputs.get("area")
    if point is not None and raw_area in (None, ""):
        area = ParsedArea()
    else:
        area = _parse_area(_resolve_area(raw_area, ctx))
    center = point or area.center
    bbox = area.bbox
    radius = area.radius_m if area.radius_m is not None else _search_radius()
    geocode_applied: dict[str, Any] = {}
    if bbox is None and area.polygon is not None:
        bbox = _bbox_from_polygon(area.polygon)
        if center is None:
            center = GeoPoint(
                lat=(bbox.south + bbox.north) / 2.0,
                lon=(bbox.west + bbox.east) / 2.0,
            )
    if center is None and bbox is None and area.text and geocode_place_names:
        _load_dotenv()
        center, geocode_applied = _geocode_place_name(
            area.text,
            ctx=ctx,
            purpose=purpose,
            country_code=inputs.get("country_code"),
            diagnostics=diagnostics if diagnostics is not None else {},
        )
    if center is not None and bbox is None:
        bbox = _bbox_from_center(center, radius)
    if bbox is not None and center is None:
        center = GeoPoint(
            lat=(bbox.south + bbox.north) / 2.0,
            lon=(bbox.west + bbox.east) / 2.0,
        )
    if bbox is None or center is None:
        if require_geometry:
            if area.text:
                raise StreetviewInputError(
                    "需要 bbox、中心点加半径或可解析地名",
                    "missing_input",
                )
            raise StreetviewInputError("缺少必填输入 area 或 coordinates", "missing_input")
        raise StreetviewInputError("无法解析查询位置", "invalid_area")
    if area.bbox is not None or area.polygon is not None:
        radius = _bbox_radius(bbox, center)
    return _SearchLocation(
        bbox=bbox,
        center=center,
        radius_m=radius,
        area=area,
        geocode_applied=geocode_applied,
    )


def _place_labels(row: dict[str, Any], *, provider: str, name: str | None = None) -> dict[str, str]:
    fields = {
        "provider": provider,
        "name": name or row.get("name") or row.get("display_name"),
        "formatted_address": row.get("formatted_address") or row.get("address"),
        "match_level": row.get("match_level") or row.get("type"),
    }
    return {key: value for key, value in fields.items() if isinstance(value, str) and value}


def _geocode_place_name(
    query: str, *, ctx: RuntimeContext | None, purpose: str, country_code: str | None,
    diagnostics: dict[str, Any],
) -> tuple[GeoPoint, dict[str, Any]]:
    from tool.geocode._mainland_text import has_mainland_locality
    from tool.geocode.geocode import execute as geocode
    from tool.poi_search.poi_search import execute as poi_search
    from tool.streetview_query._place_match import matched_place_label, select_place
    from tool.streetview_query._place_poi import resolve_scoped_poi

    mainland = country_code == "CN" if country_code else has_mainland_locality(query)
    inputs = {"query": query, **({"country_code": country_code} if country_code else {})}
    attempts: list[dict[str, Any]] = []
    diagnostics.update(stage="place_resolution", attempts=attempts)
    technical_errors: list[tuple[str, str, dict[str, Any]]] = []
    lookup_errors: dict[str, str] = {}
    no_match_codes = {"no_result", "insufficient_match", "ambiguous_place"}
    primary_answered = False
    control = current_call.get()
    if control:
        control.provider_stage = "place_resolution"
    for source in ("geocode", "poi", "overpass", "google"):
        if control and (stop := control.stop_reason()):
            raise EngineUnavailableError(*stop)
        if source == "geocode":
            obs = geocode(purpose=purpose or "解析街景地名", inputs=inputs, ctx=ctx)
        elif source == "poi":
            if not mainland:
                continue
            obs = poi_search(purpose=purpose or "查找街景地标", inputs={**inputs, "provider": "amap"}, ctx=ctx)
        elif source == "overpass":
            if mainland or not primary_answered:
                continue
            obs = resolve_scoped_poi(query, country_code=country_code, ctx=ctx, purpose=purpose)
        else:
            if mainland or not os.environ.get("GOOGLE_PLACES_API_KEY", "").strip():
                continue
            obs = _google_place_candidates(query, country_code)

        result = obs.result or {}
        applied = result.get("applied") or {}
        diag = obs.diagnostics or {}
        provider = diag.get("provider") or result.get("provider") or applied.get("provider") or source
        if control and (stop := control.stop_reason()):
            diagnostics["provider"] = provider
            raise EngineUnavailableError(*stop)
        if source == "overpass" and not obs.ok and obs.error_code == "missing_area":
            continue
        if source == "geocode":
            primary_answered = bool(obs.ok or obs.error_code in no_match_codes)
        row = None
        reason = obs.error_code or "engine_unavailable"
        rows = result.get("results") or result.get("candidates") or []
        if obs.ok and not isinstance(rows, list):
            rows = []
            reason = "provider_error"
        elif obs.ok:
            if source == "overpass":
                # The bounded POI lookup already checked the exact name, aliases and scope.
                row = rows[0] if len(rows) == 1 else None
                reason = "ambiguous_place" if len(rows) > 1 else "no_result"
            else:
                row, reason = select_place(query, rows)
        point = _point_from_mapping(row) if isinstance(row, dict) else None
        if row is not None and point is None:
            reason = "insufficient_match"
        if point is not None:
            role = "geocode" if source == "geocode" else "poi"
            details = {f"{role}_query": query, f"{role}_provider": provider,
                       "place_match": _place_labels(row, provider=provider, name=matched_place_label(query, row))}
            if source == "overpass":
                details["place_scope"] = applied
            if lookup_errors:
                details["place_lookup_errors"] = lookup_errors
            diagnostics.pop("place_candidates", None)
            if control:
                control.provider_stage = None
            return point, details
        if obs.ok and rows and "place_candidates" not in diagnostics:
            diagnostics["place_candidates"] = [
                _place_labels(candidate, provider=provider) for candidate in rows[:3] if isinstance(candidate, dict)
            ]
        diagnostic = {k: diag[k] for k in ("http_status", "provider_code", "retry_count") if k in diag}
        attempts.append({"provider": provider, "stage": diag.get("stage") or "place_resolution",
                         "error_code": reason, **diagnostic})
        if reason == "ambiguous_place":
            diagnostics["provider"] = provider
            raise StreetviewInputError(f"有多个同名地点：{query}。请补充城市、行政区或使用已核实的坐标。", reason)
        if reason == "cancelled":
            diagnostics["provider"] = provider
            raise EngineUnavailableError(obs.error or "地点查询已取消", reason)
        if reason not in no_match_codes:
            technical_errors.append((reason, obs.error or "地点查询服务失败", {"provider": provider, **diagnostic}))
            lookup_errors[source] = reason

    if technical_errors:
        code, message, last = next((e for e in technical_errors if e[0] not in {"provider_unavailable", "engine_unavailable"}),
                                   technical_errors[0])
        diagnostics.update(last)
        raise EngineUnavailableError(message, code)
    reason = "insufficient_match" if any(a["error_code"] == "insufficient_match" for a in attempts) else "no_result"
    diagnostics["provider"] = next((a["provider"] for a in attempts if a["error_code"] == reason), "geocode")
    detail = "候选与所给地名或行政区不匹配" if reason == "insufficient_match" else "没有查到匹配地点"
    raise StreetviewInputError(
        f"{detail}：{query}。请核对地名和所属城市；只保留有依据的行政区后重查，或使用已核实的坐标。", reason
    )


def _google_place_candidates(query: str, country_code: str | None) -> Observation:
    """Optional last source for overseas names on hosts with a configured Places key."""
    from tool.poi_search._amap import EngineUnavailableError as TransportError, _http_json as places_http_json

    diag = {"provider": "google", "stage": "place_resolution"}
    if not _allow_real_api():
        return Observation(ok=False, error="禁止调用真实 Google Places", error_code="engine_unavailable", diagnostics=diag)
    body = {"textQuery": query, "pageSize": 5}
    if country_code:
        body["regionCode"] = country_code
    try:
        payload, _ = places_http_json(
            "https://places.googleapis.com/v1/places:searchText",
            headers={"Content-Type": "application/json", "X-Goog-Api-Key": os.environ.get("GOOGLE_PLACES_API_KEY", ""),
                     "X-Goog-FieldMask": "places.displayName,places.formattedAddress,places.primaryType,places.location,places.addressComponents"},
            timeout_sec=30, provider="google", body=body,
        )
    except TransportError as exc:
        return Observation(ok=False, error=str(exc), error_code=exc.error_code, diagnostics={**exc.diagnostics, **diag})
    places = payload.get("places", [])
    if not isinstance(places, list):
        return Observation(ok=False, error="Google Places 地点列表格式无效", error_code="provider_error", diagnostics=diag)
    rows = []
    for place in places:
        if not isinstance(place, dict):
            continue
        country = next((c.get("shortText") for c in place.get("addressComponents") or []
                        if isinstance(c, dict) and "country" in (c.get("types") or [])), None)
        if country_code and country != country_code:
            continue
        name = place.get("displayName") or {}
        rows.append({"name": name.get("text") if isinstance(name, dict) else None,
                     "formatted_address": place.get("formattedAddress"), "match_level": place.get("primaryType"),
                     "country_code": country, "location": place.get("location")})
    return Observation(ok=True, result={"results": rows}, diagnostics=diag)


def _point_from_mapping(item: dict[str, Any]) -> GeoPoint | None:
    lat = _as_float(item.get("latitude", item.get("lat")))
    lon = _as_float(item.get("longitude", item.get("lon", item.get("lng"))))
    if lat is None or lon is None:
        location = item.get("location")
        if isinstance(location, dict):
            lat = _as_float(location.get("latitude", location.get("lat")))
            lon = _as_float(location.get("longitude", location.get("lon", location.get("lng"))))
        elif isinstance(location, str):
            lat, lon = _lat_lon_from_text(location)
    if lat is None or lon is None:
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return GeoPoint(lat=lat, lon=lon)


def _lat_lon_from_text(text: str) -> tuple[float | None, float | None]:
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if len(parts) != 2:
        return None, None
    first = _as_float(parts[0])
    second = _as_float(parts[1])
    if first is None or second is None:
        return None, None
    if abs(first) <= 90.0 and abs(second) > 90.0:
        return first, second
    return second, first

def _resolve_area(raw: Any, ctx: RuntimeContext | None) -> Any:
    if raw is None or raw == "" or raw == "$active_area":
        return ctx.active_area if ctx is not None else None
    return raw

def _parse_area(raw: Any) -> ParsedArea:
    if raw is None or raw == "":
        return ParsedArea()
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return ParsedArea()
        point = _parse_coordinate_text(text)
        if point is not None:
            return ParsedArea(
                center=point,
                applied={"lat": point.lat, "lon": point.lon},
            )
        return ParsedArea(text=text, applied=text)
    if isinstance(raw, (list, tuple)):
        polygon = _polygon_from_points(raw)
        if polygon is not None:
            return ParsedArea(polygon=polygon, applied=_polygon_applied(polygon))
        if len(raw) == 4:
            bbox = _bbox_from_values(list(raw))
            if bbox is not None:
                return ParsedArea(bbox=bbox, applied=_bbox_applied(bbox))
        if len(raw) == 2:
            point = _parse_lonlat_pair(raw[0], raw[1])
            if point is not None:
                return ParsedArea(
                    center=point,
                    applied={"lat": point.lat, "lon": point.lon},
                )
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
            radius: int | None = None
            if radius_raw is not None and radius_raw != "":
                parsed = _as_float(radius_raw)
                if parsed is None or parsed < 0:
                    raise StreetviewInputError("radius_m 必须是非负数", "invalid_area")
                radius = int(round(parsed))
            applied: dict[str, Any] = {"lat": center.lat, "lon": center.lon}
            if radius is not None:
                applied["radius_m"] = radius
            return ParsedArea(center=center, radius_m=radius, applied=applied)
        text = _optional_str(raw.get("city", raw.get("text", raw.get("name", raw.get("area")))))
        if text:
            return ParsedArea(text=text, applied=text)
        return ParsedArea(unsupported=raw)
    return ParsedArea(unsupported=raw)

def _parse_coordinates(raw: Any) -> GeoPoint | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, str):
        return _parse_coordinate_text(raw)
    if isinstance(raw, dict):
        return _center_from_mapping(raw)
    if isinstance(raw, (list, tuple)):
        if len(raw) == 2:
            return _parse_lonlat_pair(raw[0], raw[1])
        if len(raw) == 4:
            bbox = _bbox_from_values(list(raw))
            if bbox is not None:
                return GeoPoint(
                    lat=(bbox.south + bbox.north) / 2.0,
                    lon=(bbox.west + bbox.east) / 2.0,
                )
        raise StreetviewInputError("coordinates 必须是两点坐标", "invalid_coordinates")
    raise StreetviewInputError("coordinates 必须是数组或 lon/lat 对象", "invalid_coordinates")

def _parse_coordinate_text(text: str) -> GeoPoint | None:
    parts = [part for part in _COORD_SPLIT_RE.split(text.strip()) if part]
    if len(parts) != 2:
        return None
    return _parse_lonlat_pair(parts[0], parts[1])

def _parse_lonlat_pair(first_raw: Any, second_raw: Any) -> GeoPoint | None:
    first = _as_float(first_raw)
    second = _as_float(second_raw)
    if first is None or second is None:
        return None
    if abs(first) > 90.0 and abs(second) <= 90.0:
        lon, lat = first, second
    elif abs(second) > 90.0 and abs(first) <= 90.0:
        lat, lon = first, second
    else:
        lon, lat = first, second
    if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
        return None
    return GeoPoint(lat=lat, lon=lon)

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
    return GeoPoint(lat=lat, lon=lon)

def _bbox_from_mapping(raw: dict[str, Any]) -> BBox | None:
    bbox = raw.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return _bbox_from_values(list(bbox))
    west = _as_float(raw.get("west", raw.get("min_lon")))
    south = _as_float(raw.get("south", raw.get("min_lat")))
    east = _as_float(raw.get("east", raw.get("max_lon")))
    north = _as_float(raw.get("north", raw.get("max_lat")))
    if None in (west, south, east, north):
        return None
    return _validated_bbox(west, south, east, north)

def _bbox_from_values(values: list[Any]) -> BBox | None:
    nums = [_as_float(item) for item in values]
    if any(item is None for item in nums):
        return None
    first, second, third, fourth = nums[0], nums[1], nums[2], nums[3]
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

def _bbox_from_polygon(points: tuple[tuple[float, float], ...]) -> BBox:
    lons = [point[0] for point in points]
    lats = [point[1] for point in points]
    return BBox(west=min(lons), south=min(lats), east=max(lons), north=max(lats))

def _coord_param(value: float) -> str:
    return format(value, ".7f").rstrip("0").rstrip(".")


def _bbox_radius(bbox: BBox, center: GeoPoint) -> int:
    return max(1, math.ceil(max(
        _haversine_m(center, GeoPoint(lat, lon))
        for lat in (bbox.south, bbox.north) for lon in (bbox.west, bbox.east)
    )))


def _bbox_from_center(center: GeoPoint, radius_m: int) -> BBox:
    lat_delta = radius_m / _METERS_PER_DEG_LAT
    cos_lat = math.cos(math.radians(center.lat))
    lon_delta = radius_m / (_METERS_PER_DEG_LAT * max(abs(cos_lat), 1e-6))
    return BBox(
        west=max(-180.0, center.lon - lon_delta),
        south=max(-90.0, center.lat - lat_delta),
        east=min(180.0, center.lon + lon_delta),
        north=min(90.0, center.lat + lat_delta),
    )

def _bbox_applied(bbox: BBox) -> dict[str, float | str]:
    return {
        "west": bbox.west,
        "south": bbox.south,
        "east": bbox.east,
        "north": bbox.north,
        "crs": _CRS_WGS84,
    }

def _polygon_applied(points: tuple[tuple[float, float], ...]) -> list[list[float]]:
    return [[lon, lat] for lon, lat in points]

def _parse_time_spec(raw: Any) -> TimeSpec:
    if isinstance(raw, str):
        text = raw.strip()
        lowered = text.lower()
        if lowered in _EARLIEST_ALIASES or text in _EARLIEST_ALIASES:
            return TimeSpec(earliest=True, applied=text)
        if lowered in _LATEST_ALIASES or text in _LATEST_ALIASES:
            return TimeSpec(latest=True, applied=text)
    window, unsupported = _parse_time_window(raw)
    if window is not None:
        return TimeSpec(window=window, applied=_window_applied(window, raw))
    raise StreetviewInputError("time_range 无法解析为年份、日期或 earliest/latest", "invalid_time_range")

def _window_applied(window: TimeWindow, raw: Any) -> Any:
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return {"start": window.start.isoformat(), "end": window.end.isoformat()}

def _parse_time_window(raw: Any) -> tuple[TimeWindow | None, Any | None]:
    if raw is None or raw == "":
        return None, None
    if isinstance(raw, bool):
        return None, raw
    if isinstance(raw, int) and _YEAR_MIN <= raw <= _YEAR_MAX:
        return TimeWindow(date(raw, 1, 1), date(raw, 12, 31)), None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None, None
        month_window = _month_window(text)
        if month_window:
            return month_window, None
        year = _YEAR_RE.fullmatch(text)
        if year:
            value = int(year.group(1))
            if _YEAR_MIN <= value <= _YEAR_MAX:
                return TimeWindow(date(value, 1, 1), date(value, 12, 31)), None
        year_range = _YEAR_RANGE_RE.fullmatch(text)
        if year_range:
            start, end = int(year_range.group(1)), int(year_range.group(2))
            if _YEAR_MIN <= start <= _YEAR_MAX and _YEAR_MIN <= end <= _YEAR_MAX:
                lo, hi = (start, end) if start <= end else (end, start)
                return TimeWindow(date(lo, 1, 1), date(hi, 12, 31)), None
        day = _DATE_RE.fullmatch(text)
        if day:
            parsed = _parse_iso_date(day.group(1))
            if parsed is not None:
                return TimeWindow(parsed, parsed), None
        date_range = _DATE_RANGE_RE.fullmatch(re.sub(r"\s+", "", text))
        if date_range:
            start_d = _parse_iso_date(date_range.group(1))
            end_d = _parse_iso_date(date_range.group(2))
            if start_d is not None and end_d is not None:
                lo, hi = (start_d, end_d) if start_d <= end_d else (end_d, start_d)
                return TimeWindow(lo, hi), None
        return None, raw
    if isinstance(raw, dict):
        start = _bound_to_date(raw.get("start") or raw.get("from") or raw.get("begin"), start=True)
        end = _bound_to_date(raw.get("end") or raw.get("to"), start=False)
        if start is not None and end is not None:
            lo, hi = (start, end) if start <= end else (end, start)
            return TimeWindow(lo, hi), None
        return None, raw
    return None, raw

def _bound_to_date(raw: Any, *, start: bool) -> date | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int) and _YEAR_MIN <= raw <= _YEAR_MAX:
        return date(raw, 1, 1) if start else date(raw, 12, 31)
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    month_window = _month_window(text)
    if month_window:
        return month_window.start if start else month_window.end
    if _YEAR_RE.fullmatch(text):
        value = int(text)
        if _YEAR_MIN <= value <= _YEAR_MAX:
            return date(value, 1, 1) if start else date(value, 12, 31)
    return _parse_iso_date(text)

def _month_window(text: str) -> TimeWindow | None:
    if not re.fullmatch(r"\d{4}-\d{2}", text):
        return None
    first = _parse_iso_date(text + "-01")
    if first is None or not _YEAR_MIN <= first.year <= _YEAR_MAX:
        return None
    return TimeWindow(first, first.replace(day=monthrange(first.year, first.month)[1]))

def _parse_iso_date(text: str) -> date | None:
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None

def _parse_direction(raw: Any) -> tuple[float | None, int | None]:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw) % 360.0, None
    if not isinstance(raw, str) or not raw.strip():
        raise StreetviewInputError("direction 必须是方位、沿道路方向或度数", "invalid_direction")
    text = raw.strip()
    lowered = text.lower()
    if lowered in _FORWARD_ALIASES or text in _FORWARD_ALIASES:
        return None, 1
    if lowered in _BACK_ALIASES or text in _BACK_ALIASES:
        return None, -1
    if lowered in _BEARING_ALIASES:
        return _BEARING_ALIASES[lowered], None
    if text in _BEARING_ALIASES:
        return _BEARING_ALIASES[text], None
    bearing = _as_float(text)
    if bearing is not None:
        return bearing % 360.0, None
    raise StreetviewInputError("direction 必须是方位、沿道路方向或度数", "invalid_direction")

def _parse_distance_m(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    value = _as_float(raw)
    if value is None or value < 0:
        raise StreetviewInputError("distance_m 必须是非负数", "invalid_distance")
    return value

def _parse_angle(raw: Any, name: str, minimum: float, maximum: float) -> float | None:
    if raw is None or raw == "":
        return None
    value = _as_float(raw)
    if value is None:
        raise StreetviewInputError(f"{name} 必须是数字", f"invalid_{name}")
    if value < minimum or value > maximum:
        raise StreetviewInputError(
            f"{name} 必须在 {minimum} 到 {maximum} 之间",
            f"invalid_{name}",
        )
    return value

def _reject_unsupported_provider(raw: Any) -> None:
    if raw is None or raw == "":
        return
    if not isinstance(raw, str):
        raise StreetviewInputError("provider 必须是字符串", "invalid_provider")
    name = raw.strip().lower()
    if name in _MAPILLARY_ALIASES or name in _BAIDU_ALIASES or name in _GOOGLE_ALIASES or name in _AUTO_ALIASES:
        return
    raise EngineUnavailableError(f"未知 streetview provider: {raw}")


def _canonical_provider_name(raw: str) -> str:
    name = raw.strip().lower()
    if name in _MAPILLARY_ALIASES:
        return _PROVIDER_MAPILLARY
    if name in _BAIDU_ALIASES:
        return _PROVIDER_BAIDU
    if name in _GOOGLE_ALIASES:
        return _PROVIDER_GOOGLE
    if name in _AUTO_ALIASES:
        return _PROVIDER_AUTO
    return name


def _provider_renders_perspective(provider: StreetviewProvider) -> bool:
    return bool(getattr(provider, "renders_perspective", False))


def _resolve_provider(
    ctx: RuntimeContext | None,
    *,
    requested: Any = None,
    location: _SearchLocation | None = None,
    session: StreetviewSession | None = None,
) -> StreetviewProvider:
    extras = _extras(ctx)
    injected = extras.get("streetview_query_provider")
    if injected is not None:
        if not isinstance(injected, StreetviewProvider):
            raise EngineUnavailableError(
                "streetview_query_provider 必须提供 search_images/get_image/list_sequence/fetch_image_bytes",
            )
        return injected
    _load_dotenv()
    if isinstance(requested, str) and requested.strip():
        name = _canonical_provider_name(requested)
    elif session is not None and session.provider in {_PROVIDER_BAIDU, _PROVIDER_GOOGLE, _PROVIDER_MAPILLARY}:
        name = session.provider
    else:
        name = _canonical_provider_name(_env_value("STREETVIEW_PROVIDER", _PROVIDER_AUTO))
    if name == _PROVIDER_AUTO:
        if session is not None and session.provider in {_PROVIDER_BAIDU, _PROVIDER_GOOGLE, _PROVIDER_MAPILLARY}:
            name = session.provider
        elif location is not None and is_mainland_china(location.center.lon, location.center.lat):
            name = _PROVIDER_BAIDU
        else:
            name = _PROVIDER_GOOGLE
    if not _allow_real_api():
        known = name in {_PROVIDER_BAIDU, _PROVIDER_GOOGLE, _PROVIDER_MAPILLARY}
        raise EngineUnavailableError("ALLOW_REAL_TOOL_API=false，禁止调用真实街景 API",
                                     diagnostics={"stage": "configuration", **({"provider": name} if known else {})})
    if name == _PROVIDER_MAPILLARY:
        token = _mapillary_token()
        if not token:
            raise EngineUnavailableError("未配置 MAPILLARY_ACCESS_TOKEN 或 MAPILLARY_TOKEN",
                                         diagnostics={"provider": name, "stage": "configuration"})
        return MapillaryStreetviewProvider(
            access_token=token,
            endpoint=_env_value("MAPILLARY_ENDPOINT", _DEFAULT_ENDPOINT),
            timeout_sec=_env_timeout("MAPILLARY_TIMEOUT_SEC"),
            user_agent=_env_value("MAPILLARY_USER_AGENT", _DEFAULT_UA),
        )
    timeout_sec = _env_timeout("STREETVIEW_TIMEOUT_SEC")
    user_agent = _env_value("STREETVIEW_USER_AGENT", _BROWSER_UA)
    if name == _PROVIDER_BAIDU:
        from tool.streetview_query._baidu import BaiduPanoramaProvider

        return BaiduPanoramaProvider(
            endpoint=_env_value("STREETVIEW_BAIDU_ENDPOINT", "https://mapsv0.bdimg.com/"),
            timeout_sec=timeout_sec,
            user_agent=user_agent,
        )
    if name == _PROVIDER_GOOGLE:
        from tool.streetview_query._google import GoogleStreetviewProvider

        settings = {
            "meta_endpoint": _env_value(
                "STREETVIEW_GOOGLE_META_ENDPOINT",
                "https://maps.googleapis.com/$rpc/google.internal.maps.mapsjs.v1.MapsJsInternalService/SingleImageSearch",
            ),
            "thumb_endpoint": _env_value(
                "STREETVIEW_GOOGLE_THUMB_ENDPOINT",
                "https://streetviewpixels-pa.googleapis.com/v1/thumbnail",
            ),
            "timeout_sec": timeout_sec,
            "user_agent": user_agent,
        }
        cached = extras.get("_streetview_google_provider")
        if cached is not None and cached[0] == settings:
            return cached[1]
        provider = GoogleStreetviewProvider(**settings)
        if ctx is not None:
            extras["_streetview_google_provider"] = (settings, provider)
        return provider
    raise EngineUnavailableError(f"未知 STREETVIEW_PROVIDER: {name}")

def _mapillary_token() -> str:
    return (
        os.environ.get("MAPILLARY_ACCESS_TOKEN", "").strip()
        or os.environ.get("MAPILLARY_TOKEN", "").strip()
    )

def _search_radius() -> int:
    parsed = _as_int(
        os.environ.get("STREETVIEW_SEARCH_RADIUS_M", "").strip()
        or os.environ.get("MAPILLARY_SEARCH_RADIUS_M", "").strip()
    )
    if parsed is None:
        return _DEFAULT_SEARCH_RADIUS_M
    return max(_SEARCH_RADIUS_MIN, min(_SEARCH_RADIUS_MAX, parsed))

def _image_limit() -> int:
    parsed = _as_int(os.environ.get("MAPILLARY_IMAGE_LIMIT", "").strip())
    if parsed is None:
        return _DEFAULT_IMAGE_LIMIT
    return max(_LIMIT_MIN, min(_LIMIT_MAX, parsed))

def _provider_name(provider: StreetviewProvider) -> str:
    return str(getattr(provider, "name", "injected"))

def _env_value(name: str, default: str) -> str:
    raw = os.environ.get(name, "").strip()
    return raw or default

def _env_timeout(name: str) -> float:
    return _parse_timeout(os.environ.get(name, "").strip(), _DEFAULT_TIMEOUT_SEC)

def _parse_timeout(raw: str, default: float) -> float:
    if raw:
        try:
            value = float(raw)
        except ValueError:
            value = 0.0
        if value > 0:
            return value
    return default

def _extras(ctx: RuntimeContext | None) -> dict[str, Any]:
    if ctx is None:
        return {}
    return ctx.extras

def _haversine_m(a: GeoPoint, b: GeoPoint) -> float:
    lat1, lat2 = math.radians(a.lat), math.radians(b.lat)
    dlat = lat2 - lat1
    dlon = math.radians(b.lon - a.lon)
    chord = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(chord)))

def _bearing_deg(a: GeoPoint, b: GeoPoint) -> float:
    lat1, lat2 = math.radians(a.lat), math.radians(b.lat)
    dlon = math.radians(b.lon - a.lon)
    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0

def _angle_diff(a: float, b: float) -> float:
    delta = abs(a - b) % 360.0
    return min(delta, 360.0 - delta)

def _project_pano(
    image: Image.Image,
    *,
    heading: float,
    pitch: float,
    fov: float,
    width: int = _DEFAULT_CAPTURE_WIDTH,
    height: int = _DEFAULT_CAPTURE_HEIGHT,
) -> Image.Image:
    src = image.convert("RGB")
    src_w, src_h = src.size
    pixels = src.load()
    out = Image.new("RGB", (width, height))
    out_px = out.load()
    if pixels is None or out_px is None:
        return src.resize((width, height))
    heading_rad = math.radians(heading)
    pitch_rad = math.radians(pitch)
    fov_rad = math.radians(max(1.0, min(179.0, fov)))
    focal = 0.5 * width / math.tan(0.5 * fov_rad)
    sin_h, cos_h = math.sin(heading_rad), math.cos(heading_rad)
    sin_p, cos_p = math.sin(pitch_rad), math.cos(pitch_rad)
    for y in range(height):
        for x in range(width):
            vx = (x + 0.5) - width / 2.0
            vy = -((y + 0.5) - height / 2.0)
            vz = focal
            length = math.sqrt(vx * vx + vy * vy + vz * vz)
            vx, vy, vz = vx / length, vy / length, vz / length
            vy2 = vy * cos_p + vz * sin_p
            vz2 = -vy * sin_p + vz * cos_p
            vx3 = vx * cos_h + vz2 * sin_h
            vz3 = -vx * sin_h + vz2 * cos_h
            lon = math.atan2(vx3, vz3)
            lat = math.asin(max(-1.0, min(1.0, vy2)))
            u = int((lon / (2.0 * math.pi) + 0.5) * src_w) % src_w
            v = min(max(int((0.5 - lat / math.pi) * src_h), 0), src_h - 1)
            out_px[x, y] = pixels[u, v]
    return out

def _http_json(
    url: str,
    *,
    headers: dict[str, str],
    timeout_sec: float,
    error_prefix: str,
) -> Any:
    raw = _http_bytes(url, headers=headers, timeout_sec=timeout_sec, error_prefix=error_prefix)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise EngineUnavailableError(f"{error_prefix} 回执不是 JSON") from exc
    if isinstance(payload, dict) and payload.get("error"):
        problem = payload["error"]
        code = problem.get("code") if isinstance(problem, dict) else None
        raise EngineUnavailableError(
            f"{error_prefix} 返回服务错误", "provider_error",
            diagnostics={"provider_code": str(code)} if type(code) is int else None,
        )
    return payload

_HTTP_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_HTTP_RETRY_DELAY_SEC = 0.2
_HTTP_IO_TIMEOUT_SEC = 15.0


def _read_http_body(response: Any, remaining: Callable[[], float], error_prefix: str) -> bytes:
    # HTTPResponse.length accounts for chunked transfer encoding and no-body status codes.
    expected = getattr(response, "length", None)
    body = bytearray()
    while True:
        timeout = min(_HTTP_IO_TIMEOUT_SEC, remaining())
        if (expected is not None and expected > _HTTP_MAX_RESPONSE_BYTES) or len(body) > _HTTP_MAX_RESPONSE_BYTES:
            raise EngineUnavailableError(f"{error_prefix} 回执过大", "response_too_large")
        # urllib has no public per-read timeout setter. Tighten the existing
        # HTTP(S) socket's timeout as the common request deadline approaches.
        raw = getattr(getattr(response, "fp", None), "raw", None)
        sock = getattr(raw, "_sock", None)
        if sock is not None:
            sock.settimeout(timeout)
        chunk = response.read1(min(64 * 1024, _HTTP_MAX_RESPONSE_BYTES + 1 - len(body)))
        if not chunk:
            remaining()
            if expected is not None and len(body) < expected:
                raise IncompleteRead(b"", expected - len(body))
            return bytes(body)
        body.extend(chunk)


def _http_bytes(
    url: str,
    *,
    headers: dict[str, str],
    timeout_sec: float,
    error_prefix: str,
    data: bytes | None = None,
) -> bytes:
    if not url:
        raise EngineUnavailableError(f"{error_prefix} 缺少 URL")
    request = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    for key, value in headers.items():
        request.add_header(key, value)
    control = current_call.get()
    deadline = time.monotonic() + min(timeout_sec, 2 * _HTTP_IO_TIMEOUT_SEC)
    if control and control.deadline is not None:
        deadline = min(deadline, control.deadline)

    def remaining() -> float:
        stop = control.stop_reason() if control else None
        seconds = deadline - time.monotonic()
        if stop or seconds <= 0:
            reason, code = stop or ("请求总时间预算已耗尽", "timeout")
            raise EngineUnavailableError(f"{error_prefix}：{reason}", code, diagnostics={
                "retry_count": attempt, "transport_stage": stage,
            })
        return seconds

    previous_error = None
    for attempt in range(2):
        stage = "before_response_headers"
        try:
            timeout = min(remaining(), _HTTP_IO_TIMEOUT_SEC)
            if control and previous_error is not None:
                control.record_retry(previous_error)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                stage = "response_body"
                return _read_http_body(response, remaining, error_prefix)
        except urllib.error.HTTPError as exc:
            exc.close()
            if attempt or exc.code not in {502, 503, 504}:
                code = {401: "authentication_failed", 403: "permission_denied", 429: "rate_limited"}.get(
                    exc.code, "provider_error")
                raise EngineUnavailableError(f"{error_prefix} HTTP {exc.code}", code,
                                             diagnostics={"http_status": exc.code, "retry_count": attempt}) from exc
            previous_error = {"http_status": exc.code, "transport_stage": "response",
                              "endpoint_host": urllib.parse.urlsplit(url).hostname, "retry_count": attempt}
        except (HTTPException, OSError) as exc:
            remaining()
            code, reason = classify_network_error(exc)
            cause = getattr(exc, "reason", exc)
            temporary_dns = isinstance(cause, socket.gaierror) and cause.errno == socket.EAI_AGAIN
            if attempt or not (temporary_dns or code in {"timeout", "remote_disconnected", "tls_eof"}):
                raise EngineUnavailableError(f"{error_prefix}：{reason}", code, diagnostics={
                    "retry_count": attempt, "transport_stage": stage,
                }) from exc
            previous_error = {"error_code": code, "transport_stage": stage,
                              "endpoint_host": urllib.parse.urlsplit(url).hostname, "retry_count": attempt}
        except EngineUnavailableError as exc:
            exc.diagnostics.update(retry_count=attempt, transport_stage=stage)
            raise

        # Only transient failures of these read-only provider operations reach here.
        delay = min(_HTTP_RETRY_DELAY_SEC, remaining())
        if control:
            control.cancelled.wait(delay)
        else:
            time.sleep(delay)
        remaining()

def _append_query(endpoint: str, query: str) -> str:
    separator = "&" if urllib.parse.urlparse(endpoint).query else "?"
    return f"{endpoint}{separator}{query}"

def _stringify(raw: Any) -> str:
    if isinstance(raw, str):
        return raw.strip()
    return str(raw)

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

def _discard_captured_image(
    ctx: RuntimeContext | None,
    image_id: str,
    path: Path,
) -> None:
    """街景截图用后删除本地文件，不留在会话目录。"""

    store = ctx.image_store if ctx is not None else None
    deleter = getattr(store, "delete", None)
    if callable(deleter):
        deleter(image_id)
        return
    try:
        path.unlink(missing_ok=True)
        parent = path.parent
        if parent.name.startswith("image_edit_") and not any(parent.iterdir()):
            parent.rmdir()
    except OSError:
        return


def _fail(message: str, error_code: str, diagnostics: dict[str, Any] | None = None) -> Observation:
    return Observation(ok=False, result=None, error=message, error_code=error_code, diagnostics=diagnostics or None)
