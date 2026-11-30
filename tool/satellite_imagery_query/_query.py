"""satellite_imagery_query 共享执行器：Copernicus Catalog 检索 + Process API 预览。"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from contextlib import closing, nullcontext
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from typing import Any, Protocol, runtime_checkable

import numpy as np
import requests
from PIL import Image
from shapely import intersects_xy
from shapely.affinity import translate
from shapely.errors import ShapelyError
from shapely.geometry import Polygon, box, mapping, shape
from urllib3.exceptions import ConnectTimeoutError, NewConnectionError, ReadTimeoutError

from tool._call_control import current_call
from tool._crs import is_wgs84
from tool._gate import allow_real_api as _allow_real_api
from tool._gate import load_tool_dotenv as _load_dotenv
from tool._http_retry import failed_before_send
from tool._local_geometry import unwrap_longitudes
from tool._network_errors import classify_network_error
from tool.contract import Observation, RuntimeContext, declared_inputs
from tool.runtime.image_store import put_image
from tool.runtime.result_store import resolve_result

_Ring = tuple[tuple[float, float], ...]
_Rings = tuple[_Ring, ...]

_PROVIDER_COPERNICUS = "copernicus"
_CRS_WGS84 = "wgs84"
_OP_RETRIEVE = "retrieve"
_OP_CHANGE_TIME = "change_time"
_OP_OBLIQUE = "oblique_view"
_VIEW_NADIR = "nadir"
_VIEW_NADIR_PREVIEW = "nadir_preview"
_DEFAULT_CATALOG = "https://sh.dataspace.copernicus.eu/api/v1/catalog/1.0.0/search"
_DEFAULT_PROCESS = "https://sh.dataspace.copernicus.eu/api/v1/process"
_DEFAULT_TOKEN = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE"
    "/protocol/openid-connect/token"
)
_DEFAULT_TIMEOUT_SEC = 30.0
_HTTP_ATTEMPTS = 3
_HTTP_STAGES = {"Copernicus OAuth": "oauth", "Copernicus Catalog": "catalog", "Copernicus Process": "preview"}
_MCP_PROVIDER_KEY = "_copernicus_connection"
_DEFAULT_UA = "geoagent-dataset/1.0 (satellite_imagery_query; local)"
_DEFAULT_SEARCH_RADIUS_M = 2000
_SEARCH_RADIUS_MIN = 50
_SEARCH_RADIUS_MAX = 50_000
_DEFAULT_PREVIEW_WIDTH = 512
_DEFAULT_PREVIEW_HEIGHT = 512
_DEFAULT_SCENE_LIMIT = 50
_LIMIT_MIN = 1
_LIMIT_MAX = 100
_METERS_PER_DEG_LAT = 111_320.0
_YEAR_MIN = 1000
_YEAR_MAX = 2100
_SENTINEL2_START = date(2015, 6, 23)
_COLLECTION_S2 = "sentinel-2-l2a"
_COLLECTION_LANDSAT_OT = "landsat-ot-l2"
_COLLECTION_LANDSAT_ETM = "landsat-etm-l2"
_COLLECTION_LANDSAT_TM = "landsat-tm-l2"
_COLLECTION_GSD: dict[str, float] = {
    _COLLECTION_S2: 10.0,
    _COLLECTION_LANDSAT_OT: 30.0,
    _COLLECTION_LANDSAT_ETM: 30.0,
    _COLLECTION_LANDSAT_TM: 30.0,
}
_COLLECTION_START: dict[str, date] = {
    _COLLECTION_S2: _SENTINEL2_START,
    _COLLECTION_LANDSAT_OT: date(2013, 2, 11),
    _COLLECTION_LANDSAT_ETM: date(1999, 4, 15),
    _COLLECTION_LANDSAT_TM: date(1982, 8, 22),
}
_LAYER_SATELLITE = "satellite"
_LAYER_ALIASES: dict[str, str] = {
    "satellite": _LAYER_SATELLITE,
    "sentinel": _LAYER_SATELLITE,
    "sentinel-2": _LAYER_SATELLITE,
    "sentinel2": _LAYER_SATELLITE,
    "s2": _LAYER_SATELLITE,
    "optical": _LAYER_SATELLITE,
    "卫星": _LAYER_SATELLITE,
    "遥感": _LAYER_SATELLITE,
}
_COPERNICUS_ALIASES = frozenset(
    {
        "copernicus",
        "cdse",
        "sentinel",
        "sentinel-hub",
        "sentinelhub",
        "sentinel-2",
        "sentinel2",
    }
)
_EARLIEST_ALIASES = frozenset(
    {"earliest", "earliest available", "最早", "最早可用", "最早的"}
)
_LATEST_ALIASES = frozenset({"latest", "newest", "最晚", "最新", "最晚可用"})
_SESSIONS_KEY = "satellite_sessions"
_SESSION_COUNTER_KEY = "satellite_session_counter"
_YEAR_RE = re.compile(r"^(\d{4})$")
_YEAR_RANGE_RE = re.compile(r"^(\d{4})\s*[-–—至到]\s*(\d{4})$")
_DECADE_RE = re.compile(r"^(\d{3})0(?:\s*年代|'s|s)$", re.IGNORECASE)
_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})$")
_DATE_RANGE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})\s*(?:to|/|[-–—至到])\s*(\d{4}-\d{2}-\d{2})$",
    re.IGNORECASE,
)
_YEAR_IN_TEXT_RE = re.compile(r"(?<!\d)(\d{4})(?!\d)")
_COORD_SPLIT_RE = re.compile(r"[,;，、\s]+")
# Aliases, then inclusive month pairs for the northern and southern hemispheres.
# Wet/dry retain the existing fixed month windows; they are not four-season labels.
_SEASON_SPECS = (
    (("wet", "wet season", "monsoon", "wetseason", "湿季", "汛期", "雨季"), (6, 9), (6, 9)),
    (("dry", "dry season", "dryseason", "旱季", "枯水期"), (12, 3), (12, 3)),
    (("summer", "夏季"), (6, 8), (12, 2)),
    (("winter", "冬季"), (12, 2), (6, 8)),
    (("spring", "春季"), (3, 5), (9, 11)),
    (("autumn", "fall", "秋季"), (9, 11), (3, 5)),
)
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
_SENTINEL_EVALSCRIPT = """//VERSION=3
function setup() {
  return { mosaicking: "TILE", input: ["B04", "B03", "B02", "SCL", "dataMask"], output: { bands: 4 } };
}
function evaluatePixel(samples) {
  if (!samples.length) return [0, 0, 0, 0];
  var sample = samples[0];
  // Vegetation, bare soil, water, snow/ice. Drop both terrain and cloud shadows.
  var valid = sample.dataMask && [4, 5, 6, 11].indexOf(sample.SCL) >= 0;
  return [2.5 * sample.B04, 2.5 * sample.B03, 2.5 * sample.B02, valid ? 1 : 0];
}
"""
def _landsat_evalscript(red: str, green: str, blue: str) -> str:
    return """//VERSION=3
function setup() {
  return { mosaicking: "TILE", input: ["%(red)s", "%(green)s", "%(blue)s", "BQA", "dataMask"], output: { bands: 4 } };
}
function evaluatePixel(samples) {
  if (!samples.length) return [0, 0, 0, 0];
  var sample = samples[0];
  // Collection 2 QA_PIXEL bits 0–4: fill, dilated cloud, cirrus, cloud, shadow.
  var valid = sample.dataMask && (sample.BQA & 31) === 0;
  return [2.5 * sample.%(red)s, 2.5 * sample.%(green)s, 2.5 * sample.%(blue)s, valid ? 1 : 0];
}
""" % {"red": red, "green": green, "blue": blue}


_LANDSAT_EVALSCRIPT = _landsat_evalscript("B04", "B03", "B02")
_LANDSAT_TM_EVALSCRIPT = _landsat_evalscript("B03", "B02", "B01")

# Product identifiers are collection-specific in Sentinel Hub's TILE metadata.
_SCENE_FILTER = """
function preProcessScenes(collections) {
  var expected = %s;
  collections.scenes.tiles = collections.scenes.tiles.filter(function(tile) {
    var ids = [tile.productId, tile.tileOriginalId, tile.sentinel2ProductId,
               tile.landsatOliTirsProductId, tile.landsatTmProductId, tile.landsatEtmProductId];
    if (typeof tile.dataPath === "string") ids = ids.concat(tile.dataPath.split("/"));
    return ids.some(function(id) {
      return typeof id === "string" && id.replace(/\\.SAFE$/, "") === expected;
    });
  });
  return collections;
}
"""
_ASSUMPTIONS = [
    "resolution_m 只筛选原生空间分辨率，不会把 10 m 哨兵影像写成旗杆或小电塔级细节",
    "Sentinel-2 L2A 约 2015 年起、原生约 10 m；更早时相尝试 Landsat（约 30 m）",
    "目录无命中时如实无覆盖，不会用近景顶替所请求的历史年份",
    "只使用 Copernicus 卫星光学预览，不接受其他影像服务或图层",
    "不下载 SAFE 全产品，只返回 Catalog 元数据与 Process API 裁剪真彩预览",
    "纯地名会先 geocode，没有点再按同一名称查 POI，再用默认半径扩成框",
]

class SatelliteInputError(Exception):
    """area / coordinates / time_range / layer 无法按合同解析。"""

    def __init__(self, message: str, error_code: str) -> None:
        super().__init__(message)
        self.error_code = error_code

class EngineUnavailableError(Exception):
    """真实影像服务未配置、被闸门拒绝或调用失败。"""

    def __init__(self, message: str, error_code: str = "engine_unavailable", *,
                 diagnostics: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.diagnostics = diagnostics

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

    @property
    def center(self) -> GeoPoint:
        east = self.east + 360.0 if self.east < self.west else self.east
        midpoint = (self.west + east) / 2.0
        return GeoPoint((self.south + self.north) / 2.0, midpoint - 360.0 if midpoint > 180.0 else midpoint)

    def catalog_parts(self) -> tuple[BBox, ...]:
        if self.west <= self.east:
            return (self,)
        parts = (replace(self, east=180.0), replace(self, west=-180.0))
        return tuple(part for part in parts if part.east > part.west)

    def contains(self, point: GeoPoint) -> bool:
        if self.west > self.east:
            within_longitude = point.lon >= self.west or point.lon <= self.east
        else:
            within_longitude = self.west <= point.lon <= self.east
        return within_longitude and self.south <= point.lat <= self.north

@dataclass(frozen=True)
class ParsedArea:
    """解析后的查询范围。"""

    text: str | None = None
    center: GeoPoint | None = None
    radius_m: int | None = None
    bbox: BBox | None = None
    polygon: _Rings | None = None
    unsupported: Any = None
    applied: Any = None

@dataclass(frozen=True)
class TimeWindow:
    """闭区间日期窗。"""

    start: date
    end: date

@dataclass(frozen=True)
class TimeSpec:
    """解析后的时间条件。"""

    window: TimeWindow | None = None
    earliest: bool = False
    latest: bool = False
    applied: Any = None
    season: str | None = None

@dataclass(frozen=True)
class SceneSearchRequest:
    """目录检索请求。"""

    bbox: BBox
    collections: tuple[str, ...]
    datetime: str | None = None
    cloud_cover_max: float | None = None
    limit: int = _DEFAULT_SCENE_LIMIT
    temporal_order: str | None = None
    resolution_m: float | None = None
    intersects: dict[str, Any] | None = None

@dataclass(frozen=True)
class SceneRecord:
    """归一化后的一景目录命中。"""

    scene_id: str
    captured_at: str
    captured_on: date
    collection: str
    resolution_m: float
    cloud_cover: float | None = None
    bbox: BBox | None = None
    acquisition_time: datetime | None = None
    geometry: dict[str, Any] | None = None

@dataclass
class SatelliteSession:
    """一次卫星影像会话，供 change_time / source_result 复用。"""

    session_id: str
    provider: str
    bbox: BBox
    coverage: bool = False
    scene_id: str | None = None
    captured_at: str | None = None
    resolution_m: float | None = None
    cloud_cover: float | None = None
    collection: str | None = None
    image_id: str | None = None
    layer: str = _LAYER_SATELLITE
    polygon: _Rings | None = None

    def area(self) -> ParsedArea:
        applied = _polygon_applied(self.polygon) if self.polygon else _bbox_applied(self.bbox)
        return ParsedArea(bbox=self.bbox, polygon=self.polygon, applied=applied)

@dataclass(frozen=True)
class PreviewRequest:
    """裁剪真彩预览请求。"""

    bbox: BBox
    scene: SceneRecord
    width: int
    height: int

@runtime_checkable
class SatelliteImageryProvider(Protocol):
    """可注入的影像后端；测试用 extras['satellite_imagery_query_provider'] 替换。"""

    def search_scenes(self, request: SceneSearchRequest) -> list[dict[str, Any]]:
        """按空间/时间/云量检索目录，返回可归一化的 JSON 对象列表。"""

    def fetch_preview(self, request: PreviewRequest) -> bytes:
        """按选中场景与 bbox 返回 PNG/JPEG 预览字节。"""

class CopernicusProvider:
    """Copernicus Data Space Catalog + Process API 适配器。"""

    name = _PROVIDER_COPERNICUS
    crs = _CRS_WGS84

    def __init__(
        self,
        *,
        client_id: str,
        client_secret: str,
        catalog_endpoint: str,
        process_endpoint: str,
        token_endpoint: str,
        timeout_sec: float,
        user_agent: str,
        preview_width: int,
        preview_height: int,
    ) -> None:
        self._client_id = client_id
        self._client_secret = client_secret
        self._catalog_endpoint = catalog_endpoint
        self._process_endpoint = process_endpoint
        self._token_endpoint = token_endpoint
        self._timeout_sec = timeout_sec
        self._user_agent = user_agent
        self._preview_width = preview_width
        self._preview_height = preview_height
        self._token: str | None = None
        self._token_expires_at: datetime | None = None
        self._data_session: requests.Session | None = None

    def close(self) -> None:
        if self._data_session is not None:
            self._data_session.close()
            self._data_session = None

    def search_scenes(self, request: SceneSearchRequest) -> list[dict[str, Any]]:
        if not request.collections:
            return []
        features: list[dict[str, Any]] = []
        errors: list[EngineUnavailableError] = []
        for collection in request.collections:
            body: dict[str, Any] = {
                "collections": [collection],
                "bbox": [
                    request.bbox.west,
                    request.bbox.south,
                    request.bbox.east,
                    request.bbox.north,
                ],
                "limit": request.limit,
            }
            if request.intersects is not None:
                del body["bbox"]
                body["intersects"] = request.intersects
            if request.datetime:
                body["datetime"] = request.datetime
            else:
                # CDSE Catalog 不接受缺少 datetime 和 ids 的检索；未指定时间时查到当前为止。
                body["datetime"] = f"../{_rfc3339(datetime.now(timezone.utc))}"
            if request.cloud_cover_max is not None:
                body["filter-lang"] = "cql2-json"
                body["filter"] = {
                    "op": "<=",
                    "args": [{"property": "eo:cloud_cover"}, request.cloud_cover_max],
                }
            try:
                for interval in _catalog_intervals(request, collection, body["datetime"]):
                    body["datetime"] = interval
                    rows = self._catalog_pages(body, paginate=request.temporal_order is not None)
                    if request.temporal_order is None or any(
                        (record := _normalize_scene(item)) is not None
                        and _scene_matches(record, None, request.cloud_cover_max, request.resolution_m)
                        for item in rows
                    ):
                        features.extend(rows)
                        break
            except EngineUnavailableError as exc:
                if request.temporal_order:
                    # A failed collection or page cannot establish the global extreme.
                    raise
                # All collections use the same host and authentication.
                control = current_call.get()
                if exc.error_code in {"cancelled", "authentication_failed", "permission_denied", "rate_limited"}:
                    raise
                if (exc.diagnostics or {}).get("stage") == "oauth":
                    raise
                if control and (control.stop_reason() or control.provider_stage == "oauth"):
                    raise
                if exc.error_code != "provider_error":
                    if features:
                        break
                    raise
                errors.append(exc)
                continue
        if not features and errors:
            raise errors[-1]
        return features

    def _catalog_pages(self, body: dict[str, Any], *, paginate: bool) -> list[dict[str, Any]]:
        body = dict(body)
        seen = set()
        rows = []
        while True:
            payload = self._post_json(self._catalog_endpoint, body, error_prefix="Copernicus Catalog")
            found = payload.get("features")
            context = payload.get("context", {})
            if not isinstance(found, list) or not isinstance(context, dict):
                raise EngineUnavailableError("Copernicus Catalog 分页格式无效", "invalid_response")
            rows.extend(item for item in found if isinstance(item, dict))
            if not paginate:
                return rows
            token = context.get("next")
            links = payload.get("links", [])
            if not isinstance(links, list):
                raise EngineUnavailableError("Copernicus Catalog 的 links 格式无效", "invalid_response")
            for link in links:
                if isinstance(link, dict) and link.get("rel") == "next":
                    linked_body = link.get("body")
                    if token is None or (isinstance(linked_body, dict) and linked_body.get("next", token) != token):
                        raise EngineUnavailableError("Copernicus Catalog 续页链接与游标不一致", "invalid_response")
            if token is None:
                return rows
            if type(token) not in (int, str) or token in seen or token == "":
                raise EngineUnavailableError("Copernicus Catalog 分页标记无效或重复", "invalid_response")
            seen.add(token)
            body["next"] = token

    def fetch_preview(self, request: PreviewRequest) -> bytes:
        bbox = request.bbox
        width = request.width or self._preview_width
        height = request.height or self._preview_height
        start, end = _scene_process_window(request.scene)
        evalscript = {
            _COLLECTION_S2: _SENTINEL_EVALSCRIPT,
            _COLLECTION_LANDSAT_OT: _LANDSAT_EVALSCRIPT,
            _COLLECTION_LANDSAT_TM: _LANDSAT_TM_EVALSCRIPT,
            _COLLECTION_LANDSAT_ETM: _LANDSAT_TM_EVALSCRIPT,
        }[request.scene.collection]
        body: dict[str, Any] = {
            "input": {
                "bounds": {
                    "bbox": [bbox.west, bbox.south, bbox.east, bbox.north],
                    "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"},
                },
                "data": [
                    {
                        "type": request.scene.collection,
                        "dataFilter": {
                            "timeRange": {"from": start, "to": end},
                            "maxCloudCoverage": 100,
                        },
                    }
                ],
            },
            "output": {
                "width": width,
                "height": height,
                "responses": [{"identifier": "default", "format": {"type": "image/png"}}],
            },
            "evalscript": evalscript + _SCENE_FILTER % json.dumps(request.scene.scene_id.removesuffix(".SAFE")),
        }
        return self._post_bytes(
            self._process_endpoint,
            body,
            error_prefix="Copernicus Process",
            accept="image/png",
        )

    def _auth_header(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._access_token()}",
            "User-Agent": self._user_agent,
        }

    def _access_token(self) -> str:
        now = datetime.now(timezone.utc)
        if self._token and self._token_expires_at and now < self._token_expires_at:
            return self._token
        form = urllib.parse.urlencode(
            {
                "grant_type": "client_credentials",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
            }
        ).encode("utf-8")
        raw = _http_bytes(
            self._token_endpoint,
            method="POST",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
                "User-Agent": self._user_agent,
            },
            body=form,
            timeout_sec=self._timeout_sec,
            error_prefix="Copernicus OAuth",
        )
        try:
            payload = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise EngineUnavailableError("Copernicus OAuth 回执不是 JSON", "invalid_response") from exc
        if not isinstance(payload, dict):
            raise EngineUnavailableError("Copernicus OAuth 回执不是 JSON 对象")
        token = payload.get("access_token")
        if not isinstance(token, str) or not token.strip():
            raise EngineUnavailableError("Copernicus OAuth 未返回 access_token")
        expires = _as_float(payload.get("expires_in"))
        if expires is None:
            expires = 3600.0
        self._token = token.strip()
        self._token_expires_at = now + timedelta(seconds=max(0.0, expires - min(60.0, expires * 0.1)))
        return self._token

    def _post_json(self, url: str, body: dict[str, Any], *, error_prefix: str) -> dict[str, Any]:
        raw = self._post_bytes(
            url,
            body,
            error_prefix=error_prefix,
            accept="application/geo+json, application/json",
        )
        try:
            payload = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise EngineUnavailableError(f"{error_prefix} 回执不是 JSON", "invalid_response") from exc
        if not isinstance(payload, dict):
            raise EngineUnavailableError(f"{error_prefix} 回执不是 JSON 对象")
        return payload

    def _post_bytes(
        self,
        url: str,
        body: dict[str, Any],
        *,
        error_prefix: str,
        accept: str,
    ) -> bytes:
        headers = self._auth_header()
        headers["Content-Type"] = "application/json"
        headers["Accept"] = accept
        if self._data_session is None:
            self._data_session = requests.Session()
        try:
            return _http_bytes(
                url,
                method="POST",
                headers=headers,
                body=json.dumps(body).encode("utf-8"),
                timeout_sec=self._timeout_sec,
                error_prefix=error_prefix,
                data_session=self._data_session,
            )
        except EngineUnavailableError as exc:
            if exc.error_code == "authentication_failed":
                self._token = None
            raise

def execute_retrieve(
    *,
    purpose: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
    geocode_place_names: bool = True,
) -> Observation:
    """获取指定区域和时间的卫星或航片。"""

    del purpose
    try:
        _reject_removed_inputs(inputs)
        inputs = declared_inputs(
            inputs,
            "area",
            "coordinates",
            "source_result",
            "time_range",
            "cloud_cover_max",
            "resolution_m",
        )
        location = _resolve_search_location(
            inputs,
            ctx,
            require_geometry=True,
            geocode_place_names=geocode_place_names,
        )
        return _run_query(
            _OP_RETRIEVE,
            inputs=inputs,
            ctx=ctx,
            location=location,
            reuse_session=None,
            heading=None,
            tilt=None,
        )
    except SatelliteInputError as exc:
        return _fail(str(exc), exc.error_code)
    except EngineUnavailableError as exc:
        return _fail(str(exc), exc.error_code, exc.diagnostics)

def execute_change_time(
    *,
    purpose: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
) -> Observation:
    """在同一区域切换历史年份、季节或水期影像。"""

    del purpose
    try:
        _reject_removed_inputs(inputs)
        inputs = declared_inputs(inputs, "area", "time_range", "source_result")
        if inputs.get("area") in (None, ""):
            raise SatelliteInputError("缺少必填输入 area", "missing_input")
        if inputs.get("time_range") in (None, ""):
            raise SatelliteInputError("缺少必填输入 time_range", "missing_input")
        session, location = _resolve_session_or_location(inputs, ctx, area_required=True)
        return _run_query(
            _OP_CHANGE_TIME,
            inputs=inputs,
            ctx=ctx,
            location=location,
            reuse_session=session,
            heading=None,
            tilt=None,
        )
    except SatelliteInputError as exc:
        return _fail(str(exc), exc.error_code)
    except EngineUnavailableError as exc:
        return _fail(str(exc), exc.error_code, exc.diagnostics)

def execute_oblique_view(
    *,
    purpose: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
) -> Observation:
    """返回同场景正射预览与相机参数，不是真斜摄也不是 Cesium 三维渲染。"""

    del purpose
    try:
        _reject_removed_inputs(inputs)
        inputs = declared_inputs(inputs, "area", "heading", "tilt", "time_range")
        if inputs.get("area") in (None, ""):
            raise SatelliteInputError("缺少必填输入 area", "missing_input")
        heading = _parse_angle(inputs.get("heading"), "heading", 0.0, 360.0)
        tilt = _parse_angle(inputs.get("tilt"), "tilt", 0.0, 90.0)
        location = _resolve_search_location(inputs, ctx, require_geometry=True)
        return _run_query(
            _OP_OBLIQUE,
            inputs=inputs,
            ctx=ctx,
            location=location,
            reuse_session=None,
            heading=heading,
            tilt=tilt,
        )
    except SatelliteInputError as exc:
        return _fail(str(exc), exc.error_code)
    except EngineUnavailableError as exc:
        return _fail(str(exc), exc.error_code, exc.diagnostics)

def _run_query(
    operation: str,
    *,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None,
    location: _SearchLocation,
    reuse_session: SatelliteSession | None,
    heading: float | None,
    tilt: float | None,
) -> Observation:
    layer = _parse_layer(inputs.get("layer"))
    time_spec = _optional_time_spec(
        inputs.get("time_range"), latitude=location.center.lat, required=operation == _OP_CHANGE_TIME,
    )
    cloud_max = _parse_cloud_cover_max(inputs.get("cloud_cover_max"))
    resolution_m = _parse_resolution_m(inputs.get("resolution_m"))
    collections = _select_collections(layer=layer, time_spec=time_spec, resolution_m=resolution_m)
    polygon = _query_polygon(location.area.polygon, location.bbox) if location.area.polygon else None
    provider = _resolve_provider(ctx)
    owned = isinstance(provider, CopernicusProvider) and provider is not _extras(ctx).get(_MCP_PROVIDER_KEY)
    provider_lifetime = closing(provider) if owned else nullcontext()
    with provider_lifetime:
        records: list[SceneRecord] = []
        if collections:
            raw_scenes = []
            for part in location.bbox.catalog_parts():
                intersects = None
                if polygon is not None:
                    # The wrapped query polygon lives in a continuous frame starting at bbox.west.
                    shift = 360 if part.west < location.bbox.west else 0
                    clip = polygon.intersection(box(part.west + shift, part.south, part.east + shift, part.north))
                    if clip.area == 0:
                        continue
                    intersects = mapping(translate(clip, xoff=-shift))
                raw_scenes.extend(provider.search_scenes(SceneSearchRequest(
                    bbox=part,
                    collections=collections,
                    datetime=_catalog_datetime(time_spec),
                    cloud_cover_max=cloud_max,
                    limit=_scene_limit(),
                    temporal_order=("earliest" if time_spec and time_spec.earliest else
                                    "latest" if time_spec and time_spec.latest else None),
                    resolution_m=resolution_m,
                    intersects=intersects,
                )))
            if (control := current_call.get()) is not None:
                control.provider_stage = None
            records = [
                record
                for record in (_normalize_scene(item) for item in raw_scenes)
                if record is not None and _scene_matches(record, time_spec, cloud_max, resolution_m)
            ]
        overlaps = {(row.collection, row.scene_id): _scene_overlaps(row, polygon) for row in records}
        records = [row for row in records if overlaps[(row.collection, row.scene_id)] is not False]
        available_dates = {row.captured_at for row in records if overlaps[(row.collection, row.scene_id)]}
        # Publish a changed scene only after its preview has been decoded and stored.
        session = replace(reuse_session) if reuse_session is not None else _new_session(
            ctx,
            provider_name=_provider_name(provider),
            bbox=location.bbox,
            layer=layer,
        )
        session.bbox = location.bbox
        session.polygon = location.area.polygon
        session.layer = layer
        preview = None
        covered_empty_scene = None
        had_candidates = bool(records)
        while (chosen := _select_scene(records, time_spec)) is not None:
            preview = _scene_preview(
                provider,
                PreviewRequest(
                    bbox=location.bbox,
                    scene=chosen,
                    width=_preview_width(),
                    height=_preview_height(),
                )
            )
            has_mask = "A" in preview.getbands() or "transparency" in preview.info
            if polygon is not None:
                with preview as image:
                    preview = _mask_polygon_preview(image, polygon, location.bbox)
            footprint_confirmed = overlaps[(chosen.collection, chosen.scene_id)]
            pixels_present = preview.convert("RGBA").getchannel("A").getbbox() is not None
            if pixels_present and (footprint_confirmed or has_mask):
                available_dates.add(chosen.captured_at)
                break
            if footprint_confirmed and covered_empty_scene is None:
                covered_empty_scene = chosen
            preview.close()
            preview = None
            records = [row for row in records if (row.collection, row.scene_id) != (chosen.collection, chosen.scene_id)]
        else:
            chosen = covered_empty_scene
            if chosen is None and had_candidates:
                raise EngineUnavailableError("目录未提供可确认的多边形内覆盖范围，且预览没有可验证的区内像元", "invalid_response")
        if chosen is not None:
            _apply_scene(session, chosen)
        else:
            _clear_scene(session)
    image_id: str | None = None
    artifacts: dict[str, Any] = {}
    if preview is not None:
        if (control := current_call.get()) is not None:
            control.provider_stage = None
        with preview as pil:
            image_id, path = put_image(pil, source_id=chosen.scene_id, suffix="png", ctx=ctx)
            artifacts = {"image_ids": [image_id], "images": {image_id: str(path)}}
    session.image_id = image_id
    _store_session(ctx, session)
    extra: dict[str, Any] = {
        "layer": layer,
        "collections": list(collections),
    }
    if time_spec is not None:
        extra["time_range"] = time_spec.applied
        if time_spec.season and time_spec.window:
            extra["season"] = time_spec.season
            extra["season_window"] = {
                "start": time_spec.window.start.isoformat(), "end": time_spec.window.end.isoformat(),
            }
    if cloud_max is not None:
        extra["cloud_cover_max"] = cloud_max
    if chosen and chosen.acquisition_time:
        extra["acquisition_time_utc"] = chosen.acquisition_time.isoformat().replace("+00:00", "Z")
    if resolution_m is not None:
        extra["resolution_m_filter"] = resolution_m
    if heading is not None:
        extra["heading"] = heading
    if tilt is not None:
        extra["tilt"] = tilt
    return _ok(
        operation,
        session,
        coverage=chosen is not None,
        applied=_applied(provider, location=location, extra=extra),
        ctx=ctx,
        image_id=image_id,
        artifacts=artifacts,
        available_dates=sorted(available_dates) if operation == _OP_CHANGE_TIME else None,
        heading=heading,
        tilt=tilt,
    )

def _scene_preview(provider: SatelliteImageryProvider, request: PreviewRequest) -> Image.Image:
    parts = request.bbox.catalog_parts()
    if len(parts) == 2:
        # Process requests use ordered WGS84 bounds. Preserve their relative widths and alpha masks.
        left, right = parts
        width = max(request.width, 2)
        left_span = left.east - left.west
        total_span = left_span + (right.east - right.west)
        split = min(width - 1, max(1, round(width * left_span / total_span)))
        with Image.new("RGBA", (width, request.height)) as joined:
            for part, offset, pixels in ((left, 0, split), (right, split, width - split)):
                with _scene_preview(provider, replace(request, bbox=part, width=pixels)) as tile:
                    rgba = tile.convert("RGBA")
                    if rgba.size != (pixels, request.height):
                        rgba = rgba.resize((pixels, request.height), Image.Resampling.NEAREST)
                    joined.paste(rgba, (offset, 0))
            return joined.resize((request.width, request.height), Image.Resampling.BOX)
    if not parts:
        raise SatelliteInputError("查询框缺少有效的经度范围", "invalid_area")
    data = provider.fetch_preview(replace(request, bbox=parts[0]))
    if not data:
        raise EngineUnavailableError("影像预览为空", "invalid_response")
    try:
        with Image.open(BytesIO(data)) as encoded:
            if isinstance(provider, CopernicusProvider) and "A" not in encoded.getbands() and "transparency" not in encoded.info:
                raise EngineUnavailableError(
                    "Copernicus Process 预览缺少有效像元掩膜", "invalid_response",
                    diagnostics={"provider": provider.name, "stage": "preview", "provider_code": "missing_validity_mask"},
                )
            return encoded.copy()
    except OSError as exc:
        raise EngineUnavailableError("卫星影像预览无法解码", "invalid_response") from exc

@dataclass(frozen=True)
class _SearchLocation:
    bbox: BBox
    center: GeoPoint
    radius_m: int
    area: ParsedArea
    geocode_applied: dict[str, Any] | None = None

def _resolve_session_or_location(
    inputs: dict[str, Any],
    ctx: RuntimeContext | None,
    *,
    area_required: bool,
) -> tuple[SatelliteSession, _SearchLocation]:
    session = _load_session(inputs, ctx, required=False)
    has_area = _has_location_input(inputs)
    if session is None and not has_area:
        if area_required:
            raise SatelliteInputError("缺少必填输入 area", "missing_input")
        raise SatelliteInputError("需要 area、coordinates 或 source_result", "missing_input")
    if has_area:
        location = _resolve_search_location(inputs, ctx, require_geometry=True)
        if session is None:
            session = _new_session(
                ctx,
                provider_name=_PROVIDER_COPERNICUS,
                bbox=location.bbox,
            )
        return session, location
    assert session is not None
    center = session.bbox.center
    location = _SearchLocation(
        bbox=session.bbox,
        center=center,
        radius_m=_search_radius(),
        area=session.area(),
    )
    return session, location

def _has_location_input(inputs: dict[str, Any]) -> bool:
    if inputs.get("coordinates") not in (None, ""):
        return True
    if inputs.get("area") not in (None, "", "$active_area"):
        return True
    return False

def _resolve_search_location(
    inputs: dict[str, Any],
    ctx: RuntimeContext | None,
    *,
    require_geometry: bool,
    geocode_place_names: bool = True,
) -> _SearchLocation:
    coordinates = inputs.get("coordinates")
    raw_area = inputs.get("area")
    source = inputs.get("source_result")
    if all(value in (None, "") for value in (coordinates, raw_area, source)):
        raw_area = "$active_area"
        source = "$previous_tool_result"
    if raw_area == "$active_area":
        raw_area = ctx.active_area if ctx is not None else None
    point = _parse_coordinates(coordinates)
    if coordinates not in (None, "") and point is None:
        raise SatelliteInputError("coordinates 必须包含有效的经纬度", "invalid_area")
    area = _parse_area(raw_area)
    center = point or area.center
    bbox = area.bbox
    if bbox is None and area.polygon is not None:
        bbox = _bbox_from_polygon(area.polygon[0])
        if point is not None:
            polygon = _query_polygon(area.polygon, bbox)
            lon = point.lon + 360 if point.lon < bbox.west else point.lon
            if not intersects_xy(polygon, lon, point.lat):
                raise SatelliteInputError("coordinates 位于指定多边形之外", "invalid_area")
        if center is None:
            center = bbox.center
    radius = area.radius_m if area.radius_m is not None else _search_radius()
    if center is not None and bbox is None:
        bbox = _bbox_from_center(area.center or center, radius)
    if point is not None and bbox is not None and not bbox.contains(point):
        raise SatelliteInputError("coordinates 位于指定 area 的查询范围之外，请核对坐标和区域", "invalid_area")
    geocode_applied: dict[str, Any] | None = None
    if center is None and bbox is None and area.text and geocode_place_names:
        center, geocode_applied = _geocode_place_name(area.text, ctx=ctx)
        bbox = _bbox_from_center(center, radius)
    if bbox is None and source not in (None, ""):
        area = _area_from_source_result(source, ctx) or area
        bbox = area.bbox
        if area.polygon:
            bbox = _bbox_from_polygon(area.polygon[0])
        elif area.center is not None:
            center = area.center
            radius = area.radius_m if area.radius_m is not None else radius
            bbox = _bbox_from_center(center, radius)
        if bbox is None and inputs.get("source_result") not in (None, ""):
            raise SatelliteInputError("source_result 缺少可用的卫星影像会话或地理范围", "invalid_area")
    if bbox is not None and center is None:
        center = bbox.center
    if bbox is None or center is None:
        if require_geometry:
            if area.text and not geocode_place_names:
                raise SatelliteInputError(
                    "area 必须是 bbox 或中心点加半径，不接受地名",
                    "invalid_area",
                )
            if area.text:
                raise SatelliteInputError(f"无法解析地名: {area.text}", "no_result")
            raise SatelliteInputError(
                "缺少必填输入 area、coordinates 或 source_result",
                "missing_input",
            )
        raise SatelliteInputError("无法解析查询位置", "invalid_area")
    return _SearchLocation(
        bbox=bbox,
        center=center,
        radius_m=radius,
        area=area,
        geocode_applied=geocode_applied,
    )

def _geocode_place_name(
    query: str,
    *,
    ctx: RuntimeContext | None,
) -> tuple[GeoPoint, dict[str, Any]]:
    """把纯地名交给 geocode；没有点时再按同一名称查 POI。"""

    from tool.geocode.geocode import execute as execute_geocode

    observation = execute_geocode(
        purpose="解析卫星影像范围",
        inputs={"query": query, "top_k": 1},
        ctx=ctx,
    )
    applied: dict[str, Any] = {"geocode_query": query}
    if not observation.ok:
        code = observation.error_code or "engine_unavailable"
        message = observation.error or "内部 geocode 失败"
        if code in {"missing_input", "invalid_input"}:
            raise SatelliteInputError(message, code)
        if code != "no_result":
            raise EngineUnavailableError(message, code)
        point = None
    else:
        result = observation.result if isinstance(observation.result, dict) else {}
        provider = result.get("provider")
        if provider is None and isinstance(result.get("applied"), dict):
            provider = result["applied"].get("provider")
        if provider:
            applied["geocode_provider"] = provider
        point = _point_from_rows(result.get("candidates") or result.get("results") or [])
    if point is not None:
        return point, applied
    poi_point, poi_applied = _poi_place_name(query, ctx=ctx)
    if poi_point is None:
        raise SatelliteInputError(f"无法解析地名: {query}", "no_result")
    applied.update(poi_applied)
    return poi_point, applied


def _poi_place_name(
    query: str,
    *,
    ctx: RuntimeContext | None,
) -> tuple[GeoPoint | None, dict[str, Any]]:
    """地理编码没有点时，按名称取第一个 POI 坐标。"""

    from tool.poi_search.poi_search import execute as execute_poi_search

    observation = execute_poi_search(
        purpose="解析卫星影像范围",
        inputs={"query": query, "top_k": 1},
        ctx=ctx,
    )
    if not observation.ok:
        code = observation.error_code or "engine_unavailable"
        message = observation.error or "内部 POI 检索失败"
        if code in {"missing_input", "invalid_input", "no_result", "needs_acquisition"}:
            return None, {}
        raise EngineUnavailableError(message, code)
    result = observation.result if isinstance(observation.result, dict) else {}
    point = _point_from_rows(result.get("candidates") or result.get("results") or [])
    if point is None:
        return None, {}
    applied: dict[str, Any] = {"poi_query": query}
    provider = result.get("provider")
    if provider is None and isinstance(result.get("applied"), dict):
        provider = result["applied"].get("provider")
    if provider:
        applied["poi_provider"] = provider
    return point, applied


def _point_from_rows(rows: Any) -> GeoPoint | None:
    if not isinstance(rows, list):
        return None
    for item in rows:
        if not isinstance(item, dict):
            continue
        point = _center_from_mapping(item)
        if point is None and isinstance(item.get("location"), dict):
            point = _center_from_mapping(item["location"])
        if point is not None:
            return point
    return None


def _area_from_source_result(raw: Any, ctx: RuntimeContext | None) -> ParsedArea | None:
    token = raw["result_id"] if isinstance(raw, dict) and set(raw) == {"result_id"} else raw
    payload = resolve_result(token, ctx)
    if payload is None:
        registry = _extras(ctx).get("spatial_results", {})
        if isinstance(token, str) and isinstance(registry, dict):
            payload = registry.get(token)
    if isinstance(payload, dict):
        if "features" in payload:
            return _area_from_filtered_feature(payload)
        bbox = _bbox_from_mapping(payload)
        if bbox is not None:
            applied = payload.get("applied") or {}
            polygon = _parse_polygon(applied.get("area")) if isinstance(applied, dict) else None
            return ParsedArea(bbox=bbox, polygon=polygon, applied=_polygon_applied(polygon) if polygon else _bbox_applied(bbox))
        result = payload.get("result")
        if isinstance(result, dict):
            return _area_from_source_result(result, ctx)
    session = _session_from_token(payload if payload is not None else raw, ctx)
    return session.area() if session is not None else None

def _area_from_filtered_feature(payload: dict[str, Any]) -> ParsedArea:
    features = payload["features"]
    if not isinstance(features, list) or len(features) != 1 or not isinstance(features[0], dict):
        raise SatelliteInputError("请从筛选结果中选择一个地块或坐标", "invalid_area")
    geometry = features[0].get("geometry")
    if not isinstance(geometry, dict):
        raise SatelliteInputError("筛选结果缺少地块或坐标几何", "invalid_area")
    for obj in (payload, payload.get("applied"), features[0], geometry):
        if isinstance(obj, dict) and not is_wgs84(obj.get("crs", obj.get("datum"))):
            raise SatelliteInputError("筛选结果必须使用 WGS84 经纬度", "invalid_area")
    if geometry.get("type") == "Polygon":
        return _parse_area({"polygon": geometry})
    if geometry.get("type") == "Point":
        coords = geometry.get("coordinates")
        if isinstance(coords, (list, tuple)) and len(coords) >= 2:
            return _parse_area({"lon": coords[0], "lat": coords[1]})
    raise SatelliteInputError("请选择单个 Polygon 地块或 Point 坐标", "invalid_area")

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
        polygon = _parse_polygon(raw)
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
            polygon = _parse_polygon(polygon_raw)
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
                    raise SatelliteInputError("radius_m 必须是非负数", "invalid_area")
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
                return bbox.center
        raise SatelliteInputError("coordinates 必须是两点坐标", "invalid_area")
    raise SatelliteInputError("coordinates 必须是数组或 lon/lat 对象", "invalid_area")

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
    if isinstance(bbox, dict):
        return _bbox_from_mapping(bbox)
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

def _parse_polygon(raw: Any) -> _Rings | None:
    if isinstance(raw, dict) and raw.get("type") == "Polygon":
        coordinates = raw.get("coordinates")
        if not isinstance(coordinates, (list, tuple)) or not coordinates:
            return None
        rings = []
        for coordinates_ring in coordinates:
            ring = _parse_ring(coordinates_ring)
            if ring is None or len(ring) < 3:
                return None
            rings.append(ring)
        return tuple(rings)
    ring = _parse_ring(raw)
    return (ring,) if ring is not None else None

def _parse_ring(raw: Any) -> _Ring | None:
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
    # Follow adjacent ring vertices across the seam before computing the extent.
    prev = west = east = points[0][0]
    offset = 0.0
    for current, _ in (*points[1:], points[0]):
        if current - prev > 180:
            offset -= 360
        elif current - prev < -180:
            offset += 360
        lon = current + offset
        west, east = min(west, lon), max(east, lon)
        prev = current
    # A global extent can be written with both signed antimeridians as its only meridians.
    if east - west >= 360 or (east == west and {p[0] for p in points} == {-180.0, 180.0}):
        west, east = -180.0, 180.0
    elif west < -180 or east > 180:
        west = (west + 180) % 360 - 180
        east = 180 - (180 - east) % 360
    lats = [point[1] for point in points]
    return BBox(west=west, south=min(lats), east=east, north=max(lats))

def _query_polygon(rings: _Rings, bbox: BBox) -> Polygon:
    if len(rings[0]) < 3:
        raise SatelliteInputError("影像查询多边形至少需要三个顶点", "invalid_area")
    polygon = Polygon(rings[0], rings[1:])
    if (bbox.west, bbox.east) != (-180.0, 180.0):
        east = bbox.east + 360 if bbox.east < bbox.west else bbox.east
        polygon = unwrap_longitudes(polygon, (bbox.west + east) / 2)
    if not polygon.is_valid or polygon.area == 0:
        raise SatelliteInputError("影像查询多边形无效", "invalid_area")
    return polygon

def _scene_overlaps(scene: SceneRecord, polygon: Polygon | None) -> bool | None:
    """None means the scene extent is inconclusive; look for valid pixels within the polygon."""
    if polygon is None:
        return True
    center = (polygon.bounds[0] + polygon.bounds[2]) / 2
    if scene.geometry is not None:
        try:
            footprint = unwrap_longitudes(shape(scene.geometry), center)
            if footprint.geom_type not in {"Polygon", "MultiPolygon"} or not footprint.is_valid:
                raise ValueError("invalid footprint")
            return footprint.intersection(polygon).area > 0
        except (ShapelyError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            raise EngineUnavailableError("目录返回了无效的场景覆盖几何", "invalid_response") from exc
    if scene.bbox is None:
        return None
    intersects = False
    covered = True
    for part in scene.bbox.catalog_parts():
        offset = 360 * round((center - (part.west + part.east) / 2) / 360)
        envelope = box(part.west + offset, part.south, part.east + offset, part.north)
        intersects |= envelope.intersection(polygon).area > 0
        covered &= polygon.covers(envelope)
    if not intersects:
        return False
    return True if covered else None

def _mask_polygon_preview(image: Image.Image, polygon: Polygon, bbox: BBox) -> Image.Image:
    """Retain only valid pixels whose geographic centers are in the requested polygon."""
    east = bbox.east + 360 if bbox.east < bbox.west else bbox.east
    xs = bbox.west + (np.arange(image.width) + 0.5) * (east - bbox.west) / image.width
    ys = bbox.north - (np.arange(image.height) + 0.5) * (bbox.north - bbox.south) / image.height
    inside = intersects_xy(polygon, xs[None, :], ys[:, None])
    rgba = image.convert("RGBA")
    rgba.putalpha(Image.fromarray(np.where(inside, np.asarray(rgba.getchannel("A")), 0).astype("uint8")))
    return rgba

def _bbox_from_center(center: GeoPoint, radius_m: int) -> BBox:
    lat_delta = radius_m / _METERS_PER_DEG_LAT
    cos_lat = math.cos(math.radians(center.lat))
    lon_delta = radius_m / (_METERS_PER_DEG_LAT * max(abs(cos_lat), 1e-6))
    south = max(-90.0, center.lat - lat_delta)
    north = min(90.0, center.lat + lat_delta)
    if south == -90.0 or north == 90.0 or lon_delta >= 180.0:
        return BBox(-180.0, south, 180.0, north)
    west, east = center.lon - lon_delta, center.lon + lon_delta
    return BBox(west + 360.0 if west < -180.0 else west, south, east - 360.0 if east > 180.0 else east, north)

def _bbox_applied(bbox: BBox) -> dict[str, float | str]:
    return {
        "west": bbox.west,
        "south": bbox.south,
        "east": bbox.east,
        "north": bbox.north,
        "crs": _CRS_WGS84,
    }

def _polygon_applied(rings: _Rings) -> list[list[float]] | dict[str, Any]:
    coordinates = [[[lon, lat] for lon, lat in ring] for ring in rings]
    return coordinates[0] if len(rings) == 1 else {"type": "Polygon", "coordinates": coordinates}

def _optional_time_spec(raw: Any, *, latitude: float, required: bool) -> TimeSpec | None:
    if raw is None or raw == "":
        if required:
            raise SatelliteInputError("缺少必填输入 time_range", "missing_input")
        return None
    return _parse_time_spec(raw, latitude)

def _parse_time_spec(raw: Any, latitude: float = 0.0) -> TimeSpec:
    if isinstance(raw, str):
        text = raw.strip()
        lowered = text.lower()
        if lowered in _EARLIEST_ALIASES or text in _EARLIEST_ALIASES:
            return TimeSpec(earliest=True, applied=text)
        if lowered in _LATEST_ALIASES or text in _LATEST_ALIASES:
            return TimeSpec(latest=True, applied=text)
        seasonal = _parse_seasonal(text, latitude)
        if seasonal is not None:
            return seasonal
    window, unsupported = _parse_time_window(raw)
    if window is not None:
        return TimeSpec(window=window, applied=_window_applied(window, raw))
    raise SatelliteInputError(
        "time_range 无法解析为年份、日期、季节或 earliest/latest",
        "invalid_time_range",
    )

def _parse_seasonal(text: str, latitude: float) -> TimeSpec | None:
    lowered = text.lower()
    for aliases, northern_months, southern_months in _SEASON_SPECS:
        if not any(re.search(rf"(?<![a-z]){alias}(?![a-z])", lowered) for alias in aliases):
            continue
        match = _YEAR_IN_TEXT_RE.search(text)
        if not match or not _YEAR_MIN <= int(match[1]) <= _YEAR_MAX:
            raise SatelliteInputError("季节/水期需要同时给出有效年份", "invalid_time_range")
        months = southern_months if latitude < 0 else northern_months
        # For a cross-year season the given year names its first month.
        return TimeSpec(window=_season_window(int(match[1]), *months), applied=text, season=aliases[0])
    return None

def _season_window(year: int, start_month: int, end_month: int) -> TimeWindow:
    start = date(year, start_month, 1)
    if end_month >= start_month:
        end = _month_end(year, end_month)
        return TimeWindow(start, end)
    end = _month_end(year + 1, end_month)
    return TimeWindow(start, end)

def _month_end(year: int, month: int) -> date:
    if month == 12:
        return date(year, 12, 31)
    return date(year, month + 1, 1) - timedelta(days=1)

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
        year = _YEAR_RE.fullmatch(text)
        if year:
            value = int(year.group(1))
            if _YEAR_MIN <= value <= _YEAR_MAX:
                return TimeWindow(date(value, 1, 1), date(value, 12, 31)), None
        decade = _DECADE_RE.fullmatch(text)
        if decade:
            start = int(decade.group(1)) * 10
            end = start + 9
            if _YEAR_MIN <= start and end <= _YEAR_MAX:
                return TimeWindow(date(start, 1, 1), date(end, 12, 31)), None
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
        compact = re.sub(r"\s+", "", text)
        date_range = _DATE_RANGE_RE.fullmatch(compact)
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
    if _YEAR_RE.fullmatch(text):
        value = int(text)
        if _YEAR_MIN <= value <= _YEAR_MAX:
            return date(value, 1, 1) if start else date(value, 12, 31)
    return _parse_iso_date(text)

def _parse_iso_date(text: str) -> date | None:
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None

def _catalog_datetime(spec: TimeSpec | None) -> str | None:
    if spec is None or spec.window is None:
        return None
    start = datetime.combine(spec.window.start, datetime.min.time(), tzinfo=timezone.utc)
    end = datetime.combine(spec.window.end, datetime.max.time().replace(microsecond=0), tzinfo=timezone.utc)
    return f"{_rfc3339(start)}/{_rfc3339(end)}"

def _scene_process_window(scene: SceneRecord) -> tuple[str, str]:
    if scene.acquisition_time is not None:
        # Product ID filters adjacent tiles/reprocessings sharing a sensing time.
        return (_rfc3339(scene.acquisition_time - timedelta(seconds=1)),
                _rfc3339(scene.acquisition_time + timedelta(seconds=2)))
    start = datetime.combine(scene.captured_on, datetime.min.time(), tzinfo=timezone.utc)
    end = datetime.combine(scene.captured_on, datetime.max.time().replace(microsecond=0), tzinfo=timezone.utc)
    return _rfc3339(start), _rfc3339(end)

def _rfc3339(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _catalog_intervals(request: SceneSearchRequest, collection: str, interval: str) -> Iterator[str]:
    if request.temporal_order is None:
        yield interval
        return
    # The Catalog API paginates but does not guarantee chronological ordering.
    # Exhaust the first eligible calendar year rather than paging through decades.
    today = datetime.now(timezone.utc).date()
    first = _COLLECTION_START[collection]
    years = range(first.year, today.year + 1)
    for year in (years if request.temporal_order == "earliest" else reversed(years)):
        start = max(first, date(year, 1, 1))
        end = min(today, date(year, 12, 31))
        yield f"{start}T00:00:00Z/{end}T23:59:59.999999Z"

def _parse_layer(raw: Any) -> str:
    if raw is None or raw == "":
        return _LAYER_SATELLITE
    if not isinstance(raw, str):
        raise SatelliteInputError("layer 必须是字符串", "unsupported_layer")
    token = raw.strip()
    semantic = _LAYER_ALIASES.get(token.lower(), _LAYER_ALIASES.get(token, token.lower()))
    if semantic != _LAYER_SATELLITE:
        raise SatelliteInputError(
            "只返回卫星光学预览，不接受其他图层",
            "unsupported_layer",
        )
    return semantic

def _parse_cloud_cover_max(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    value = _as_float(raw)
    if value is None:
        raise SatelliteInputError("cloud_cover_max 必须是数字", "invalid_area")
    if value < 0.0 or value > 100.0:
        raise SatelliteInputError("cloud_cover_max 必须在 0 到 100 之间", "invalid_area")
    return value

def _parse_resolution_m(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    value = _as_float(raw)
    if value is None or value <= 0:
        raise SatelliteInputError("resolution_m 必须是正数", "invalid_area")
    return value

def _parse_angle(raw: Any, name: str, minimum: float, maximum: float) -> float | None:
    if raw is None or raw == "":
        return None
    value = _as_float(raw)
    if value is None:
        raise SatelliteInputError(f"{name} 必须是数字", f"invalid_{name}")
    if value < minimum or value > maximum:
        raise SatelliteInputError(
            f"{name} 必须在 {minimum} 到 {maximum} 之间",
            f"invalid_{name}",
        )
    return value

def _select_collections(
    *,
    layer: str,
    time_spec: TimeSpec | None,
    resolution_m: float | None,
) -> tuple[str, ...]:
    del layer
    # landsat-tm-l2 / landsat-etm-l2 在 CDSE Catalog 上会解析成 LTML2 / LETML2
    # 并返回 HTTP 500，不能放进默认检索。1999–2012 因此没有可查询的集合。
    ranked = (
        _COLLECTION_S2,
        _COLLECTION_LANDSAT_OT,
    )
    window = time_spec.window if time_spec is not None else None
    selected: list[str] = []
    for collection in ranked:
        gsd = _COLLECTION_GSD[collection]
        if resolution_m is not None and gsd > resolution_m:
            continue
        start = _COLLECTION_START[collection]
        if window is not None and window.end < start:
            continue
        selected.append(collection)
    return tuple(selected)

def _normalize_scene(raw: dict[str, Any]) -> SceneRecord | None:
    props = raw.get("properties") if isinstance(raw.get("properties"), dict) else {}
    scene_id = _optional_str(raw.get("id") or raw.get("scene_id") or props.get("id"))
    collection = _optional_str(raw.get("collection") or props.get("collection") or _COLLECTION_S2)
    if scene_id is None or collection is None:
        return None
    timestamp = raw.get("datetime") or props.get("datetime") or props.get("captured_at")
    captured_on, acquisition = _parse_captured_at(timestamp)
    if captured_on is None:
        return None
    cloud = _as_float(
        raw.get("cloud_cover", raw.get("eo:cloud_cover", props.get("eo:cloud_cover", props.get("cloud_cover"))))
    )
    gsd = _as_float(raw.get("gsd") or raw.get("resolution_m") or props.get("gsd") or props.get("resolution_m"))
    resolution = gsd if gsd is not None else _COLLECTION_GSD.get(collection, 10.0)
    bbox = None
    raw_bbox = raw.get("bbox")
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        bbox = _bbox_from_values(list(raw_bbox))
    return SceneRecord(
        scene_id=scene_id,
        captured_at=captured_on.isoformat(),
        captured_on=captured_on,
        collection=collection,
        resolution_m=resolution,
        cloud_cover=cloud,
        bbox=bbox,
        acquisition_time=acquisition,
        geometry=raw.get("geometry"),
    )

def _parse_captured_at(raw: Any) -> tuple[date | None, datetime | None]:
    if isinstance(raw, str):
        text = raw.strip()
        if _DATE_RE.fullmatch(text):
            return _parse_iso_date(text), None
        try:
            raw = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None, None
    if isinstance(raw, datetime):
        moment = raw.astimezone(timezone.utc) if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
        return moment.date(), moment
    if isinstance(raw, date):
        return raw, None
    return None, None

def _scene_matches(
    record: SceneRecord,
    spec: TimeSpec | None,
    cloud_max: float | None,
    resolution_m: float | None,
) -> bool:
    if resolution_m is not None and record.resolution_m > resolution_m:
        return False
    if cloud_max is not None and (record.cloud_cover is None or record.cloud_cover > cloud_max):
        return False
    if spec is None or spec.window is None:
        return True
    return spec.window.start <= record.captured_on <= spec.window.end

def _select_scene(records: list[SceneRecord], spec: TimeSpec | None) -> SceneRecord | None:
    if not records:
        return None
    def cloud(item: SceneRecord) -> float:
        return item.cloud_cover if item.cloud_cover is not None else math.inf

    def acquisition(item: SceneRecord) -> datetime:
        return item.acquisition_time or datetime.combine(item.captured_on, datetime.min.time(), tzinfo=timezone.utc)

    if spec is not None and spec.earliest:
        return min(records, key=lambda item: (acquisition(item), cloud(item)))
    if spec is not None and spec.latest:
        return max(records, key=lambda item: (acquisition(item), -cloud(item)))
    return min(records, key=lambda item: (cloud(item), -item.captured_on.toordinal()))

def _apply_scene(session: SatelliteSession, record: SceneRecord) -> None:
    session.coverage = True
    session.scene_id = record.scene_id
    session.captured_at = record.captured_at
    session.resolution_m = record.resolution_m
    session.cloud_cover = record.cloud_cover
    session.collection = record.collection

def _clear_scene(session: SatelliteSession) -> None:
    session.coverage = False
    session.scene_id = None
    session.captured_at = None
    session.resolution_m = None
    session.cloud_cover = None
    session.collection = None
    session.image_id = None

def _new_session(
    ctx: RuntimeContext | None,
    *,
    provider_name: str,
    bbox: BBox,
    layer: str = _LAYER_SATELLITE,
) -> SatelliteSession:
    extras = _extras(ctx)
    extras[_SESSION_COUNTER_KEY] = int(extras.get(_SESSION_COUNTER_KEY) or 0) + 1
    session_id = f"sat_{int(extras[_SESSION_COUNTER_KEY]):04d}"
    return SatelliteSession(
        session_id=session_id,
        provider=provider_name,
        bbox=bbox,
        layer=layer,
    )

def _store_session(ctx: RuntimeContext | None, session: SatelliteSession) -> None:
    extras = _extras(ctx)
    sessions = extras.setdefault(_SESSIONS_KEY, {})
    if not isinstance(sessions, dict):
        sessions = {}
        extras[_SESSIONS_KEY] = sessions
    sessions[session.session_id] = session

def restore_runtime_context(result: dict[str, Any], ctx: RuntimeContext) -> None:
    """Rebuild a satellite session from a checkpointed public result."""

    session_id = _optional_str(result.get("session"))
    bbox = _bbox_from_mapping(result)
    if session_id is None or bbox is None:
        return
    session = SatelliteSession(
        session_id=session_id,
        provider=str(result.get("provider") or _PROVIDER_COPERNICUS),
        bbox=bbox,
        polygon=_parse_polygon(result["applied"].get("area")) if isinstance(result.get("applied"), dict) else None,
        coverage=bool(result.get("coverage", False)),
        scene_id=_optional_str(result.get("scene_id")),
        captured_at=_optional_str(result.get("captured_at")),
        resolution_m=_as_float(result.get("resolution_m")),
        cloud_cover=_as_float(result.get("cloud_cover")),
        collection=_optional_str(result.get("collection")),
        image_id=_optional_str(result.get("image_id")),
        layer=str(result.get("layer") or _LAYER_SATELLITE),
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
) -> SatelliteSession | None:
    token: Any = inputs.get("source_result")
    if token in (None, "", "$previous_tool_result"):
        if ctx is not None and ctx.previous_tool_result is not None:
            token = ctx.previous_tool_result
        elif ctx is not None and ctx.active_session:
            token = ctx.active_session
        else:
            token = None
    session = _session_from_token(token, ctx)
    if session is None and required:
        raise SatelliteInputError("找不到 source_result 对应的影像会话", "missing_input")
    return session

def _session_from_token(token: Any, ctx: RuntimeContext | None) -> SatelliteSession | None:
    extras = _extras(ctx)
    sessions = extras.get(_SESSIONS_KEY)
    if not isinstance(sessions, dict):
        sessions = {}
    if isinstance(token, SatelliteSession):
        return token
    if isinstance(token, str) and token.strip():
        found = sessions.get(token.strip())
        return found if isinstance(found, SatelliteSession) else None
    if isinstance(token, dict):
        for key in ("session", "session_id", "result_id", "source_result"):
            value = token.get(key)
            if isinstance(value, str) and value.strip() in sessions:
                found = sessions.get(value.strip())
                if isinstance(found, SatelliteSession):
                    return found
        nested = token.get("result")
        if isinstance(nested, dict):
            return _session_from_token(nested, ctx)
    return None

def _ok(
    operation: str,
    session: SatelliteSession,
    *,
    coverage: bool,
    applied: dict[str, Any],
    ctx: RuntimeContext | None,
    image_id: str | None,
    artifacts: dict[str, Any],
    available_dates: list[str] | None,
    heading: float | None,
    tilt: float | None,
) -> Observation:
    view_kind = _VIEW_NADIR_PREVIEW if operation == _OP_OBLIQUE else _VIEW_NADIR
    result: dict[str, Any] = {
        "operation": operation,
        "coverage": coverage,
        "session": session.session_id,
        "provider": session.provider,
        "collection": session.collection,
        "scene_id": session.scene_id,
        "captured_at": session.captured_at,
        "resolution_m": session.resolution_m,
        "cloud_cover": session.cloud_cover,
        "bbox": _bbox_applied(session.bbox),
        "view_kind": view_kind,
        "is_true_oblique": False,
        "applied": applied,
        "assumptions": _assumptions(operation),
    }
    if image_id is not None:
        result["image_id"] = image_id
    if operation in {_OP_RETRIEVE, _OP_CHANGE_TIME}:
        result["preview_usable"] = image_id is not None
        result["preview_status"] = "available" if image_id else ("no_valid_pixels" if coverage else "no_scene")
        if coverage and not image_id:
            result["preview_note"] = "已命中目录场景，查询范围内没有可确认来自该场景且通过质量筛选的有效像元。"
    if available_dates is not None:
        result["available_dates"] = available_dates
    if heading is not None:
        result["heading"] = heading
    if tilt is not None:
        result["tilt"] = tilt
    if ctx is not None:
        ctx.active_session = session.session_id
        ctx.active_area = {"polygon": _polygon_applied(session.polygon)} if session.polygon else _bbox_applied(session.bbox)
    return Observation(
        ok=True,
        result=_strip_forbidden(result),
        artifacts=artifacts,
        session=session.session_id,
    )

def _assumptions(operation: str) -> list[str]:
    items = list(_ASSUMPTIONS)
    if operation == _OP_OBLIQUE:
        items.append(
            "oblique_view 返回已有正射预览与 heading/tilt，不是新获得的真斜摄影，也未用 Cesium 渲染三维斜视"
        )
    return items

def _applied(
    provider: SatelliteImageryProvider,
    *,
    location: _SearchLocation,
    extra: dict[str, Any],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "provider": _provider_name(provider),
        "crs": _CRS_WGS84,
        "search_radius_m": location.radius_m,
        "bbox": _bbox_applied(location.bbox),
        "center": {"lat": location.center.lat, "lon": location.center.lon},
    }
    if location.area.applied is not None:
        payload["area"] = location.area.applied
    if location.geocode_applied:
        payload.update(location.geocode_applied)
    payload.update(extra)
    unsupported: dict[str, Any] = {}
    if location.area.unsupported is not None:
        unsupported["area"] = location.area.unsupported
    if unsupported:
        payload["unsupported"] = unsupported
    return payload

def _reject_removed_inputs(inputs: dict[str, Any]) -> None:
    """provider / layer 已从合同删除；传入非 Copernicus 卫星光学时直接拒绝。"""

    _reject_unsupported_provider(inputs.get("provider"))
    if inputs.get("layer") not in (None, ""):
        _parse_layer(inputs.get("layer"))

def _reject_unsupported_provider(raw: Any) -> None:
    if raw is None or raw == "":
        return
    if not isinstance(raw, str):
        raise SatelliteInputError("provider 必须是字符串", "unsupported_provider")
    name = raw.strip().lower()
    if name in _COPERNICUS_ALIASES:
        return
    raise EngineUnavailableError(
        "只使用 Copernicus，不接受其他影像服务",
        "unsupported_provider",
    )

def _resolve_provider(ctx: RuntimeContext | None) -> SatelliteImageryProvider:
    extras = _extras(ctx)
    injected = extras.get("satellite_imagery_query_provider")
    if injected is not None:
        if not isinstance(injected, SatelliteImageryProvider):
            raise EngineUnavailableError(
                "satellite_imagery_query_provider 必须提供 search_scenes/fetch_preview",
            )
        return injected
    _load_dotenv()
    if not _allow_real_api():
        raise EngineUnavailableError("ALLOW_REAL_TOOL_API=false，禁止调用真实卫星影像 API")
    name = _env_value("SATELLITE_PROVIDER", _PROVIDER_COPERNICUS).lower()
    if name not in _COPERNICUS_ALIASES:
        raise EngineUnavailableError(f"未知 SATELLITE_PROVIDER: {name}")
    resources = extras.get("_mcp_resources")
    if resources is None:
        return _build_copernicus_provider()
    if _MCP_PROVIDER_KEY not in extras:
        provider = _build_copernicus_provider()
        extras[_MCP_PROVIDER_KEY] = provider
        resources.callback(extras.pop, _MCP_PROVIDER_KEY, None)
        resources.callback(provider.close)
    return extras[_MCP_PROVIDER_KEY]

def _build_copernicus_provider() -> CopernicusProvider:
    client_id = os.environ.get("COPERNICUS_CLIENT_ID", "").strip()
    client_secret = os.environ.get("COPERNICUS_CLIENT_SECRET", "").strip()
    if not client_id:
        raise EngineUnavailableError("未配置 COPERNICUS_CLIENT_ID")
    if not client_secret:
        raise EngineUnavailableError("未配置 COPERNICUS_CLIENT_SECRET")
    width, height = _preview_size()
    return CopernicusProvider(
        client_id=client_id,
        client_secret=client_secret,
        catalog_endpoint=_env_value("COPERNICUS_CATALOG_ENDPOINT", _DEFAULT_CATALOG),
        process_endpoint=_env_value("COPERNICUS_PROCESS_ENDPOINT", _DEFAULT_PROCESS),
        token_endpoint=_env_value("COPERNICUS_TOKEN_ENDPOINT", _DEFAULT_TOKEN),
        timeout_sec=_env_timeout("COPERNICUS_TIMEOUT_SEC"),
        user_agent=_env_value("COPERNICUS_USER_AGENT", _DEFAULT_UA),
        preview_width=width,
        preview_height=height,
    )

def _provider_name(provider: SatelliteImageryProvider) -> str:
    return str(getattr(provider, "name", "injected"))

def _search_radius() -> int:
    parsed = _as_int(os.environ.get("SATELLITE_SEARCH_RADIUS_M", "").strip())
    if parsed is None:
        return _DEFAULT_SEARCH_RADIUS_M
    return max(_SEARCH_RADIUS_MIN, min(_SEARCH_RADIUS_MAX, parsed))

def _preview_size() -> tuple[int, int]:
    return _preview_width(), _preview_height()

def _preview_width() -> int:
    parsed = _as_int(os.environ.get("SATELLITE_PREVIEW_WIDTH", "").strip())
    if parsed is None or parsed <= 0:
        return _DEFAULT_PREVIEW_WIDTH
    return parsed

def _preview_height() -> int:
    parsed = _as_int(os.environ.get("SATELLITE_PREVIEW_HEIGHT", "").strip())
    if parsed is None or parsed <= 0:
        return _DEFAULT_PREVIEW_HEIGHT
    return parsed

def _scene_limit() -> int:
    parsed = _as_int(os.environ.get("SATELLITE_SCENE_LIMIT", "").strip())
    if parsed is None:
        return _DEFAULT_SCENE_LIMIT
    return max(_LIMIT_MIN, min(_LIMIT_MAX, parsed))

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

def _http_bytes(
    url: str,
    *,
    method: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout_sec: float,
    error_prefix: str,
    data_session: requests.Session | None = None,
) -> bytes:
    """目录检索可重放；获取令牌和计费预览仅在确认尚未发送时重连。"""

    if not url:
        raise EngineUnavailableError(f"{error_prefix} 缺少 URL")
    control = current_call.get()
    stage = _HTTP_STAGES.get(error_prefix)
    if control:
        control.provider_stage = stage
    deadline = time.monotonic() + timeout_sec
    if control and control.deadline is not None:
        deadline = min(deadline, control.deadline)
    diagnostics = {"provider": _PROVIDER_COPERNICUS, "stage": stage,
                   "endpoint_host": urllib.parse.urlsplit(url).hostname, "retry_count": 0}
    previous_error = None
    for attempt in range(_HTTP_ATTEMPTS):
        if control and (stopped := control.stop_reason()):
            raise EngineUnavailableError(*stopped, diagnostics=diagnostics)
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise EngineUnavailableError(f"{error_prefix} 超时", "timeout", diagnostics=diagnostics)
        if previous_error and control:
            control.record_retry(previous_error)
        diagnostics.update(retry_count=attempt, transport_stage="before_headers")
        request = None
        try:
            if data_session is None:
                request = urllib.request.Request(url, data=body, method=method)
                for key, value in headers.items():
                    request.add_unredirected_header(key, value)
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    diagnostics["transport_stage"] = "read_body"
                    payload = bytes(response.read())
            else:
                with data_session.request(
                    method, url, headers=headers, data=body, timeout=timeout,
                    stream=True, allow_redirects=False,
                ) as response:
                    if not 200 <= response.status_code < 300:
                        raise _http_status_error(error_prefix, response.status_code, diagnostics)
                    diagnostics["transport_stage"] = "read_body"
                    chunks = []
                    for chunk in response.iter_content(chunk_size=64 * 1024):
                        if control and (stopped := control.stop_reason()):
                            raise EngineUnavailableError(*stopped, diagnostics=diagnostics)
                        if time.monotonic() >= deadline:
                            raise EngineUnavailableError(f"{error_prefix} 超时", "timeout", diagnostics=diagnostics)
                        chunks.append(chunk)
                    payload = b"".join(chunks)
            if control and (stopped := control.stop_reason()):
                raise EngineUnavailableError(*stopped, diagnostics=diagnostics)
            if time.monotonic() >= deadline:
                raise EngineUnavailableError(f"{error_prefix} 超时", "timeout", diagnostics=diagnostics)
            return payload
        except urllib.error.HTTPError as exc:
            exc.close()
            raise _http_status_error(error_prefix, exc.code, diagnostics) from None
        except (OSError, http.client.HTTPException) as exc:
            code, detail = _classify_satellite_transport(exc)
            transient = code in {"timeout", "tls_eof", "remote_disconnected", "dns_resolution_failed", "connection_refused", "connect_failed"}
            if not transient or attempt + 1 >= _HTTP_ATTEMPTS:
                raise EngineUnavailableError(f"{error_prefix}：{detail}", code, diagnostics=diagnostics) from None
            if stage != "catalog" and (diagnostics["transport_stage"] == "read_body" or getattr(request, "redirect_dict", None)
                                       or not _confirmed_before_send(exc)):
                raise EngineUnavailableError(f"{error_prefix}：{detail}", code, diagnostics=diagnostics) from None
            previous_error = {**diagnostics, "error_code": code}
            delay = min(0.25 * (attempt + 1), max(0.0, deadline - time.monotonic()))
            (control.cancelled.wait if control else time.sleep)(delay)
    raise AssertionError("Copernicus request loop ended without a response")

def _http_status_error(error_prefix: str, status: int, diagnostics: dict[str, Any]) -> EngineUnavailableError:
    code = {401: "authentication_failed", 403: "permission_denied", 429: "rate_limited"}.get(status, "provider_error")
    return EngineUnavailableError(f"{error_prefix} HTTP {status}", code,
                                  diagnostics={**diagnostics, "transport_stage": "response", "http_status": status})


def _request_causes(exc: BaseException) -> Iterator[BaseException]:
    """Walk requests and urllib3 exceptions without serializing request details."""
    pending: list[BaseException] = [exc]
    seen: set[int] = set()
    while pending:
        cause = pending.pop()
        if id(cause) in seen:
            continue
        seen.add(id(cause))
        yield cause
        pending.extend(
            item for item in (cause.__cause__, getattr(cause, "reason", None), *cause.args)
            if isinstance(item, BaseException)
        )


def _confirmed_before_send(exc: BaseException) -> bool:
    if not isinstance(exc, requests.exceptions.RequestException):
        return failed_before_send(exc)
    for cause in _request_causes(exc):
        if isinstance(cause, (requests.exceptions.ConnectTimeout, ConnectTimeoutError)) or failed_before_send(cause):
            return True
        trace = cause.__traceback__
        while trace:
            frame = trace.tb_frame
            if frame.f_globals.get("__name__") == "urllib3.connection" and frame.f_code.co_name == "connect":
                return True
            trace = trace.tb_next
    return False


def _classify_satellite_transport(exc: OSError | http.client.HTTPException) -> tuple[str, str]:
    if not isinstance(exc, requests.exceptions.RequestException):
        return classify_network_error(exc)
    if isinstance(exc, requests.exceptions.Timeout):
        return classify_network_error(TimeoutError())
    connect_failed = False
    for cause in _request_causes(exc):
        if isinstance(cause, ReadTimeoutError):
            return classify_network_error(TimeoutError())
        code, detail = classify_network_error(cause)
        if code != "network_error":
            return code, detail
        if isinstance(cause, ConnectTimeoutError) and not isinstance(cause, NewConnectionError):
            return classify_network_error(TimeoutError())
        if isinstance(cause, NewConnectionError):
            connect_failed = True
    if connect_failed:
        return "connect_failed", "无法建立连接"
    if isinstance(exc, requests.exceptions.SSLError):
        return "tls_error", "TLS 协议错误"
    return classify_network_error(exc)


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

def _fail(message: str, error_code: str, diagnostics: dict[str, Any] | None = None) -> Observation:
    return Observation(ok=False, result=None, error=message, error_code=error_code, diagnostics=diagnostics)
