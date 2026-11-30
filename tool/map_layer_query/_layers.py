"""map_layer_query 共享执行器：默认 terrestris OSM WMS，可选自建 GeoServer WFS。"""

from __future__ import annotations

import base64
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from http.client import HTTPException, IncompleteRead
from io import BytesIO
from struct import error as StructError
from typing import Any, Callable, Protocol, TypeVar, runtime_checkable
from uuid import uuid4

from PIL import Image
from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError
from shapely.errors import ShapelyError
from shapely.geometry import Point, Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as transform_geometry

from tool._call_control import CallControl, current_call
from tool._gate import allow_real_api as _allow_real_api
from tool._gate import load_tool_dotenv as _load_dotenv
from tool._local_geometry import local_projector, projection_center, unwrap_longitudes
from tool._network_errors import classify_network_error
from tool.contract import Observation, RuntimeContext, declared_inputs
from tool.runtime.image_store import put_image
from tool.runtime.result_store import store_result

_PROVIDER_WMS = "wms"
_PROVIDER_TERRESTRIS = "terrestris"
_PROVIDER_ALIASES = frozenset({"wms", "geoserver", "ogc"})
_TERRESTRIS_ALIASES = frozenset({"terrestris", "osm-wms", "osm_wms"})
_KNOWN_PROVIDERS = _PROVIDER_ALIASES | _TERRESTRIS_ALIASES
# 公开 OSM 底图服务，端点可由 MAP_LAYER_WMS_ENDPOINT 覆盖。
_DEFAULT_TERRESTRIS_WMS_ENDPOINT = "https://ows.terrestris.de/osm/service"
_TERRESTRIS_WMS_LAYERS: dict[str, str] = {
    "roads": "OSM-WMS",
    "terrain": "SRTM30-Colored-Hillshade",
}
_DEFAULT_TIMEOUT_SEC = 30.0
MAP_LAYER_TIMEOUT_MESSAGE = "地图图层查询已达到总时间预算"
_MAP_RETRY_DELAY_SEC = 0.25
_Decoded = TypeVar("_Decoded")
_DEFAULT_WMS_VERSION = "1.3.0"
_DEFAULT_WFS_VERSION = "2.0.0"
_DEFAULT_CRS = "EPSG:4326"
_DEFAULT_WIDTH = 800
_DEFAULT_HEIGHT = 600
_PLACE_NAME_RADIUS_M = 10_000
_DEFAULT_MAX_FEATURES = 200
_DEFAULT_UA = "geoagent-dataset/1.0 (map_layer_query; local)"
_MIN_EARTH_CURVATURE_RADIUS_M = 6_335_439.0
_VECTOR_LAYERS = frozenset({"hydrology", "administrative", "roads"})
_HISTORICAL_LAYER = "historical_map"
_LAYER_ALIASES: dict[str, str] = {
    "hydrology": "hydrology",
    "water": "hydrology",
    "waters": "hydrology",
    "hydro": "hydrology",
    "river": "hydrology",
    "rivers": "hydrology",
    "水系": "hydrology",
    "河流": "hydrology",
    "terrain": "terrain",
    "dem": "terrain",
    "hillshade": "terrain",
    "elevation": "terrain",
    "地形": "terrain",
    "administrative": "administrative",
    "admin": "administrative",
    "boundary": "administrative",
    "boundaries": "administrative",
    "行政区": "administrative",
    "行政边界": "administrative",
    "roads": "roads",
    "road": "roads",
    "道路": "roads",
    "historical_map": "historical_map",
    "historical": "historical_map",
    "history": "historical_map",
    "历史地图": "historical_map",
    "历史底图": "historical_map",
}
_SEMANTIC_HINTS: dict[str, tuple[str, ...]] = {
    "hydrology": ("hydrology", "hydro", "water", "river", "水系", "河流"),
    "terrain": ("terrain", "dem", "hillshade", "elevation", "地形"),
    "administrative": ("administrative", "admin", "boundary", "行政区", "行政"),
    "roads": ("road", "transport", "道路"),
    "historical_map": ("historical", "history", "archive", "历史"),
}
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
_IMAGE_ASSUMPTION = (
    "WMS 图片不能用于量距、相交或空间筛选，也不得从截图读出精确坐标"
)
_VECTOR_ASSUMPTION = "需要可计算几何时使用本步 WFS 矢量，或改用 osm_query"
_CRS_ASSUMPTION = "当前后端未做坐标系转换"
_NO_SESSION_ASSUMPTION = "本步只返回图层，未打开街景或地图会话"
_TERRESTRIS_ROADS_ASSUMPTION = (
    "默认 terrestris 公开 OSM WMS：roads 映射为综合底图 OSM-WMS，不是单独路网矢量"
)
_TERRESTRIS_COVERAGE_ASSUMPTION = (
    "terrestris 无独立水系、行政边界或历史地图图层，也无 WFS；专题分层请自建 WMS 或改用 osm_query"
)

class LayerInputError(Exception):
    """area / layers / time_range 无法按合同解析。"""

    def __init__(
        self, message: str, error_code: str, *, diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.diagnostics = diagnostics

class EngineUnavailableError(Exception):
    """真实图层服务未配置、被闸门拒绝或调用失败。"""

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

    def parts(self) -> tuple[BBox, ...]:
        if self.west <= self.east:
            return (self,)
        return tuple(BBox(w, self.south, e, self.north)
                     for w, e in ((self.west, 180.), (-180., self.east)) if w < e)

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
class LayerRequest:
    """组装后的图层加载请求。"""

    layers: tuple[str, ...]
    bbox: BBox | None
    area_text: str | None = None
    time_range: str | None = None
    crs: str = _DEFAULT_CRS
    width: int = _DEFAULT_WIDTH
    height: int = _DEFAULT_HEIGHT
    max_features: int = _DEFAULT_MAX_FEATURES
    area: ParsedArea | None = None

@dataclass(frozen=True)
class TimeDimension:
    nearest: bool
    values: frozenset[str]

    def data_date(self, requested: str) -> str | None:
        if requested.lower() == "current" or "/" in requested or "," in requested:
            return None
        if self.nearest and requested not in self.values:
            return None
        return requested

@dataclass
class Capabilities:
    """WMS GetCapabilities 解析结果。"""

    layers: dict[str, str] = field(default_factory=dict)
    timed: dict[str, TimeDimension] = field(default_factory=dict)

@dataclass
class _OgcLoad:
    deadline: float
    recovered: list[dict[str, Any]] = field(default_factory=list)

@runtime_checkable
class MapLayerProvider(Protocol):
    """可注入的图层后端；测试用 extras['map_layer_query_provider'] 替换。"""

    def load(self, request: LayerRequest) -> dict[str, Any]:
        """加载图层，返回可归一化的 JSON 对象。"""

class OgcWmsProvider:
    """OGC WMS GetMap 适配器，可选同一 GeoServer 的 WFS GetFeature。"""

    name = _PROVIDER_WMS
    crs = _DEFAULT_CRS

    def __init__(
        self,
        *,
        wms_endpoint: str,
        wfs_endpoint: str | None = None,
        wms_version: str = _DEFAULT_WMS_VERSION,
        wfs_version: str = _DEFAULT_WFS_VERSION,
        crs: str = _DEFAULT_CRS,
        layer_mapping: dict[str, str] | None = None,
        wfs_mapping: dict[str, str] | None = None,
        user: str | None = None,
        password: str | None = None,
        timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
        user_agent: str = _DEFAULT_UA,
        width: int = _DEFAULT_WIDTH,
        height: int = _DEFAULT_HEIGHT,
        max_features: int = _DEFAULT_MAX_FEATURES,
        name: str = _PROVIDER_WMS,
        strict_mapping: bool = False,
        supports_time: bool = True,
    ) -> None:
        self.name = name
        self._wms_endpoint = wms_endpoint.rstrip("/")
        self._wfs_endpoint = wfs_endpoint.rstrip("/") if wfs_endpoint else None
        self._wms_version = wms_version
        self._wfs_version = wfs_version
        self.crs = crs
        self._layer_mapping = dict(layer_mapping or {})
        self._wfs_mapping = dict(wfs_mapping or {})
        self._user = user
        self._password = password
        self._timeout_sec = timeout_sec
        self._user_agent = user_agent
        self._width = width
        self._height = height
        self._max_features = max_features
        self._strict_mapping = strict_mapping
        self._supports_time = supports_time
        self._capabilities: Capabilities | None = None

    def load(self, request: LayerRequest) -> dict[str, Any]:
        if request.bbox is None:
            raise LayerInputError(
                "WMS 需要 bbox 或中心点加半径；纯地名请先 geocode",
                "missing_input",
            )
        state = _OgcLoad(time.monotonic() + self._timeout_sec)
        mapping = self._resolve_mapping(request.layers, state)
        layers_out: list[dict[str, Any]] = []
        for semantic, wms_name in mapping.items():
            dimension = None
            if request.time_range and self._supports_time:
                dimension = self._capabilities_catalog(state).timed.get(wms_name)
            image = self._get_map(wms_name, request, state, semantic, apply_time=dimension is not None)
            layers_out.append(
                {
                    "name": semantic,
                    "provider_layer": wms_name,
                    "representation": "image",
                    "image": image,
                    "data_date": dimension.data_date(request.time_range) if dimension is not None else None,
                    "requested_time": request.time_range if dimension is not None else None,
                    "crs": request.crs,
                }
            )
            if self._wfs_endpoint and semantic in _VECTOR_LAYERS:
                features = self._get_feature(wms_name, request, state, semantic)
                layers_out.append(
                    {
                        "name": semantic,
                        "provider_layer": self._wfs_layer_name(semantic, wms_name),
                        "representation": "vector",
                        "features": features,
                        "crs": _DEFAULT_CRS,
                        "data_date": None,  # This GetFeature request has no temporal filter.
                    }
                )
        payload: dict[str, Any] = {
            "layers": layers_out,
            "bbox": _bbox_applied(request.bbox, _DEFAULT_CRS),
            "crs": request.crs,
            "wms_version": self._wms_version,
            "layer_mapping": mapping,
            "width": request.width,
            "height": request.height,
        }
        if request.time_range:
            unsupported = [row for row in layers_out if not row.get("requested_time")]
            if all(row["data_date"] is not None for row in layers_out):
                payload["time"] = request.time_range
            if any(row.get("requested_time") and row["data_date"] is None for row in layers_out):
                payload["requested_time"] = request.time_range
            if len(unsupported) == len(layers_out):
                payload["unsupported_time"] = request.time_range
            elif unsupported:
                payload["unsupported_time_layers"] = [
                    {"name": row["name"], "representation": row["representation"]} for row in unsupported
                ]
        if state.recovered:
            diagnostics = state.recovered[-1].copy()
            diagnostics.pop("error_code")
            diagnostics.update(retry_count=len(state.recovered), attempts=state.recovered)
            payload["diagnostics"] = diagnostics
        return payload

    def _resolve_mapping(self, layers: tuple[str, ...], state: _OgcLoad) -> dict[str, str]:
        catalog = dict(self._layer_mapping)
        if not catalog and not self._strict_mapping:
            catalog.update(self._capabilities_catalog(state).layers)
        resolved: dict[str, str] = {}
        missing: list[str] = []
        for semantic in layers:
            mapped = catalog.get(semantic)
            if not mapped and not self._strict_mapping:
                mapped = self._match_hint(semantic, catalog)
            if not mapped:
                missing.append(semantic)
                continue
            resolved[semantic] = mapped
        if missing:
            raise LayerInputError(self._missing_layer_message(missing), "unsupported_layer", diagnostics={
                "provider": self.name, "stage": "resolve_layer", "layer": missing[0], "retry_count": 0,
            })
        return resolved

    def _missing_layer_message(self, missing: list[str]) -> str:
        joined = ", ".join(missing)
        if self.name in _TERRESTRIS_ALIASES:
            return (
                "terrestris OSM-WMS 只提供 roads→OSM-WMS（综合底图）和 "
                "terrain→SRTM30-Colored-Hillshade；"
                f"不支持独立水系、行政区或历史地图: {joined}"
            )
        return f"图层无法映射: {joined}"

    def _match_hint(self, semantic: str, catalog: dict[str, str]) -> str | None:
        hints = _SEMANTIC_HINTS.get(semantic, (semantic,))
        for _key, wms_name in catalog.items():
            haystack = f"{_key} {wms_name}".lower()
            if any(hint.lower() in haystack for hint in hints):
                return wms_name
        for wms_name in catalog.values():
            haystack = wms_name.lower()
            if any(hint.lower() in haystack for hint in hints):
                return wms_name
        return None

    def _capabilities_catalog(self, state: _OgcLoad) -> Capabilities:
        if self._capabilities is not None:
            return self._capabilities
        params = {
            "SERVICE": "WMS",
            "REQUEST": "GetCapabilities",
            "VERSION": self._wms_version,
        }
        caps = self._http(self._wms_endpoint, params, state, "get_capabilities", _parse_capabilities)
        self._capabilities = caps
        return caps

    def _get_map(self, wms_name: str, request: LayerRequest, state: _OgcLoad,
                 semantic: str, *, apply_time: bool) -> Image.Image:
        assert request.bbox is not None
        if request.bbox.west > request.bbox.east:
            pieces = request.bbox.parts()
            if not pieces or request.width < len(pieces):
                raise LayerInputError("跨日界线图层范围或图像宽度无效", "invalid_area")
            if request.crs.upper() not in {"EPSG:4326", "OGC:CRS84", "CRS:84", "EPSG:3857"}:
                raise LayerInputError("当前投影不支持拼接跨日界线的地图", "unsupported_crs")
            span = sum(part.east - part.west for part in pieces)
            image = Image.new("RGBA", (request.width, request.height))
            x = 0
            for idx, part in enumerate(pieces):
                width = request.width - x if idx + 1 == len(pieces) else max(1, min(
                    request.width - 1, round(request.width * (part.east - part.west) / span)))
                tile = self._get_map(wms_name, replace(request, bbox=part, width=width), state, semantic,
                                     apply_time=apply_time)
                image.paste(tile.convert("RGBA"), (x, 0))
                x += width
            return image
        params: dict[str, str] = {
            "SERVICE": "WMS",
            "REQUEST": "GetMap",
            "VERSION": self._wms_version,
            "LAYERS": wms_name,
            "STYLES": "",
            "FORMAT": "image/png",
            "TRANSPARENT": "TRUE",
            "WIDTH": str(request.width),
            "HEIGHT": str(request.height),
            "BBOX": _wms_bbox(request.bbox, request.crs, self._wms_version),
        }
        if self._wms_version.startswith("1.3"):
            params["CRS"] = request.crs
        else:
            params["SRS"] = request.crs
        if apply_time and request.time_range:
            params["TIME"] = request.time_range
        return self._http(self._wms_endpoint, params, state, "get_map",
                          lambda raw: _decode_map(raw, (request.width, request.height)), semantic)

    def _get_feature(self, wms_name: str, request: LayerRequest, state: _OgcLoad, semantic: str) -> dict[str, Any]:
        assert self._wfs_endpoint is not None
        assert request.bbox is not None
        type_name = self._wfs_layer_name(semantic, wms_name)
        bbox = request.bbox
        params: dict[str, str] = {
            "SERVICE": "WFS",
            "REQUEST": "GetFeature",
            "VERSION": self._wfs_version,
            "OUTPUTFORMAT": "application/json",
            "BBOX": f"{bbox.west},{bbox.south},{bbox.east},{bbox.north},{_DEFAULT_CRS}",
            "SRSNAME": _DEFAULT_CRS,
        }
        if self._wfs_version.startswith("2"):
            params["TYPENAMES"] = type_name
            params["COUNT"] = str(request.max_features)
        else:
            params["TYPENAME"] = type_name
            params["MAXFEATURES"] = str(request.max_features)
        matches = _wfs_area_predicate(request.area)
        parts = bbox.parts()
        kept: list[dict[str, Any]] = []
        seen: set[str] = set()
        for part in parts:
            params["BBOX"] = f"{part.west},{part.south},{part.east},{part.north},{_DEFAULT_CRS}"
            single_page = self._collect_wfs_page_matches(params, state, semantic, matches, request.max_features,
                                                         kept, seen if len(parts) > 1 else None)
            if matches is None and len(parts) == 1 and single_page is not None:
                return single_page
            if len(kept) == request.max_features:
                break
        return {"type": "FeatureCollection", "features": kept}

    def _collect_wfs_page_matches(self, params: dict[str, str], state: _OgcLoad, semantic: str,
                                  matches: Callable[[BaseGeometry], bool] | None, limit: int,
                                  kept: list[dict[str, Any]], seen: set[str] | None) -> dict[str, Any] | None:
        assert self._wfs_endpoint
        offset = 0
        previous = None
        page_params = params
        requested = set()
        while len(kept) < limit:
            position = tuple(sorted(page_params.items()))
            if position in requested:
                raise EngineUnavailableError("WFS 返回循环分页链接", "invalid_response",
                                             diagnostics={"stage": "get_feature", "layer": semantic})
            requested.add(position)
            page = self._http(self._wfs_endpoint, page_params, state, "get_feature", _decode_features, semantic)
            rows = page["features"]
            if rows and rows == previous:
                raise EngineUnavailableError("WFS 分页重复，无法确认查询范围内的要素", "invalid_response",
                                             diagnostics={"stage": "get_feature", "layer": semantic})
            previous = rows
            try:
                for row in rows:
                    if matches and (row.get("geometry") is None or not matches(shape(row["geometry"]))):
                        continue
                    if seen is not None:
                        key = json.dumps(row.get("id") if row.get("id") is not None else row, sort_keys=True)
                        if key in seen:
                            continue
                        seen.add(key)
                    kept.append(row)
                    if len(kept) == limit:
                        break
            except (ValueError, KeyError, TypeError, AttributeError, ShapelyError, ProjError) as exc:
                raise EngineUnavailableError("WFS 返回的几何无法用于范围筛选", "invalid_response",
                                             diagnostics={"stage": "get_feature", "layer": semantic}) from exc
            if len(kept) == limit:
                break
            offset += len(rows)
            link = _wfs_next_href(page)
            if link:
                page_params = _wfs_link_params(self._wfs_endpoint, params, link, semantic)
                continue
            if not rows:
                break
            total = str(page.get("numberMatched", page.get("totalFeatures", "")))
            if total.isdigit():
                if offset >= int(total):
                    break
            elif len(rows) < limit and not page.get("next"):
                break
            page_params = {**params, "STARTINDEX": str(offset)}
        return page if len(requested) == 1 else None

    def _wfs_layer_name(self, semantic: str, wms_name: str) -> str:
        return self._wfs_mapping.get(semantic) or wms_name

    def _http(self, endpoint: str, params: dict[str, str], state: _OgcLoad, stage: str,
              decode: Callable[[bytes], _Decoded], layer: str | None = None) -> _Decoded:
        url = _append_query(endpoint, urllib.parse.urlencode(params))
        request = urllib.request.Request(url, method="GET")
        request.add_header("Accept", "*/*")
        request.add_header("User-Agent", self._user_agent)
        if self._user and self._password:
            token = base64.b64encode(f"{self._user}:{self._password}".encode()).decode("ascii")
            request.add_header("Authorization", f"Basic {token}")
        prefix = f"{params['SERVICE']} {params['REQUEST']}"
        diagnostics: dict[str, Any] = {
            "provider": self.name, "stage": stage, "endpoint_host": urllib.parse.urlsplit(endpoint).hostname,
            "retry_count": 0, "transport_stage": "before_headers",
        }
        if layer:
            diagnostics["layer"] = layer
        control = current_call.get()
        deadline = state.deadline
        if control and control.deadline is not None:
            deadline = min(deadline, control.deadline)

        def remaining() -> float:
            seconds = deadline - time.monotonic()
            stop = control.stop_reason() if control else None
            if stop or seconds <= 0:
                message, code = stop or (MAP_LAYER_TIMEOUT_MESSAGE, "timeout")
                raise EngineUnavailableError(message, code, diagnostics=diagnostics.copy())
            return seconds

        first_failure = None
        for attempt in (0, 1):
            timeout = remaining()
            diagnostics.update(retry_count=attempt, transport_stage="before_headers")
            if control:
                control.progress_diagnostics = diagnostics.copy()
                if first_failure is not None:
                    control.record_retry(first_failure)
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    diagnostics["transport_stage"] = "read_body"
                    if control:
                        control.progress_diagnostics = diagnostics.copy()
                    raw = _read_ogc_response(response, remaining)
                result = decode(raw)
                remaining()
                if first_failure:
                    state.recovered.append(first_failure)
                return result
            except urllib.error.HTTPError as exc:
                exc.close()
                raise EngineUnavailableError(f"{prefix} HTTP {exc.code}", "provider_error",
                                            diagnostics={**diagnostics, "http_status": exc.code}) from None
            except (OSError, HTTPException) as exc:
                remaining()
                code, message = classify_network_error(exc)
                if attempt or code not in {"tls_eof", "remote_disconnected"}:
                    raise EngineUnavailableError(f"{prefix}：{message}", code, diagnostics=diagnostics.copy()) from None
                first_failure = {**diagnostics, "error_code": code}
                diagnostics["attempts"] = [first_failure]
                if control:
                    control.progress_diagnostics = diagnostics.copy()
            except EngineUnavailableError as exc:
                exc.diagnostics.update(diagnostics)
                raise

            delay = min(_MAP_RETRY_DELAY_SEC, remaining())
            if control:
                control.cancelled.wait(delay)
            else:
                time.sleep(delay)


def _read_ogc_response(response: Any, remaining: Callable[[], float]) -> bytes:
    expected = getattr(response, "length", None)
    # HTTPResponse.read1 performs at most one buffered read; recheck the common
    # budget between chunks so that a slow stream cannot reset its timeout.
    if hasattr(response, "read1"):
        body = bytearray()
        while True:
            timeout = remaining()
            sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
            if sock is not None:
                sock.settimeout(timeout)
            chunk = response.read1(65536)
            if not chunk:
                break
            body.extend(chunk)
    else:
        body = response.read()
    if expected is not None and len(body) < expected:
        raise IncompleteRead(b"", expected - len(body))
    remaining()
    return bytes(body)


def _decode_map(raw: bytes, expected_size: tuple[int, int]) -> Image.Image:
    if _looks_like_xml(raw):
        _parse_ogc_xml(raw, "WMS GetMap")
    signature = b"\x89PNG\r\n\x1a\n"
    if len(raw) >= 4 and len(raw) < len(signature) and signature.startswith(raw):
        raise IncompleteRead(b"", len(signature) - len(raw))
    if not raw.startswith(signature):
        raise EngineUnavailableError("WMS GetMap 回执不是 PNG 图像", "invalid_response")
    # Pillow can display a truncated PNG if all pixel data preceded the cut.
    # Walk chunk lengths to require the complete IEND even for a chunked HTTP response.
    offset = 8
    while offset + 12 <= len(raw):
        size = int.from_bytes(raw[offset:offset + 4], "big")
        kind = raw[offset + 4:offset + 8]
        offset += size + 12
        if offset > len(raw):
            raise IncompleteRead(b"", offset - len(raw))
        if kind == b"IEND":
            break
    else:
        raise IncompleteRead(b"")
    try:
        image = Image.open(BytesIO(raw))
        if image.size != expected_size:
            raise EngineUnavailableError(f"WMS 图像尺寸 {image.size} 与请求 {expected_size} 不一致", "invalid_response")
        image.load()
        return image
    except (OSError, SyntaxError, ValueError, StructError, Image.DecompressionBombError):
        raise EngineUnavailableError("WMS GetMap 回执的 PNG 图像无法解码", "invalid_response") from None


def _wfs_next_href(page: dict[str, Any]) -> str | None:
    link = page.get("next")
    if isinstance(link, dict):
        link = link.get("href")
    if isinstance(link, str) and link:
        return link
    links = page.get("links")
    if isinstance(links, list):
        for item in links:
            if isinstance(item, dict) and item.get("rel") == "next" and isinstance(item.get("href"), str):
                return item["href"]
    return None


def _wfs_link_params(endpoint: str, params: dict[str, str], link: str, semantic: str) -> dict[str, str]:
    # Read continuation parameters only. Keep the endpoint, credentials, query area and layer of this call.
    try:
        target = urllib.parse.urlsplit(urllib.parse.urljoin(endpoint, link))
        base = urllib.parse.urlsplit(endpoint)
        if (target.scheme, target.netloc.lower(), target.path) != (base.scheme, base.netloc.lower(), base.path):
            raise ValueError
        fixed = {key.lower() for key in params}
        fixed.update(key.lower() for key, _ in urllib.parse.parse_qsl(base.query))
        continuation = {("STARTINDEX" if key.lower() == "startindex" else key): value
                        for key, value in urllib.parse.parse_qsl(target.query) if key.lower() not in fixed}
        if not continuation:
            raise ValueError
    except ValueError:
        raise EngineUnavailableError("WFS 下一页链接缺少可用的本端点分页参数", "invalid_response",
                                     diagnostics={"stage": "get_feature", "layer": semantic}) from None
    return {**params, **continuation}


def _decode_features(raw: bytes) -> dict[str, Any]:
    if _looks_like_xml(raw):
        _parse_ogc_xml(raw, "WFS GetFeature")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise EngineUnavailableError("WFS GetFeature 回执不是 JSON", "invalid_response") from None
    if (not isinstance(payload, dict) or payload.get("type") != "FeatureCollection"
            or not isinstance(payload.get("features"), list)):
        raise EngineUnavailableError("WFS GetFeature 未返回 GeoJSON FeatureCollection", "invalid_response")
    if any(not isinstance(row, dict) or row.get("type") != "Feature" for row in payload["features"]):
        raise EngineUnavailableError("WFS GetFeature 包含无效 GeoJSON 要素", "invalid_response")
    return payload

def map_layer_timeout_sec() -> float:
    _load_dotenv()
    return _env_timeout("MAP_LAYER_TIMEOUT_SEC")


def execute_load_layer(
    *,
    purpose: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
) -> Observation:
    """按范围加载图层，地名解析和各图层的请求共用一次调用的时间预算。"""

    parent = current_call.get()
    deadline = time.monotonic() + map_layer_timeout_sec()
    if parent and parent.deadline is not None and parent.deadline <= deadline:
        control = parent
    else:
        control = CallControl(deadline=deadline, timeout_message=MAP_LAYER_TIMEOUT_MESSAGE)
        if parent:
            control.cancelled = parent.cancelled
    token = current_call.set(control)
    try:
        if reason := control.stop_reason():
            return _fail(*reason)
        inputs = declared_inputs(inputs, "area", "layers", "time_range", "provider")
        _reject_unsupported_provider(inputs.get("provider"))
        layers = _parse_layers(inputs.get("layers"))
        if not layers:
            raise LayerInputError("缺少必填输入 layers", "missing_input")
        area_raw = _resolve_area(inputs.get("area"), ctx)
        if area_raw is None or area_raw == "":
            raise LayerInputError("缺少必填输入 area", "missing_input")
        area = _parse_area(area_raw)
        if (
            area.bbox is None
            and area.center is None
            and area.polygon is None
            and not area.text
        ):
            raise LayerInputError("area 无法解析为范围", "invalid_area")
        time_range = _parse_time_range(inputs.get("time_range"))
        bbox = _bbox_from_area(area)
        if bbox is None and area.text:
            control.progress_diagnostics = {"stage": "scope_geocode", "retry_count": 0}
            point, geocoded_bbox, geocode_applied = _geocode_place_name(
                area.text,
                ctx=ctx,
                purpose=purpose,
            )
            if geocoded_bbox is not None:
                bbox = geocoded_bbox
                radius_m = None
            else:
                radius_m = _PLACE_NAME_RADIUS_M
                bbox = _bbox_from_center(point, radius_m)
            applied_area: dict[str, Any] = {"text": area.text}
            applied_area.update(geocode_applied)
            area = ParsedArea(
                text=area.text,
                center=point,
                radius_m=radius_m,
                bbox=bbox,
                applied=applied_area,
            )
        if reason := control.stop_reason():
            return _fail(*reason, diagnostics=control.progress_diagnostics)
        provider = _resolve_provider(ctx)
        control.progress_diagnostics = {"provider": _provider_name(provider), "stage": "load_layer", "retry_count": 0}
        if bbox is None and _is_ogc_provider(provider):
            raise LayerInputError(
                "WMS 需要 bbox 或中心点加半径；纯地名请先 geocode",
                "missing_input",
            )
        crs = _provider_crs(provider)
        width, height = _map_size()
        max_features = _max_features()
        request = LayerRequest(
            layers=layers,
            bbox=bbox,
            area_text=area.text,
            time_range=time_range,
            crs=crs,
            width=width,
            height=height,
            max_features=max_features,
            area=area,
        )
        payload = provider.load(request)
        if reason := control.stop_reason():
            return _fail(*reason, diagnostics=control.progress_diagnostics)
        progress = control.progress_diagnostics.copy()
        progress.update(payload.get("diagnostics") or {})
        progress.pop("transport_stage", None)
        control.progress_diagnostics = {**progress, "stage": "prepare_result"}
        observation = _ok(payload, request=request, area=area, ctx=ctx, provider=provider)
        if reason := control.stop_reason():
            return _fail(*reason, diagnostics=control.progress_diagnostics)
        return observation
    except (LayerInputError, EngineUnavailableError) as exc:
        return _fail(str(exc), exc.error_code, diagnostics=exc.diagnostics)
    finally:
        current_call.reset(token)

def _ok(
    payload: dict[str, Any],
    *,
    request: LayerRequest,
    area: ParsedArea,
    ctx: RuntimeContext | None,
    provider: MapLayerProvider,
) -> Observation:
    provider_name = _provider_name(provider)
    crs = str(payload.get("crs") or request.crs)
    bbox_payload = payload.get("bbox")
    bbox = bbox_payload if isinstance(bbox_payload, dict) else (
        _bbox_applied(request.bbox, crs) if request.bbox is not None else None
    )
    raw_layers = payload.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise EngineUnavailableError("图层回执缺少 layers")
    numbered: list[dict[str, Any]] = []
    image_ids: list[str] = []
    image_paths: dict[str, str] = {}
    mapping: dict[str, str] = {}
    raw_mapping = payload.get("layer_mapping")
    if isinstance(raw_mapping, dict):
        mapping = {str(key): str(value) for key, value in raw_mapping.items()}
    for item in raw_layers:
        if not isinstance(item, dict):
            continue
        row, image_id, image_path = _normalize_layer(
            item,
            index=len(numbered) + 1,
            crs=crs,
            max_features=request.max_features,
            ctx=ctx,
        )
        numbered.append(row)
        if image_id:
            image_ids.append(image_id)
            if image_path:
                image_paths[image_id] = image_path
        provider_layer = row.get("provider_layer")
        name = row.get("name")
        if isinstance(name, str) and isinstance(provider_layer, str):
            mapping.setdefault(name, provider_layer)
    if not numbered:
        raise EngineUnavailableError("图层回执没有可归一化的图层")
    applied: dict[str, Any] = {
        "provider": provider_name,
        "crs": crs,
        "width": payload.get("width") or request.width,
        "height": payload.get("height") or request.height,
        "max_features": request.max_features,
        "layers": mapping,
    }
    version = payload.get("wms_version")
    if version:
        applied["wms_version"] = version
    time_value = payload.get("time")
    if time_value:
        applied["time"] = time_value
    if payload.get("requested_time"):
        applied["requested_time"] = payload["requested_time"]
    if area.applied is not None:
        applied["area"] = area.applied
    unsupported: dict[str, Any] = {}
    if payload.get("unsupported_time"):
        unsupported["time_range"] = payload.get("unsupported_time")
    if payload.get("unsupported_time_layers"):
        unsupported["time_range_layers"] = payload["unsupported_time_layers"]
    if area.unsupported is not None:
        unsupported["area"] = area.unsupported
    if unsupported:
        applied["unsupported"] = unsupported
    result: dict[str, Any] = {
        "operation": "load_layer",
        "layers": numbered,
        "bbox": bbox,
        "applied": applied,
        "assumptions": _assumptions(
            has_vector=any(row.get("representation") == "vector" for row in numbered),
            provider_name=provider_name,
        ),
    }
    artifacts: dict[str, Any] = {}
    if image_ids:
        artifacts["image_ids"] = image_ids
        artifacts["images"] = image_paths
    return Observation(ok=True, result=_strip_forbidden(result), artifacts=artifacts,
                       diagnostics=payload.get("diagnostics"))

def _normalize_layer(
    item: dict[str, Any],
    *,
    index: int,
    crs: str,
    max_features: int,
    ctx: RuntimeContext | None,
) -> tuple[dict[str, Any], str | None, str | None]:
    name = str(item.get("name") or f"layer_{index}")
    representation = str(item.get("representation") or "image")
    provider_layer = item.get("provider_layer")
    row: dict[str, Any] = {
        "result_id": f"layer_{index}",
        "name": name,
        "provider_layer": provider_layer if isinstance(provider_layer, str) else name,
        "representation": representation,
        "usable_for_gis": bool(item.get("usable_for_gis"))
        if "usable_for_gis" in item
        else representation in {"vector", "raster"},
        "crs": str(item.get("crs") or crs),
        "data_date": item.get("data_date"),
    }
    if representation == "image":
        if item.get("requested_time"):
            row["requested_time"] = item["requested_time"]
            row["data_date_status"] = "exact" if row["data_date"] is not None else "unconfirmed"
        row["usable_for_gis"] = False
        image_id, image_path = _store_layer_image(item, name=name, ctx=ctx)
        row["image_id"] = image_id
        return row, image_id, image_path
    if representation == "vector":
        features, count = _truncate_features(item.get("features"), max_features)
        row["features"] = features
        row["feature_count"] = int(item.get("feature_count") or count)
        row["usable_for_gis"] = True
        if ctx is not None:
            vector = {"representation": "vector", "crs": row["crs"], "features": features}
            if ctx.result_store is None:
                # The local executor also accepts a RuntimeContext without a persistent store.
                result_id = f"map_vector_{uuid4().hex}"
                ctx.extras[result_id] = vector
            else:
                result_id = store_result(vector, namespace="map_vector", ctx=ctx)
            if result_id:
                row["result_id"] = result_id
        return row, None, None
    if representation == "raster":
        row["usable_for_gis"] = True
        image_id, image_path = _store_layer_image(item, name=name, ctx=ctx)
        if image_id:
            row["image_id"] = image_id
        return row, image_id, image_path
    return row, None, None

def _store_layer_image(
    item: dict[str, Any],
    *,
    name: str,
    ctx: RuntimeContext | None,
) -> tuple[str | None, str | None]:
    if control := current_call.get():
        control.progress_diagnostics = {**control.progress_diagnostics, "stage": "image_delivery", "layer": name}
    image = item.get("image")
    png = item.get("image_png")
    pil: Image.Image | None = None
    if isinstance(image, Image.Image):
        pil = image
    elif isinstance(png, (bytes, bytearray)):
        try:
            pil = Image.open(BytesIO(bytes(png)))
            pil.load()
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            raise EngineUnavailableError("地图图层的图片无法解码", "invalid_response",
                                         diagnostics={"stage": "decode_image", "layer": name}) from exc
    if pil is None:
        existing = item.get("image_id")
        if isinstance(existing, str) and existing.strip():
            return existing.strip(), None
        raise EngineUnavailableError(f"图层 {name} 缺少图片数据")
    try:
        image_id, path = put_image(pil, source_id=name, suffix="png", ctx=ctx)
    except OSError as exc:
        diagnostics = control.progress_diagnostics if control else {"stage": "image_delivery", "layer": name}
        raise EngineUnavailableError("地图图层图片写入失败", "image_delivery_failed", diagnostics=diagnostics) from exc
    return image_id, str(path)

def _truncate_features(raw: Any, limit: int) -> tuple[Any, int]:
    if not isinstance(raw, dict):
        return _strip_forbidden(raw), 0
    features = raw.get("features")
    if not isinstance(features, list):
        return _strip_forbidden(raw), 0
    clipped = features[: max(0, limit)]
    payload = dict(raw)
    payload["features"] = clipped
    payload.pop("raw_content", None)
    return _strip_forbidden(payload), len(clipped)

def _assumptions(*, has_vector: bool, provider_name: str) -> list[str]:
    items = [_IMAGE_ASSUMPTION, _VECTOR_ASSUMPTION, _CRS_ASSUMPTION, _NO_SESSION_ASSUMPTION]
    if not has_vector:
        items[1] = "本步仅为图层可视化；需要可计算几何请用 osm_query 或配置 WFS"
    if provider_name in _TERRESTRIS_ALIASES:
        items.extend([_TERRESTRIS_ROADS_ASSUMPTION, _TERRESTRIS_COVERAGE_ASSUMPTION])
    return items

def _parse_layers(raw: Any) -> tuple[str, ...]:
    if raw is None or raw == "":
        return ()
    values: list[str]
    if isinstance(raw, str):
        values = [part.strip() for part in raw.replace("，", ",").split(",") if part.strip()]
        if len(values) <= 1:
            values = [raw.strip()] if raw.strip() else []
    elif isinstance(raw, (list, tuple)):
        values = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                raise LayerInputError("layers 必须是字符串或字符串列表", "invalid_layers")
            values.append(item.strip())
    else:
        raise LayerInputError("layers 必须是字符串或字符串列表", "invalid_layers")
    normalized: list[str] = []
    seen: set[str] = set()
    for item in values:
        semantic = _LAYER_ALIASES.get(item.lower(), _LAYER_ALIASES.get(item, item.lower()))
        if semantic not in seen:
            seen.add(semantic)
            normalized.append(semantic)
    return tuple(normalized)

def _parse_time_range(raw: Any) -> str | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, str):
        return raw.strip() or None
    if isinstance(raw, dict):
        start = _optional_str(raw.get("start") or raw.get("from") or raw.get("begin"))
        end = _optional_str(raw.get("end") or raw.get("to"))
        if start and end:
            return f"{start}/{end}"
        return start or end
    raise LayerInputError("time_range 必须是字符串或对象", "invalid_time_range")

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
        return ParsedArea(text=text, applied=text)
    if isinstance(raw, (list, tuple)):
        polygon = _polygon_from_points(raw)
        if polygon is not None:
            return ParsedArea(polygon=polygon, applied=_polygon_applied(polygon))
        if len(raw) == 4:
            bbox = _bbox_from_values(list(raw))
            if bbox is not None:
                return ParsedArea(bbox=bbox, applied=_bbox_applied(bbox, _DEFAULT_CRS))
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
            return ParsedArea(bbox=bbox, applied=_bbox_applied(bbox, _DEFAULT_CRS))
        center = _center_from_mapping(raw)
        if center is not None:
            radius_raw = raw.get("radius_m", raw.get("radius"))
            radius: int | None = None
            if radius_raw is not None and radius_raw != "":
                parsed = _as_float(radius_raw)
                if parsed is None or parsed < 0:
                    raise LayerInputError("radius_m 必须是非负数", "invalid_area")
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

def _geocode_place_name(
    query: str,
    *,
    ctx: RuntimeContext | None,
    purpose: str,
) -> tuple[GeoPoint, BBox | None, dict[str, Any]]:
    """把 load_layer 的纯地名解析为点；有 bbox 时一并返回。"""

    from tool.geocode.geocode import execute as execute_geocode

    observation = execute_geocode(
        purpose=purpose or "解析图层范围",
        inputs={"query": query, "top_k": 1},
        ctx=ctx,
    )
    if not observation.ok:
        code = observation.error_code or "engine_unavailable"
        message = observation.error or "内部 geocode 失败"
        diagnostics = {**(observation.diagnostics or {}), "stage": "scope_geocode"}
        if code in {"missing_input", "invalid_input", "no_result"}:
            raise LayerInputError(message, code, diagnostics=diagnostics)
        raise EngineUnavailableError(message, code, diagnostics=diagnostics)
    result = observation.result if isinstance(observation.result, dict) else {}
    rows = result.get("candidates") or result.get("results") or []
    first = rows[0] if isinstance(rows, list) and rows and isinstance(rows[0], dict) else {}
    point = _point_from_mapping(first)
    if point is None:
        raise LayerInputError(f"无法解析地名: {query}", "no_result")
    applied: dict[str, Any] = {"geocode_query": query}
    provider = result.get("provider")
    if provider is None and isinstance(result.get("applied"), dict):
        provider = result["applied"].get("provider")
    if provider:
        applied["geocode_provider"] = provider
    return point, _bbox_from_geocode_row(first), applied


def _point_from_mapping(item: dict[str, Any]) -> GeoPoint | None:
    lat = _as_float(item.get("latitude", item.get("lat")))
    lon = _as_float(item.get("longitude", item.get("lon", item.get("lng"))))
    if lat is None or lon is None:
        location = item.get("location")
        if isinstance(location, dict):
            lat = _as_float(location.get("latitude", location.get("lat")))
            lon = _as_float(location.get("longitude", location.get("lon", location.get("lng"))))
        elif isinstance(location, str):
            parts = [part.strip() for part in location.split(",") if part.strip()]
            if len(parts) == 2:
                first = _as_float(parts[0])
                second = _as_float(parts[1])
                if first is not None and second is not None:
                    if abs(first) <= 90.0 and abs(second) > 90.0:
                        lat, lon = first, second
                    else:
                        lat, lon = second, first
    if lat is None or lon is None:
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return GeoPoint(lat=lat, lon=lon)


def _bbox_from_geocode_row(item: dict[str, Any]) -> BBox | None:
    raw = item.get("bbox")
    if not isinstance(raw, list) or len(raw) != 4:
        return None
    values = [_as_float(part) for part in raw]
    if any(part is None for part in values):
        return None
    west, south, east, north = values
    if west is None or south is None or east is None or north is None:
        return None
    if west == east or south >= north:
        return None
    return BBox(west=west, south=south, east=east, north=north)


def _bbox_from_area(area: ParsedArea) -> BBox | None:
    if area.bbox is not None:
        return area.bbox
    if area.polygon is not None:
        lons = [point[0] for point in area.polygon]
        lats = [point[1] for point in area.polygon]
        west, east = min(lons), max(lons)
        if east - west > 180:
            polygon = Polygon(area.polygon)
            center_lon, _ = projection_center(polygon, polygon)
            lo, _, hi, _ = unwrap_longitudes(polygon, center_lon).bounds
            west, east = _wrapped_lon(lo), _wrapped_lon(hi)
        return BBox(west=west, south=min(lats), east=east, north=max(lats))
    if area.center is not None and area.radius_m is not None:
        return _bbox_from_center(area.center, area.radius_m)
    return None

def _wfs_area_predicate(area: ParsedArea | None) -> Callable[[BaseGeometry], bool] | None:
    if area is None:
        return None
    if area.polygon is not None:
        polygon = Polygon(area.polygon)
        wraps = polygon.bounds[2] - polygon.bounds[0] > 180
        if wraps:
            center_lon, _ = projection_center(polygon, polygon)
            polygon = unwrap_longitudes(polygon, center_lon)
        if not polygon.is_valid:
            raise LayerInputError("查询多边形无效", "invalid_area")
        if wraps:
            return lambda geom: polygon.intersects(unwrap_longitudes(geom, center_lon))
        return polygon.intersects
    if area.center is None or area.radius_m is None:
        return None
    center = area.center
    project = local_projector(center.lon, center.lat).transform
    origin = Point(0, 0)
    return lambda geom: transform_geometry(project, geom).distance(origin) <= area.radius_m


def _bbox_from_center(center: GeoPoint, radius_m: int) -> BBox:
    # A spherical cap using the smallest WGS84 curvature radius encloses the
    # ellipsoidal search circle, including near the poles.
    angular = min(radius_m / _MIN_EARTH_CURVATURE_RADIUS_M, math.pi)
    lat_delta = math.degrees(angular)
    lon_delta = 180.0
    if abs(center.lat) + lat_delta < 90:
        lon_delta = math.degrees(math.asin(math.sin(angular) / math.cos(math.radians(center.lat))))
    west, east = center.lon - lon_delta, center.lon + lon_delta
    if lon_delta == 180.0:
        west, east = -180.0, 180.0
    else:
        west, east = _wrapped_lon(west), _wrapped_lon(east)
    return BBox(
        west=west,
        south=max(-90.0, center.lat - lat_delta),
        east=east,
        north=min(90.0, center.lat + lat_delta),
    )

def _wrapped_lon(lon: float) -> float:
    return lon if -180 <= lon <= 180 else (lon + 180) % 360 - 180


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
    if len(set(points)) < 3:
        return None
    return tuple(points)

def _reject_unsupported_provider(raw: Any) -> None:
    if raw is None or raw == "":
        return
    if not isinstance(raw, str):
        raise LayerInputError("provider 必须是字符串", "invalid_provider")
    name = raw.strip().lower()
    if name in _KNOWN_PROVIDERS:
        return
    raise EngineUnavailableError(f"未知 map_layer provider: {raw}", "unsupported_provider")

def _resolve_provider(ctx: RuntimeContext | None) -> MapLayerProvider:
    extras = ctx.extras if ctx is not None else {}
    injected = extras.get("map_layer_query_provider")
    if injected is not None:
        if not isinstance(injected, MapLayerProvider):
            raise EngineUnavailableError("map_layer_query_provider 必须提供 load(request)")
        return injected
    if not _allow_real_api():
        raise EngineUnavailableError("ALLOW_REAL_TOOL_API=false，禁止调用真实图层 API")
    name = _env_value("MAP_LAYER_PROVIDER", _PROVIDER_TERRESTRIS).lower()
    if name in _TERRESTRIS_ALIASES:
        return _build_terrestris_provider()
    if name not in _PROVIDER_ALIASES:
        raise EngineUnavailableError(f"未知 MAP_LAYER_PROVIDER: {name}")
    return _build_wms_provider()

def _build_wms_provider() -> OgcWmsProvider:
    endpoint = os.environ.get("MAP_LAYER_WMS_ENDPOINT", "").strip()
    if not endpoint:
        raise EngineUnavailableError("未配置 MAP_LAYER_WMS_ENDPOINT")
    return _make_ogc_provider(
        endpoint=endpoint,
        name=_PROVIDER_WMS,
        layer_mapping=_parse_layer_mapping(os.environ.get("MAP_LAYER_WMS_LAYERS", "").strip()),
        strict_mapping=False,
        supports_time=True,
    )


def _build_terrestris_provider() -> OgcWmsProvider:
    """公开 OSM WMS：默认端点与 roads/terrain 映射，不把专题层伪装成 OSM 底图。"""

    endpoint = (
        os.environ.get("MAP_LAYER_WMS_ENDPOINT", "").strip()
        or _DEFAULT_TERRESTRIS_WMS_ENDPOINT
    )
    mapping = dict(_TERRESTRIS_WMS_LAYERS)
    mapping.update(_parse_layer_mapping(os.environ.get("MAP_LAYER_WMS_LAYERS", "").strip()))
    return _make_ogc_provider(
        endpoint=endpoint,
        name=_PROVIDER_TERRESTRIS,
        layer_mapping=mapping,
        strict_mapping=True,
        supports_time=False,
    )


def _make_ogc_provider(
    *,
    endpoint: str,
    name: str,
    layer_mapping: dict[str, str],
    strict_mapping: bool,
    supports_time: bool,
) -> OgcWmsProvider:
    wfs = os.environ.get("MAP_LAYER_WFS_ENDPOINT", "").strip() or None
    user = os.environ.get("MAP_LAYER_WMS_USER", "").strip() or None
    password = os.environ.get("MAP_LAYER_WMS_PASSWORD", "").strip() or None
    wfs_mapping = _parse_layer_mapping(os.environ.get("MAP_LAYER_WFS_LAYERS", "").strip())
    width, height = _map_size()
    return OgcWmsProvider(
        wms_endpoint=endpoint,
        wfs_endpoint=wfs,
        wms_version=_env_value("MAP_LAYER_WMS_VERSION", _DEFAULT_WMS_VERSION),
        wfs_version=_env_value("MAP_LAYER_WFS_VERSION", _DEFAULT_WFS_VERSION),
        crs=_env_value("MAP_LAYER_WMS_CRS", _DEFAULT_CRS),
        layer_mapping=layer_mapping,
        wfs_mapping=wfs_mapping,
        user=user,
        password=password,
        timeout_sec=_env_timeout("MAP_LAYER_TIMEOUT_SEC"),
        user_agent=_env_value("MAP_LAYER_WMS_USER_AGENT", _DEFAULT_UA),
        width=width,
        height=height,
        max_features=_max_features(),
        name=name,
        strict_mapping=strict_mapping,
        supports_time=supports_time,
    )

def _parse_layer_mapping(raw: str) -> dict[str, str]:
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise EngineUnavailableError(f"MAP_LAYER_WMS_LAYERS 不是合法 JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise EngineUnavailableError("图层映射必须是 JSON 对象")
    mapping: dict[str, str] = {}
    for key, value in payload.items():
        semantic = _LAYER_ALIASES.get(str(key).lower(), str(key).lower())
        if isinstance(value, str) and value.strip():
            mapping[semantic] = value.strip()
    return mapping

def _map_size() -> tuple[int, int]:
    width = _as_int(os.environ.get("MAP_LAYER_WMS_WIDTH", "").strip()) or _DEFAULT_WIDTH
    height = _as_int(os.environ.get("MAP_LAYER_WMS_HEIGHT", "").strip()) or _DEFAULT_HEIGHT
    return max(1, width), max(1, height)

def _max_features() -> int:
    parsed = _as_int(os.environ.get("MAP_LAYER_MAX_FEATURES", "").strip())
    if parsed is None or parsed <= 0:
        return _DEFAULT_MAX_FEATURES
    return parsed

def _is_ogc_provider(provider: MapLayerProvider) -> bool:
    if isinstance(provider, OgcWmsProvider):
        return True
    return _provider_name(provider) in _KNOWN_PROVIDERS

def _provider_name(provider: MapLayerProvider) -> str:
    return str(getattr(provider, "name", "injected"))

def _provider_crs(provider: MapLayerProvider) -> str:
    raw = getattr(provider, "crs", None)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return _DEFAULT_CRS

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
        if math.isfinite(value) and value > 0:
            return value
    return default

def _parse_capabilities(raw: bytes) -> Capabilities:
    root = _parse_ogc_xml(raw, "WMS GetCapabilities")
    if _local_tag(root.tag) not in {"WMS_Capabilities", "WMT_MS_Capabilities"}:
        raise EngineUnavailableError("WMS GetCapabilities 未返回服务目录", "invalid_response")
    caps = Capabilities()
    pending: list[tuple[ET.Element, TimeDimension | None]] = [(root, None)]
    while pending:
        layer, inherited_time = pending.pop()
        timed = inherited_time
        if _local_tag(layer.tag) == "Layer":
            definitions = [child for child in layer if _local_tag(child.tag) in {"Dimension", "Extent"}
                           and child.get("name", "").lower() == "time"]
            if definitions:
                # WMS 1.1 can separate the Dimension declaration from its Extent.
                attributes = {key: value for item in definitions for key, value in item.attrib.items()}
                domain = next((item.text for item in reversed(definitions) if (item.text or "").strip()), "")
                timed = TimeDimension(
                    nearest=attributes.get("nearestValue", "0").lower() in {"1", "true"},
                    values=frozenset(value.strip() for value in domain.split(",") if value.strip()),
                )
        pending.extend((child, timed) for child in reversed(list(layer)))
        if _local_tag(layer.tag) != "Layer":
            continue
        name_el = next((child for child in list(layer) if _local_tag(child.tag) == "Name"), None)
        title_el = next((child for child in list(layer) if _local_tag(child.tag) == "Title"), None)
        name = (name_el.text or "").strip() if name_el is not None else ""
        title = (title_el.text or "").strip() if title_el is not None else ""
        if not name:
            continue
        semantic = _LAYER_ALIASES.get(name.lower()) or _LAYER_ALIASES.get(title.lower())
        if semantic:
            caps.layers.setdefault(semantic, name)
        caps.layers.setdefault(name, name)
        if title:
            caps.layers.setdefault(title.lower(), name)
        if timed is not None:
            caps.timed[name] = timed
    return caps

def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    return tag

def _wms_bbox(bbox: BBox, crs: str, version: str) -> str:
    try:
        target = CRS.from_user_input("OGC:CRS84" if crs.upper() == "CRS:84" else crs)
        if len(target.axis_info) != 2 or not (target.is_projected or target.is_geographic):
            raise LayerInputError("地图服务需要二维地理或投影坐标系", "unsupported_crs")
        transform = Transformer.from_crs(_DEFAULT_CRS, target, always_xy=True)
        west, south, east, north = transform.transform_bounds(
            bbox.west, bbox.south, bbox.east, bbox.north, errcheck=True,
        )
    except (ProjError, ValueError) as exc:
        raise LayerInputError("无法将查询范围转换为地图服务的坐标系", "unsupported_crs") from exc
    if not all(math.isfinite(n) for n in (west, south, east, north)) or east <= west or north <= south:
        raise LayerInputError("查询范围无法表示为目标坐标系的矩形", "invalid_area")
    first_axis, second_axis = target.axis_info
    north_first = (first_axis.direction in {"north", "south"} and second_axis.direction in {"east", "west"})
    if version.startswith("1.3") and (north_first or first_axis.name.lower() in {"northing", "southing"}):
        return f"{south},{west},{north},{east}"
    return f"{west},{south},{east},{north}"

def _looks_like_xml(raw: bytes) -> bool:
    stripped = raw.lstrip()
    return stripped.startswith(b"<?xml") or stripped.startswith(b"<")

def _parse_ogc_xml(raw: bytes, prefix: str) -> ET.Element:
    try:
        root = ET.fromstring(raw)
    except (ET.ParseError, ValueError, LookupError):
        raise EngineUnavailableError(f"{prefix} 返回无效 XML", "invalid_response") from None
    if _local_tag(root.tag) in {"ServiceExceptionReport", "ServiceException", "ExceptionReport", "Exception"}:
        if any((node.get("code") or node.get("exceptionCode")) == "LayerNotDefined" for node in root.iter()):
            raise EngineUnavailableError(f"{prefix} 不支持所请求的图层", "unsupported_layer")
        raise EngineUnavailableError(f"{prefix} 服务返回 OGC 异常", "provider_error")
    return root

def _append_query(endpoint: str, query: str) -> str:
    separator = "&" if urllib.parse.urlparse(endpoint).query else "?"
    return f"{endpoint}{separator}{query}"

def _bbox_applied(bbox: BBox, crs: str) -> dict[str, float | str]:
    return {
        "west": bbox.west,
        "south": bbox.south,
        "east": bbox.east,
        "north": bbox.north,
        "crs": crs,
    }

def _polygon_applied(points: tuple[tuple[float, float], ...]) -> list[list[float]]:
    return [[lon, lat] for lon, lat in points]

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

def _fail(message: str, error_code: str, *, diagnostics: dict[str, Any] | None = None) -> Observation:
    return Observation(ok=False, result=None, error=message, error_code=error_code, diagnostics=diagnostics)
