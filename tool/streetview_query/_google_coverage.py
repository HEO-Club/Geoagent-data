"""Bounded lookup of nearby panorama coordinates in the Google Maps coverage layer."""

from __future__ import annotations

import json
import math
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Any

from tool._call_control import current_call
from tool.streetview_query._streetview import (
    EngineUnavailableError, GeoPoint, _EARTH_RADIUS_M, _GOOGLE_COVERAGE_FALLBACK_MAX_M, _haversine_m, _http_bytes,
)

_ENDPOINT = ("https://www.google.com/maps/photometa/ac/v1"
             "?pb=!1m1!1smaps_sv.tactile!6m3!1i{x}!2i{y}!3i17!8b1")
_COLUMNS = 1 << 17
_MERCATOR_LIMIT = math.degrees(math.atan(math.sinh(math.pi)))
_MAX_TILES = 4
_TILE_CACHE_SIZE = 32
_TILE_TTL_SECONDS = 60.0
_STOP_CODES = {"authentication_failed", "permission_denied", "rate_limited", "tls_certificate_failed", "cancelled"}


@dataclass
class CoverageResult:
    records: list[dict[str, Any]]
    failures: list[EngineUnavailableError]


def _in_range(value: Any, low: float, high: float) -> bool:
    return type(value) in (int, float) and low <= value <= high


def _tile_y(lat: float) -> float:
    return (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) * _COLUMNS / 2


def _search_tiles(lat: float, lon: float, radius: float) -> list[tuple[int, int]]:
    if not (_in_range(lat, -90, 90) and _in_range(lon, -180, 180)
            and _in_range(radius, 0, _GOOGLE_COVERAGE_FALLBACK_MAX_M) and radius > 0):
        raise EngineUnavailableError("Google 街景覆盖查询的坐标或半径超出支持范围")
    angle = radius / _EARTH_RADIUS_M
    north, south = lat + math.degrees(angle), lat - math.degrees(angle)
    if south < -_MERCATOR_LIMIT or north > _MERCATOR_LIMIT:
        raise EngineUnavailableError("Google 街景覆盖瓦片无法完整覆盖此纬度范围")
    delta_lon = math.degrees(math.asin(math.sin(angle) / math.cos(math.radians(lat))))
    west = math.floor((lon - delta_lon + 180) * _COLUMNS / 360)
    east = math.floor((lon + delta_lon + 180) * _COLUMNS / 360)
    top = max(0, math.floor(_tile_y(north)))
    bottom = min(_COLUMNS - 1, math.floor(_tile_y(south)))
    cx, cy = (lon + 180) * _COLUMNS / 360, _tile_y(lat)
    center = math.floor(cx), math.floor(cy)
    tiles = [(x, y) for x in range(west, east + 1) for y in range(top, bottom + 1)]
    # Sort before wrapping so the antimeridian remains a shared edge.
    tiles.sort(key=lambda p: (p != center, (p[0] + 0.5 - cx) ** 2 + (p[1] + 0.5 - cy) ** 2))
    return [(x % _COLUMNS, y) for x, y in tiles]


def _parse_tile(raw: bytes) -> list[tuple[str, GeoPoint]]:
    prefix, newline, body = raw.partition(b"\n")
    if newline and prefix.rstrip(b"\r") == b")]}'":
        raw = body
    try:
        payload = json.loads(raw)
        if not isinstance(payload, list):
            raise ValueError
        if len(payload) >= 3 and payload[:2] == [None, None] and isinstance(payload[2], list):
            return []
        rows = payload[1][1]
        if not isinstance(rows, list):
            raise ValueError
        points = []
        for row in rows:
            pano_id = row[0][0][1]
            if not isinstance(pano_id, str) or not pano_id:
                raise ValueError
            if pano_id.startswith(("CIHM", "CIAB", "CAoS")):
                continue
            if not re.fullmatch(r"[A-Za-z0-9_-]{22,}", pano_id):
                raise ValueError
            if len(pano_id) != 22:
                continue
            lat, lon = row[0][2][0][2:4]
            if not (_in_range(lat, -90, 90) and _in_range(lon, -180, 180)):
                raise ValueError
            points.append((pano_id, GeoPoint(lat=lat, lon=lon)))
        return points
    except (ValueError, TypeError, KeyError, IndexError, RecursionError):
        raise EngineUnavailableError("Google 街景覆盖瓦片回执无法解析", "provider_error") from None


class GoogleCoverage:
    def __init__(self, *, user_agent: str, timeout_sec: float) -> None:
        self._user_agent = user_agent
        self._timeout_sec = min(timeout_sec, 8.0)
        self._cache: OrderedDict[tuple[int, int], tuple[float, list[tuple[str, GeoPoint]]]] = OrderedDict()
        self._lock = Lock()

    def _tile(self, tile: tuple[int, int], timeout: float) -> list[tuple[str, GeoPoint]]:
        with self._lock:
            cached = self._cache.get(tile)
            if cached and time.monotonic() - cached[0] < _TILE_TTL_SECONDS:
                self._cache.move_to_end(tile)
                return cached[1]
        x, y = tile
        raw = _http_bytes(_ENDPOINT.format(x=x, y=y), headers={"User-Agent": self._user_agent},
                          timeout_sec=timeout, error_prefix="Google 街景覆盖瓦片")
        points = _parse_tile(raw)
        with self._lock:
            self._cache[tile] = (time.monotonic(), points)
            self._cache.move_to_end(tile)
            if len(self._cache) > _TILE_CACHE_SIZE:
                self._cache.popitem(last=False)
        return points

    def search(self, lat: float, lon: float, radius_m: float) -> CoverageResult:
        try:
            tiles = _search_tiles(lat, lon, radius_m)
        except EngineUnavailableError as exc:
            return CoverageResult([], [exc])
        control = current_call.get()
        deadline = time.monotonic() + self._timeout_sec
        if control and control.deadline is not None:
            deadline = min(deadline, control.deadline)
        center = GeoPoint(lat=lat, lon=lon)
        matches: dict[str, tuple[float, GeoPoint]] = {}
        failures = []
        for tile in tiles[:_MAX_TILES]:
            remaining = deadline - time.monotonic()
            stop = control.stop_reason() if control else None
            if stop or remaining <= 0:
                message, code = stop or ("Google 街景覆盖查询达到总时间预算", "timeout")
                failures.append(EngineUnavailableError(message, code))
                break
            try:
                points = self._tile(tile, min(remaining, 4.0))
            except EngineUnavailableError as exc:
                failures.append(exc)
                if exc.error_code in _STOP_CODES:
                    break
                continue
            for pano_id, point in points:
                distance = _haversine_m(center, point)
                if distance <= radius_m and (pano_id not in matches or distance < matches[pano_id][0]):
                    matches[pano_id] = (distance, point)
        if len(tiles) > _MAX_TILES:
            failures.append(EngineUnavailableError("Google 街景覆盖查询达到瓦片数量上限"))
        records = [
            {"id": token, "lat": point.lat, "lon": point.lon, "is_pano": True}
            for token, (_, point) in sorted(matches.items(), key=lambda item: (item[1][0], item[0]))
        ]
        return CoverageResult(records, failures)
