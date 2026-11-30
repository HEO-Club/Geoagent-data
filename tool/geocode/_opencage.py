"""OpenCage SDK adapter for the existing regional geocode tool."""

from __future__ import annotations

import time
import urllib.parse
import urllib.request
from typing import Any

from opencage.geocoder import OpenCageGeocode

from tool._call_control import current_call
from tool._crs import wgs84_location
from tool.geocode._geocode import (
    _CRS_WGS84,
    _DIRECTION_REVERSE,
    _PROVIDER_OPENCAGE,
    EngineUnavailableError,
    GeocodeRequest,
    _append_query,
    _as_float,
    _http_json,
    _optional_str,
)

_HTTP_ERRORS = {
    400: ("OpenCage 拒绝查询参数", "invalid_query"),
    401: ("OpenCage API Key 未通过验证", "authentication_failed"),
    402: ("OpenCage 请求额度已用尽", "quota_exhausted"),
    403: ("OpenCage API Key 已被停用或无权调用", "authentication_failed"),
    429: ("OpenCage 请求频率超过限额", "rate_limited"),
}
_RETRYABLE_DISCONNECTS = {"tls_eof", "remote_disconnected"}
_MIN_REQUEST_INTERVAL_SEC = 1.05  # Leave a margin above the trial plan's one-second interval.
_TIMEOUT_MESSAGE = "OpenCage 请求已达到总时间预算"


class OpenCageGeocodeProvider(OpenCageGeocode):
    name = _PROVIDER_OPENCAGE
    crs = _CRS_WGS84

    def __init__(self, *, api_key: str, timeout_sec: float) -> None:
        super().__init__(api_key)
        self._timeout_sec = timeout_sec

    def lookup(self, request: GeocodeRequest) -> dict[str, Any]:
        params: dict[str, Any] = {"no_annotations": 1, "no_record": 1, "raw_response": True}
        if request.language:
            params["language"] = request.language
        if request.direction == _DIRECTION_REVERSE:
            if request.location is None:
                raise EngineUnavailableError("逆地理编码缺少 location")
            raw = self.reverse_geocode(request.location.lat, request.location.lon, **params)
        else:
            query = f"{request.query}, {request.city}" if request.city else request.query
            params["limit"] = request.top_k
            if request.country_code:
                params["countrycode"] = request.country_code.lower()
            if request.bbox:
                box = request.bbox
                params["bounds"] = f"{box.west},{box.south},{box.east},{box.north}"
            raw = self.geocode(query, **params)

        results = []
        for item in raw["results"]:
            if not isinstance(item, dict):
                continue
            address, geometry = _optional_str(item.get("formatted")), item.get("geometry")
            if not address or not isinstance(geometry, dict):
                continue
            lat, lon = _as_float(geometry.get("lat")), _as_float(geometry.get("lng"))
            if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
                continue
            hit = {"formatted_address": address, "location": wgs84_location(lon, lat)}
            bounds = item.get("bounds")
            if isinstance(bounds, dict):
                sw, ne = bounds.get("southwest"), bounds.get("northeast")
                if isinstance(sw, dict) and isinstance(ne, dict):
                    hit["bbox"] = [sw.get("lng"), sw.get("lat"), ne.get("lng"), ne.get("lat")]
            components = item.get("components")
            if isinstance(components, dict) and (match_level := _optional_str(components.get("_type"))):
                hit["match_level"] = match_level
                if name := _optional_str(components.get(match_level)):
                    hit["name"] = name
            results.append(hit)
        return {"results": results}

    def _opencagedata_api_request(self, params: dict[str, Any]) -> dict[str, Any]:
        # The SDK's sync transport hardcodes its timeout and retries. Keep SDK
        # request construction while using the geocode tool's HTTP transport.
        control = current_call.get()
        deadline = time.monotonic() + self._timeout_sec
        if control and control.deadline is not None:
            deadline = min(deadline, control.deadline)
        url = _append_query(self.url, urllib.parse.urlencode(params))
        previous_error = None

        def open_retry(request, *, timeout):
            # _http_json applies the remaining budget before entering this opener.
            control.record_retry(previous_error)
            return urllib.request.urlopen(request, timeout=timeout)

        for retry_count in (0, 1):
            if control and (reason := control.stop_reason()):
                raise EngineUnavailableError(*reason, diagnostics={"retry_count": 0})
            started_at = time.monotonic()
            if started_at >= deadline:
                raise EngineUnavailableError(_TIMEOUT_MESSAGE, "timeout", diagnostics={"retry_count": 0})
            try:
                raw = _http_json(url, headers={"Accept": "application/json"},
                                 timeout_sec=deadline - started_at, error_prefix="OpenCage",
                                 max_attempts=1, opener=open_retry if control and previous_error else None)
            except EngineUnavailableError as exc:
                diagnostics = {**exc.diagnostics, "retry_count": retry_count}
                if control and (reason := control.stop_reason()):
                    raise EngineUnavailableError(*reason, diagnostics=diagnostics) from None
                if retry_count == 0 and exc.error_code in _RETRYABLE_DISCONNECTS:
                    now = time.monotonic()
                    delay = max(0.0, _MIN_REQUEST_INTERVAL_SEC - (now - started_at))
                    if delay < deadline - now:
                        previous_error = {**diagnostics, "error_code": exc.error_code}
                        if control:
                            control.cancelled.wait(delay)
                        elif delay > 0:
                            time.sleep(delay)
                        continue
                if exc.error_code != "engine_unavailable":
                    raise EngineUnavailableError(str(exc), exc.error_code, diagnostics=diagnostics) from None
                status = exc.diagnostics.get("http_status")
                fallback = f"OpenCage HTTP {status}" if status else "OpenCage 返回无效响应"
                message, code = _HTTP_ERRORS.get(status, (fallback, "engine_unavailable"))
                raise EngineUnavailableError(message, code, diagnostics=diagnostics) from None
            break
        if control and (reason := control.stop_reason()):
            raise EngineUnavailableError(*reason, diagnostics={"retry_count": retry_count})
        if time.monotonic() >= deadline:
            raise EngineUnavailableError(_TIMEOUT_MESSAGE, "timeout", diagnostics={"retry_count": retry_count})
        if not isinstance(raw, dict) or not isinstance(raw.get("results"), list):
            raise EngineUnavailableError("OpenCage 返回无效结果", diagnostics={"retry_count": retry_count})
        return raw
