"""Per-call cancellation state copied into a synchronous tool worker."""

from _thread import LockType
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Event, Lock
from typing import Any
import time


OSM_CALL_BUDGET_SECONDS = 60.0
OSM_TIMEOUT_MESSAGE = "OSM 工具调用已达到总时间预算"
_TRANSPORT_ATTEMPT_LIMIT = 8
OVERPASS_ATTEMPT_LIMIT = 64


@dataclass
class CallControl:
    deadline: float | None = None
    cancelled: Event = field(default_factory=Event)
    timeout_message: str = "工具调用已达到总时间预算"
    step_number: int | None = None
    call_attempt: int = 1
    retry_on_timeout: bool = False
    on_overpass_poi: Callable[["CallControl"], None] | None = None
    # Set when this logical POI call has exhausted AMap and switched to Overpass.
    poi_fallback_error: str | None = None
    provider_stage: str | None = None
    # The worker replaces the snapshot so the MCP timer can report an in-flight operation.
    progress_diagnostics: dict[str, Any] = field(default_factory=dict)
    _transport_lock: LockType = field(default_factory=Lock, init=False, repr=False)
    _transport_attempts: list[dict[str, str | int]] = field(default_factory=list, init=False, repr=False)
    _active_transport: dict[str, str | int] | None = field(default=None, init=False, repr=False)
    _transport_started: float = field(default=0.0, init=False, repr=False)
    _endpoint_attempt_count: int = field(default=0, init=False, repr=False)
    _query_index: int = field(default=0, init=False, repr=False)
    _retries: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)
    _retry_count: int = field(default=0, init=False, repr=False)

    def record_retry(self, previous_error: dict[str, Any]) -> None:
        with self._transport_lock:
            self._retry_count += 1
            self._retries.append(previous_error)
            del self._retries[:-_TRANSPORT_ATTEMPT_LIMIT]

    def retry_diagnostics(self, diagnostics: dict[str, Any] | None = None) -> dict[str, Any]:
        result = dict(diagnostics or {})
        with self._transport_lock:
            if not self._retry_count:
                return result
            attempts = list(self._retries)
            count = self._retry_count
        # Some providers also report the same recovered requests in their receipts.
        attempts += [item for item in result.get("attempts", []) if item not in attempts]
        result.update(retry_count=max(count, result.get("retry_count", 0)), attempts=attempts[-_TRANSPORT_ATTEMPT_LIMIT:])
        return result

    def stop_reason(self) -> tuple[str, str] | None:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return self.timeout_message, "timeout"
        if self.cancelled.is_set():
            return "工具调用已取消", "cancelled"
        return None

    def begin_overpass_query(self) -> int:
        with self._transport_lock:
            self._query_index += 1
            return self._query_index

    def start_transport_attempt(self, host: str, query_index: int, mirror_round: int) -> None:
        with self._transport_lock:
            self._endpoint_attempt_count += 1
            self._active_transport = {"endpoint_host": host, "call_attempt": self.call_attempt,
                                      "query_index": query_index, "mirror_round": mirror_round}
            self._transport_started = time.monotonic()

    def _transport_result(self, error_code: str | None, http_status: int | None = None) -> dict[str, str | int]:
        # Called while holding _transport_lock. A timeout snapshot does not finalize the worker.
        attempt = dict(self._active_transport or {})
        attempt["elapsed_ms"] = max(0, round((time.monotonic() - self._transport_started) * 1000))
        attempt["outcome"] = "error" if error_code else "success"
        if error_code:
            attempt["error_code"] = error_code
        if http_status is not None:
            attempt["http_status"] = http_status
        return attempt

    def finish_transport_attempt(self, error_code: str | None = None, http_status: int | None = None) -> None:
        with self._transport_lock:
            if self._active_transport is not None:
                self._transport_attempts.append(self._transport_result(error_code, http_status))
                del self._transport_attempts[:-OVERPASS_ATTEMPT_LIMIT]
                self._active_transport = None

    def transport_diagnostics(self, base: dict[str, Any] | None = None, *, timed_out: bool = False) -> dict[str, Any]:
        diagnostics = dict(self.progress_diagnostics if base is None else base)
        if self.poi_fallback_error is not None:
            diagnostics.setdefault("provider", "overpass")
            diagnostics.update(fallback_from="amap", amap_attempt_count=2,
                               fallback_error_code=self.poi_fallback_error)
        with self._transport_lock:
            attempts = list(self._transport_attempts)
            count = self._endpoint_attempt_count
            if self._active_transport is not None and timed_out:
                attempts.append(self._transport_result("timeout"))
        if not count:
            return self.retry_diagnostics(diagnostics)
        # The provider may already have attached a snapshot of these same requests.
        earlier = [item for item in diagnostics.pop("attempts", []) if "mirror_round" not in item]
        diagnostics = self.retry_diagnostics(diagnostics)
        other_attempts = diagnostics.get("attempts", [])
        other_attempts += [item for item in earlier if item not in other_attempts]
        diagnostics.update(attempts=(other_attempts + attempts)[-OVERPASS_ATTEMPT_LIMIT:],
                           endpoint_attempt_count=count, call_retry_count=self.call_attempt - 1)
        return diagnostics


current_call: ContextVar[CallControl | None] = ContextVar("geoagent_current_call", default=None)


def begin_overpass_poi_search() -> None:
    control = current_call.get()
    if control is not None and control.on_overpass_poi is not None:
        activate = control.on_overpass_poi
        control.on_overpass_poi = None
        activate(control)
