"""Per-call cancellation state copied into a synchronous tool worker."""

from _thread import LockType
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Event, Lock
from typing import Any
import time


_TRANSPORT_ATTEMPT_LIMIT = 8


@dataclass
class CallControl:
    deadline: float | None = None
    cancelled: Event = field(default_factory=Event)
    timeout_message: str = "工具调用已达到总时间预算"
    _transport_lock: LockType = field(default_factory=Lock, init=False, repr=False)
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


current_call: ContextVar[CallControl | None] = ContextVar("geoagent_current_call", default=None)
