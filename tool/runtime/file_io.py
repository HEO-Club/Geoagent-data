"""Retry an individual local file operation when the OS reports temporary contention."""

import errno
import time
from collections.abc import Callable
from typing import ParamSpec, TypeVar

from tool._call_control import current_call

_P = ParamSpec("_P")
_T = TypeVar("_T")
_RETRY_DELAY_SEC = 0.1


def retry_file_busy(operation: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
    """Only callers with a safe read/open/atomic rename may submit an operation."""
    control = current_call.get()
    for attempt in (0, 1):
        if control and (stopped := control.stop_reason()):
            if stopped[1] == "timeout":
                raise TimeoutError(stopped[0])
            raise InterruptedError(stopped[0])
        if control and attempt:
            control.record_retry({"stage": "file_io", "error_code": "file_busy", "retry_count": 0})
        try:
            return operation(*args, **kwargs)
        except OSError as exc:
            busy = (getattr(exc, "winerror", None) in {32, 33}
                    or exc.errno in {errno.EBUSY, errno.EAGAIN})
            if attempt or not busy:
                raise
            delay = _RETRY_DELAY_SEC
            if control:
                if control.deadline is not None:
                    delay = min(delay, max(0, control.deadline - time.monotonic()))
                control.cancelled.wait(delay)
            else:
                time.sleep(delay)
    raise AssertionError("unreachable file retry")
