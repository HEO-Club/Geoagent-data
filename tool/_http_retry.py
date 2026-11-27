"""Reconnect an individual HTTP request within its existing time and attempt budget."""
from __future__ import annotations

import http.client
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from copy import copy
from typing import Any, TypeVar

from tool._call_control import current_call
from tool._network_errors import HttpCallCancelled, classify_network_error

_T = TypeVar("_T")
_TRANSIENT = {"dns_resolution_failed", "connection_refused", "remote_disconnected", "tls_eof", "timeout"}


def failed_before_send(exc: BaseException) -> bool:
    """Only positive connection evidence permits replay of an upload or metered call.

    urlopen wraps handshake and response failures in the same URLError class.
    The stdlib connection frame distinguishes them without changing global sockets,
    proxy selection or certificate verification. Unknown transports fail closed.
    """
    cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    connecting = isinstance(cause, (socket.gaierror, ConnectionRefusedError))
    for err in (exc, cause):
        trace = getattr(err, "__traceback__", None)
        while trace:
            frame = trace.tb_frame
            module = frame.f_globals.get("__name__")
            function = frame.f_code.co_name
            if module == "urllib.request" and function == "http_error_302":
                return False  # A previous hop already received the original request.
            if module == "http.client" and function == "connect":
                connecting = True
            trace = trace.tb_next
    return connecting


def read_with_retry(request: urllib.request.Request, *, timeout: float, read: Callable[[Any], _T],
                    opener: Callable[..., Any] | None = None, replay_after_send: bool | None = None,
                    max_attempts: int = 2, delay: float = 0.25,
                    handshake_fallback: Callable[[urllib.request.Request, float], _T] | None = None,
                    diagnostics: dict[str, Any] | None = None) -> _T:
    """Read one response, optionally repeating only its transport on transient errors."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    if replay_after_send is None:
        replay_after_send = request.get_method() in {"GET", "HEAD"}
    open_request = urllib.request.urlopen if opener is None else opener
    control = current_call.get()
    deadline = time.monotonic() + timeout
    host = urllib.parse.urlsplit(request.full_url).hostname
    info = {} if diagnostics is None else diagnostics
    info.update(endpoint_host=host, retry_count=0, transport_stage="before_headers")

    def remaining() -> float:
        if control is not None and control.cancelled.is_set():
            raise HttpCallCancelled("工具调用已取消")
        limit = min(deadline, control.deadline) if control and control.deadline is not None else deadline
        seconds = limit - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("网络请求已达到时间预算")
        return seconds

    previous_error = None
    use_fallback = False
    for attempt in range(max_attempts):
        seconds = remaining()
        # urllib can attach redirect history to the Request. Start each GET cleanly.
        outgoing = copy(request)
        info.update(retry_count=attempt, transport_stage="before_headers")
        if previous_error is not None and control is not None:
            control.record_retry(previous_error)
        if use_fallback and handshake_fallback is not None:
            # This is the final attempt, including when the alternate transport fails.
            result = handshake_fallback(outgoing, seconds)
            remaining()
            return result
        try:
            with open_request(outgoing, timeout=seconds) as response:
                info["transport_stage"] = "read_body"
                result = read(response)
            remaining()
            return result
        except urllib.error.HTTPError:
            raise  # Leave the status and response ownership to the provider.
        except (OSError, http.client.HTTPException) as exc:
            code, _ = classify_network_error(exc)
            if code not in _TRANSIENT or attempt + 1 >= max_attempts:
                raise
            if not replay_after_send and (info["transport_stage"] != "before_headers"
                                          or getattr(outgoing, "redirect_dict", None)
                                          or not failed_before_send(exc)):
                raise
            use_fallback = (handshake_fallback is not None and code == "tls_eof"
                            and info["transport_stage"] == "before_headers"
                            and not getattr(outgoing, "redirect_dict", None) and failed_before_send(exc))
            previous_error = {**info, "error_code": code}
            wait = min(delay, remaining())
            if wait > 0:
                if control is None:
                    time.sleep(wait)
                else:
                    control.cancelled.wait(wait)
    raise AssertionError("HTTP loop ended without a response")
