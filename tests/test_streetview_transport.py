"""Offline deadline and response framing tests for the street-view HTTP client."""

import socket
from http.client import HTTPResponse
from io import BytesIO
from threading import Event
from types import SimpleNamespace

import pytest

from tool._call_control import CallControl, current_call
from tool.streetview_query import _streetview as street


def _get(timeout=5.0):
    return street._http_bytes("https://streetview.invalid/image", headers={}, timeout_sec=timeout,
                              error_prefix="test")


def _wire_response(wire):
    response = HTTPResponse(SimpleNamespace(makefile=lambda mode: BytesIO(wire)))
    response.begin()
    return response


def test_place_lookup_reconnects_before_send_and_never_replays_a_lost_response(monkeypatch):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "test-places-key")

    class Partial(BytesIO):
        def read(self):
            raise ConnectionResetError()

    outcomes = [socket.gaierror(socket.EAI_AGAIN, "temporary DNS failure"), Partial()]

    def urlopen(request, timeout):
        assert timeout > 0 and request.get_method() == "POST"
        assert request.unredirected_hdrs["X-goog-api-key"] == "test-places-key"
        assert "X-goog-api-key" not in request.headers
        result = outcomes.pop(0)
        if isinstance(result, OSError):
            raise result
        return result

    monkeypatch.setattr(street.urllib.request, "urlopen", urlopen)
    with pytest.raises(street.EngineUnavailableError) as failure:
        street._google_place_point("景福宫", "KR")
    assert failure.value.error_code == "remote_disconnected"
    assert failure.value.diagnostics["retry_count"] == 1 and not outcomes


def test_retry_spends_remaining_request_budget(monkeypatch):
    now = 100.0
    timeouts = []

    def advance(seconds):
        nonlocal now
        now += seconds

    def open_response(request, timeout):
        timeouts.append(timeout)
        if len(timeouts) == 1:
            advance(3.0)
            # HTTPResponse.read1 reports EOF even if the declared body was truncated.
            return _wire_response(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\na")
        return BytesIO(b"ok")

    monkeypatch.setattr(street, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    monkeypatch.setattr(street.urllib.request, "urlopen", open_response)
    assert _get() == b"ok"
    assert timeouts == pytest.approx([5.0, 2.0 - street._HTTP_RETRY_DELAY_SEC])


def test_trickling_body_is_stopped_at_deadline(monkeypatch):
    now = 100.0
    reads = 0

    class Trickle(BytesIO):
        def read1(self, size):
            nonlocal now, reads
            assert 0 < size <= 64 * 1024
            now += 0.5
            reads += 1
            return b"x"

    monkeypatch.setattr(street, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(street.urllib.request, "urlopen", lambda *a, **kw: Trickle())
    with pytest.raises(street.EngineUnavailableError) as failure:
        _get(1.0)
    assert reads == 2
    assert failure.value.error_code == "timeout"
    assert failure.value.diagnostics == {"retry_count": 0, "transport_stage": "response_body"}


@pytest.mark.parametrize("wire", [
    b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n",
    b"HTTP/1.1 200 OK\r\n\r\n12345",
])
def test_body_size_limit_with_and_without_length(monkeypatch, wire):
    response = _wire_response(wire)
    monkeypatch.setattr(street, "_HTTP_MAX_RESPONSE_BYTES", 4)
    monkeypatch.setattr(street.urllib.request, "urlopen", lambda *a, **kw: response)
    with pytest.raises(street.EngineUnavailableError) as failure:
        _get()
    assert response.closed
    assert failure.value.error_code == "response_too_large"
    assert failure.value.diagnostics == {"retry_count": 0, "transport_stage": "response_body"}


def test_call_deadline_and_cancellation_during_download(monkeypatch):
    now = street.time.monotonic()
    control = CallControl(deadline=now + 2.0)
    token = current_call.set(control)
    timeouts = []

    class CancelledDownload(BytesIO):
        def read1(self, size):
            control.cancelled.set()
            return super().read1(size)

    def open_response(request, timeout):
        timeouts.append(timeout)
        return CancelledDownload(b"partial")

    monkeypatch.setattr(street.urllib.request, "urlopen", open_response)
    try:
        with pytest.raises(street.EngineUnavailableError) as failure:
            _get()
        assert len(timeouts) == 1 and 0 < timeouts[0] <= 2.0
        assert failure.value.error_code == "cancelled"
        assert failure.value.diagnostics == {"retry_count": 0, "transport_stage": "response_body"}
    finally:
        current_call.reset(token)


def test_cancel_while_waiting_to_retry(monkeypatch):
    class CancelOnBackoff(Event):
        def wait(self, timeout=None):
            assert timeout == street._HTTP_RETRY_DELAY_SEC
            self.set()
            return True

    attempts = []

    def disconnect(request, timeout):
        attempts.append(timeout)
        raise ConnectionResetError()

    monkeypatch.setattr(street.urllib.request, "urlopen", disconnect)
    token = current_call.set(CallControl(cancelled=CancelOnBackoff()))
    try:
        with pytest.raises(street.EngineUnavailableError) as failure:
            _get()
        assert len(attempts) == 1
        assert failure.value.error_code == "cancelled"
        assert failure.value.diagnostics == {"retry_count": 0, "transport_stage": "before_response_headers"}
    finally:
        current_call.reset(token)
