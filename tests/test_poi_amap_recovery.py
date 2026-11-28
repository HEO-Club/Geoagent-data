from http.client import IncompleteRead
from io import BytesIO
import json
import ssl
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

from tool._call_control import CallControl, current_call
from tool.poi_search import _amap as amap


def search(top_k=1, *, allow_retry=True):
    provider = amap.AmapPoiSearchProvider(api_key="not-a-live-key", endpoint="https://example.test/place",
                                         timeout_sec=10)
    request = amap.PoiSearchRequest(mode="text", top_k=top_k, keywords="公园", allow_amap_retry=allow_retry)
    return provider.search(request)


def install_responses(monkeypatch, outcomes):
    calls = []
    replies = iter(outcomes)

    def urlopen(request, timeout):
        calls.append((parse_qs(urlsplit(request.full_url).query)["page"][0], timeout))
        outcome = next(replies)
        if isinstance(outcome, BaseException):
            raise outcome
        status, payload = outcome
        stream = BytesIO(json.dumps(payload).encode())
        if status >= 400:
            raise HTTPError(request.full_url, status, "private-request-url", {}, stream)
        stream.status = status
        return stream

    monkeypatch.setattr(amap.urllib.request, "urlopen", urlopen)
    return calls


@pytest.mark.parametrize("failure", [
    TimeoutError(), ssl.SSLEOFError(), ConnectionResetError(), IncompleteRead(b"", 8),
    (503, {}), (200, {"status":"0","infocode":"10016","info":"SERVER_IS_BUSY"}),
    (200, {"status":"0","infocode":"20003","info":"UNKNOWN_ERROR"}),
])
def test_retries_transient_search_page_without_nested_attempts(monkeypatch, failure):
    calls = install_responses(monkeypatch, [failure, failure])
    with pytest.raises(amap.EngineUnavailableError) as raised:
        search()
    assert len(calls) == 2
    assert 0 < calls[0][1] <= 5 < calls[1][1] <= 10
    diagnostics = raised.value.diagnostics
    assert diagnostics["amap_attempt_count"] == 2 and diagnostics["retry_count"] == 1
    assert len(diagnostics["attempts"]) == 1
    assert "not-a-live-key" not in str(diagnostics)
    assert "private-request-url" not in str(raised.value)


@pytest.mark.parametrize("failure", [
    ssl.SSLCertVerificationError(),
    (401, {}), (403, {}), (429, {}), (503, {"status":"0","info":"INVALID_USER_KEY","infocode":"10001"}),
    (200, {"status":"0","info":"DAILY_QUERY_OVER_LIMIT","infocode":"10003"}),
    (200, {"status":"0","info":"INVALID_PARAMS","infocode":"20000"}),
])
def test_permanent_errors_do_not_authorize_fallback(monkeypatch, failure):
    calls = install_responses(monkeypatch, [failure])
    with pytest.raises(amap.EngineUnavailableError) as raised:
        search()
    assert len(calls) == 1
    assert "amap_attempt_count" not in raised.value.diagnostics


def test_second_result_can_be_permanent(monkeypatch):
    calls = install_responses(monkeypatch, [TimeoutError(), (403,{})])
    with pytest.raises(amap.EngineUnavailableError) as raised:
        search()
    assert len(calls) == 2 and raised.value.diagnostics["retry_count"] == 1
    assert "amap_attempt_count" not in raised.value.diagnostics


def test_failed_second_page_does_not_replay_first_page(monkeypatch):
    first = [{"id":str(i)} for i in range(25)]
    calls = install_responses(monkeypatch, [(200, {"status":"1","pois":first}),
                                            TimeoutError(), (200, {"status":"1","pois":[]})])
    assert search(26)["pois"] == first
    assert [page for page, _ in calls] == ["1", "2", "2"]


def test_empty_first_page_returns_normally(monkeypatch):
    calls = install_responses(monkeypatch, [(200, {"status":"1","pois":[]})])
    assert search()["pois"] == []
    assert len(calls) == 1


def test_first_stalled_connection_leaves_only_remaining_time_for_retry(monkeypatch):
    elapsed = 0.0
    timeouts = []

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    def urlopen(request, timeout):
        timeouts.append(timeout)
        advance(timeout)
        raise TimeoutError()

    monkeypatch.setattr(amap, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=advance))
    monkeypatch.setattr(amap.urllib.request, "urlopen", urlopen)
    with pytest.raises(amap.EngineUnavailableError) as raised:
        search()
    assert len(timeouts) == 2 and 0 < timeouts[1] < timeouts[0] <= 5
    assert elapsed == pytest.approx(10, abs=0.01)
    assert raised.value.diagnostics["amap_attempt_count"] == 2


def test_cancel_during_first_attempt_prevents_retry(monkeypatch):
    calls = []
    control = CallControl()

    def urlopen(request, timeout):
        calls.append(request)
        control.cancelled.set()
        raise TimeoutError()

    monkeypatch.setattr(amap.urllib.request, "urlopen", urlopen)
    token = current_call.set(control)
    try:
        with pytest.raises(amap.EngineUnavailableError) as raised:
            search()
    finally:
        current_call.reset(token)
    assert len(calls) == 1 and raised.value.error_code == "cancelled"
    assert "amap_attempt_count" not in raised.value.diagnostics


def test_legacy_caller_does_not_retry_http_status(monkeypatch):
    calls = install_responses(monkeypatch, [(503, {})])
    with pytest.raises(amap.EngineUnavailableError):
        search(allow_retry=False)
    assert len(calls) == 1
