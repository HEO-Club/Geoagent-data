"""OpenSky transport retry boundaries with neither real credentials nor network I/O."""
import http.client
import ssl
import subprocess
import urllib.error
import urllib.request
from io import BytesIO
from unittest.mock import MagicMock, Mock

import pytest

from tool import _http_retry
from tool._call_control import CallControl, current_call
from tool._network_errors import HttpCallCancelled
from tool.flight_data_query import _transport


URL = "https://opensky.invalid/api/states/all"
TEST_SECRET = "dummy-opensky-client-secret"
TEST_TOKEN = "dummy-opensky-bearer-token"


def _handshake_eof(*args, **kwargs):
    # Go through the stdlib connect() frame used to establish that nothing was sent.
    # Both the socket and TLS context are local doubles.
    connection = http.client.HTTPSConnection("opensky.invalid")
    connection._create_connection = Mock(return_value=Mock())
    connection._context = Mock()
    connection._context.wrap_socket.side_effect = ssl.SSLEOFError("TLS handshake EOF")
    try:
        connection.connect()
    except ssl.SSLEOFError as exc:
        raise urllib.error.URLError(exc) from exc


@pytest.fixture
def clients(monkeypatch):
    opener = Mock(side_effect=_handshake_eof)
    curl = Mock(return_value=b"actual response")
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    monkeypatch.setattr(_transport.shutil, "which", lambda name: "/test/curl")
    monkeypatch.setattr(_transport, "_curl_read", curl)
    monkeypatch.setattr(_http_retry.time, "sleep", lambda seconds: None)
    return opener, curl


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_proven_handshake_eof_switches_transport_within_retry_budget(clients, method):
    opener, curl = clients
    request = urllib.request.Request(URL, data=b"test=1" if method == "POST" else None)
    diagnostics = {}
    assert _transport.read_opensky(request, timeout=5, max_attempts=2, diagnostics=diagnostics) == b"actual response"
    assert opener.call_count == 1
    curl.assert_called_once()
    assert diagnostics["retry_count"] == 1


def test_single_attempt_does_not_launch_curl(clients):
    opener, curl = clients
    with pytest.raises(urllib.error.URLError):
        _transport.read_opensky(urllib.request.Request(URL), timeout=5, max_attempts=1, diagnostics={})
    assert opener.call_count == 1
    curl.assert_not_called()


def test_curl_failure_is_final_with_spare_python_attempts(clients):
    opener, curl = clients
    curl.side_effect = TimeoutError("curl timed out")
    with pytest.raises(TimeoutError):
        _transport.read_opensky(urllib.request.Request(URL), timeout=5, max_attempts=3, diagnostics={})
    assert opener.call_count == 1
    curl.assert_called_once()


def test_missing_curl_keeps_the_original_python_retry(monkeypatch, clients):
    opener, curl = clients
    monkeypatch.setattr(_transport.shutil, "which", lambda name: None)
    def first_eof_then_response(*args, **kwargs):
        if opener.call_count == 1:
            _handshake_eof()
        return BytesIO(b"urllib retry")

    opener.side_effect = first_eof_then_response
    diagnostics = {}
    assert _transport.read_opensky(urllib.request.Request(URL), timeout=5, max_attempts=2, diagnostics=diagnostics) == b"urllib retry"
    assert opener.call_count == 2
    assert diagnostics["retry_count"] == 1
    curl.assert_not_called()


@pytest.mark.parametrize("error", [
    ssl.SSLCertVerificationError("untrusted certificate"),
    urllib.error.HTTPError(URL, 401, "Unauthorized", {}, None),
    urllib.error.HTTPError(URL, 403, "Forbidden", {}, None),
    urllib.error.HTTPError(URL, 429, "Too Many Requests", {}, None),
])
def test_certificate_and_http_errors_remain_visible_without_switching(clients, error):
    opener, curl = clients
    opener.side_effect = error
    with pytest.raises(type(error)) as caught:
        _transport.read_opensky(urllib.request.Request(URL), timeout=5, max_attempts=3, diagnostics={})
    assert caught.value is error
    assert opener.call_count == 1
    curl.assert_not_called()


@pytest.mark.parametrize("at_read", [False, True])
def test_oauth_is_not_replayed_without_proof_of_pre_send_failure(clients, at_read):
    opener, curl = clients
    error = ssl.SSLEOFError("TLS EOF with unknown send status")
    if at_read:
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.side_effect = error
        opener.side_effect = None
        opener.return_value = response
    else:
        opener.side_effect = error
    with pytest.raises(ssl.SSLEOFError):
        _transport.read_opensky(urllib.request.Request(URL, data=b"grant_type=client_credentials"),
                                timeout=5, max_attempts=3, diagnostics={})
    assert opener.call_count == 1
    curl.assert_not_called()


@pytest.mark.parametrize("cancel", [False, True])
def test_stop_between_transports_prevents_curl(clients, cancel):
    opener, curl = clients
    control = CallControl()
    def stop_then_eof(*args, **kwargs):
        if cancel:
            control.cancelled.set()
        else:
            control.deadline = 0
        _handshake_eof()

    opener.side_effect = stop_then_eof
    token = current_call.set(control)
    try:
        with pytest.raises(HttpCallCancelled if cancel else TimeoutError):
            _transport.read_opensky(urllib.request.Request(URL), timeout=5, max_attempts=3, diagnostics={})
    finally:
        current_call.reset(token)
    assert opener.call_count == 1
    curl.assert_not_called()


@pytest.fixture
def curl_subprocess(monkeypatch):
    process = MagicMock()
    process.__enter__.return_value = process
    process.returncode = 0
    process.poll.return_value = 0
    launch = Mock(return_value=process)
    monkeypatch.setattr(_transport.subprocess, "Popen", launch)
    return process, launch


def test_curl_receives_sensitive_fields_through_stdin_only(curl_subprocess):
    process, launch = curl_subprocess
    process.communicate.return_value = (b'{"data":1}\n200', b"")
    request = urllib.request.Request(
        URL, data=("client_secret=" + TEST_SECRET).encode(),
        headers={"Authorization": "Bearer " + TEST_TOKEN},
    )
    request.add_unredirected_header("Proxy-Authorization", "Basic dummy-proxy-secret")
    assert _transport._curl_read("/test/curl", request, 5) == b'{"data":1}'
    launch.assert_called_once()
    args = launch.call_args.args[0]
    assert "--disable" in args and "--config" in args
    assert "--insecure" not in args and "-k" not in args
    assert not any(value in repr(args) for value in (TEST_TOKEN, TEST_SECRET, URL))
    stdin = process.communicate.call_args_list[0]
    config = stdin.kwargs.get("input") or stdin.args[0]
    if isinstance(config, bytes):
        config = config.decode()
    assert all(value in config for value in (TEST_TOKEN, TEST_SECRET, URL))
    assert "dummy-proxy-secret" not in config


@pytest.mark.parametrize("status", [401, 403, 429, 503])
def test_curl_preserves_upstream_status_without_leaking_body(curl_subprocess, status):
    process, _ = curl_subprocess
    process.communicate.return_value = (f"upstream body {TEST_SECRET}\n{status}".encode(), b"")
    with pytest.raises(urllib.error.HTTPError) as caught:
        _transport._curl_read("/test/curl", urllib.request.Request(URL), 5)
    assert caught.value.code == status
    assert TEST_SECRET not in str(caught.value)


def test_curl_reaps_child_when_the_mcp_call_is_cancelled(curl_subprocess):
    process, _ = curl_subprocess
    control = CallControl()
    process.poll.return_value = None
    def interrupted(*args, **kwargs):
        if not control.cancelled.is_set():
            control.cancelled.set()
            raise subprocess.TimeoutExpired(["/test/curl"], 0.25)
        return b"", b""

    process.communicate.side_effect = interrupted
    token = current_call.set(control)
    try:
        with pytest.raises(HttpCallCancelled):
            _transport._curl_read("/test/curl", urllib.request.Request(URL), 5)
    finally:
        current_call.reset(token)
    process.kill.assert_called_once()
    assert process.communicate.call_args_list[-1].args == ()
