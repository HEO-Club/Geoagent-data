"""Offline checks for IRI serialization and transport diagnostics."""

import http.client
import socket
import ssl
import time
import urllib.error
import urllib.request
from io import BytesIO
from unittest.mock import Mock

import pytest

from tool import _http_safety as safety, execute
from tool._call_control import CallControl, current_call
from tool.contract import RuntimeContext
from tool.mcp.session import observation_payload
from tool.web_page_read import _read


def open_page(inputs, ctx=None):
    return execute("web_page_read", "open_result", purpose="读取网页", inputs=inputs, ctx=ctx)


@pytest.mark.parametrize("use_handle", [False, True])
def test_unicode_page_request_uses_idna_and_utf8_once(monkeypatch, use_handle):
    url = "https://例子.example:8443/新闻/%E5%9B%BE?名=铁路 桥&x=%2F+z#日"
    expected = ("https://xn--fsqu00a.example:8443/%E6%96%B0%E9%97%BB/%E5%9B%BE"
                "?%E5%90%8D=%E9%93%81%E8%B7%AF%20%E6%A1%A5&x=%2F+z#%E6%97%A5")
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    lookup = Mock(return_value={"93.184.216.34"})
    monkeypatch.setattr(safety, "_resolved_addresses", lookup)
    response = BytesIO(b"")
    response.status = 200
    response.geturl = lambda: expected
    response.headers = {"Content-Type": "text/html"}
    opener = Mock()
    opener.open.return_value = response
    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: opener)
    ctx = RuntimeContext(extras={"_web_search_results": {"ws_1": {"result_id": "ws_1", "url": url}}})
    obs = open_page({"result_id": "ws_1"} if use_handle else {"url": url}, ctx)
    assert obs.ok, obs.error
    assert opener.open.call_args.args[0].full_url == expected
    lookup.assert_called_with("xn--fsqu00a.example", 8443)
    assert safety.normalize_http_url(expected) == expected


@pytest.mark.parametrize(("error", "code", "attempts"), [
    (ssl.SSLCertVerificationError(), "tls_certificate_failed", 1),
    (ssl.SSLEOFError(), "tls_eof", 3),
    (http.client.RemoteDisconnected(), "remote_disconnected", 3),
    (TimeoutError(), "timeout", 3),
])
def test_page_open_reports_transport_cause(monkeypatch, error, code, attempts):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(safety, "_resolved_addresses", lambda *args: {"93.184.216.34"})
    opener = Mock()
    opener.open.side_effect = urllib.error.URLError(error)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: opener)
    obs = open_page({"url": "https://news.example/新闻"})
    assert not obs.ok and obs.error_code == code
    assert opener.open.call_count == attempts
    expected = {"provider": "http", "stage": "transport", "provider_code": code,
                "transport_stage": "before_headers", "endpoint_host": "news.example",
                "retry_count": attempts - 1, "body_status": "unavailable", "source_role": "primary"}
    assert expected.items() <= obs.diagnostics.items()


@pytest.mark.parametrize("phase", ["connect", "tls_handshake", "send_request", "wait_headers"])
def test_pinned_https_reports_which_io_operation_timed_out(monkeypatch, phase):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(safety, "_resolved_addresses", lambda *args: {"93.184.216.34"})
    tcp = Mock()
    dial = Mock(return_value=tcp)
    secured = Mock()
    handshake = Mock(return_value=secured)
    if phase == "connect":
        dial.side_effect = TimeoutError()
    elif phase == "tls_handshake":
        handshake.side_effect = TimeoutError()
    elif phase == "send_request":
        secured.sendall.side_effect = TimeoutError()
    else:
        secured.makefile.return_value.readline.side_effect = TimeoutError()
    monkeypatch.setattr(socket, "create_connection", dial)
    monkeypatch.setattr(ssl.SSLContext, "wrap_socket", handshake)

    def opener(*handlers):
        https = next(h for h in handlers if isinstance(h, safety.PublicPageHTTPSHandler))

        def open_request(req, timeout):
            req.timeout = timeout
            return https.https_open(req)

        return Mock(open=open_request)

    monkeypatch.setattr(urllib.request, "build_opener", opener)
    obs = open_page({"url": "https://news.example/article"})
    assert not obs.ok and obs.error_code == "timeout"
    assert obs.diagnostics["transport_stage"] == phase
    assert obs.diagnostics["retry_count"] == 2
    assert dial.call_args.args[0] == ("93.184.216.34", 443)
    if phase != "connect":
        assert handshake.call_args.kwargs["server_hostname"] == "news.example"


def test_stalled_first_connection_leaves_time_for_fresh_request(monkeypatch):
    clock = [100.0]
    timeouts = []
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("WEB_PAGE_READ_TIMEOUT_SEC", "30")
    monkeypatch.setattr(safety, "_resolved_addresses", lambda *args: {"93.184.216.34"})

    def connect(request, timeout):
        timeouts.append(timeout)
        if len(timeouts) == 1:
            clock[0] += timeout
            raise TimeoutError()
        article = b"<html><article>" + b"Real article text. " * 40 + b"</article></html>"
        return framed_response(f"Content-Length: {len(article)}\r\n", article)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: Mock(open=connect))
    obs = open_page({"url": "https://news.example/article"})
    assert obs.ok, obs.error
    assert obs.diagnostics["retry_count"] == 1
    assert timeouts == [15.0, 15.0]


def test_redirect_shares_first_header_budget(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("WEB_PAGE_READ_TIMEOUT_SEC", "30")
    monkeypatch.setattr(safety, "_resolved_addresses", lambda *args: {"93.184.216.34"})
    timeouts = []

    def build_opener(*handlers):
        redirect = next(h for h in handlers if isinstance(h, safety.PublicHttpRedirectHandler))
        budget = next(h for h in handlers if isinstance(h, _read._HeaderDeadline))

        def open_with_redirect(request, timeout):
            request.timeout = timeout
            timeouts.append(budget.https_request(request).timeout)
            if len(timeouts) == 1:
                clock[0] += 10
                next_request = redirect.redirect_request(request, None, 302, "Found", {}, "https://articles.example/news")
                next_request.timeout = request.timeout
                timeouts.append(budget.https_request(next_request).timeout)
                clock[0] += next_request.timeout
                raise TimeoutError()
            article = b"<html><article>" + b"Real article text. " * 40 + b"</article></html>"
            return framed_response(f"Content-Length: {len(article)}\r\n", article)

        return Mock(open=open_with_redirect)

    monkeypatch.setattr(urllib.request, "build_opener", build_opener)
    obs = open_page({"url": "https://news.example/start"})
    assert obs.ok, obs.error
    assert timeouts == [15, 5, 15]
    assert obs.diagnostics["retry_count"] == 1


def test_body_can_use_remaining_budget_after_fast_headers(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("WEB_PAGE_READ_TIMEOUT_SEC", "30")
    monkeypatch.setattr(safety, "_resolved_addresses", lambda *args: {"93.184.216.34"})
    response = framed_response("Content-Length: 5\r\n", b"hello")
    sock = Mock()
    response.fp.raw = Mock(_sock=sock)
    read = response.read1

    def read_slow_body(size):
        if clock[0] == 101:
            assert sock.settimeout.call_args.args == (29.0,)
            clock[0] += 20
        return read(size)

    response.read1 = read_slow_body

    def connect(request, timeout):
        assert timeout == 15.0
        clock[0] += 1
        return response

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: Mock(open=connect))
    obs = open_page({"url": "https://news.example/article"})
    assert obs.ok, obs.error
    assert obs.diagnostics["retry_count"] == 0


def test_cancelled_first_attempt_skips_retry(monkeypatch):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(safety, "_resolved_addresses", lambda *args: {"93.184.216.34"})
    control = CallControl()

    def cancel_and_timeout(*args, **kwargs):
        control.cancelled.set()
        raise TimeoutError()

    opener = Mock()
    opener.open.side_effect = cancel_and_timeout
    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: opener)
    token = current_call.set(control)
    try:
        obs = open_page({"url": "https://news.example/article"})
    finally:
        current_call.reset(token)
    assert not obs.ok and obs.error_code == "cancelled"
    assert opener.open.call_count == 1
    assert obs.diagnostics["retry_count"] == 0


@pytest.mark.parametrize(("status", "code"), [
    (404, "http_not_found"), (418, "http_client_error"), (429, "rate_limited"), (503, "http_server_error"),
])
def test_http_status_does_not_disclose_remote_error_page(monkeypatch, status, code):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(safety, "_resolved_addresses", lambda *args: {"93.184.216.34"})
    body = BytesIO(b"<html>PRIVATE-PROVIDER-ERROR-PAGE</html>")
    url = "https://news.example/status"
    opener = Mock()
    opener.open.side_effect = urllib.error.HTTPError(url, status, "private message", None, body)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: opener)
    obs = open_page({"url": url}, RuntimeContext())
    assert not obs.ok and obs.error_code == code
    if status in (404, 429, 503):
        assert f"HTTP {status}" in obs.error and "另一独立来源的 result_id" in obs.error
        assert "正文尚未核实" in obs.error
        assert obs.diagnostics["next_action"] == "try_alternate_html"
    else:
        assert obs.error == f"网页 HTTP {status}"
    assert "private" not in obs.error.lower()
    expected = {"provider": "http", "stage": "response", "http_status": status,
                "endpoint_host": "news.example", "provider_code": code, "retry_count": 0,
                "body_status": "unavailable", "source_role": "primary"}
    assert expected.items() <= obs.diagnostics.items()
    assert body.closed and opener.open.call_count == 1


def test_resolver_failure_is_distinct_from_unsafe_destination(monkeypatch):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(socket, "getaddrinfo", Mock(side_effect=socket.gaierror()))
    obs = open_page({"url": "https://news.example/"})
    assert obs.error_code == "dns_resolution_failed" and obs.diagnostics["stage"] == "resolve"
    blocked = open_page({"url": "http://127.0.0.1/"}, RuntimeContext())
    assert blocked.error_code == "unsafe_url" and blocked.diagnostics["stage"] == "resolve"
    assert "127.0.0.1" not in str(observation_payload(blocked))
    assert "另一独立来源的 result_id" in blocked.error and "正文尚未核实" in blocked.error


@pytest.mark.parametrize(("addresses", "kind"), [
    ({"93.184.216.34", "10.1.2.3"}, "mixed_public_nonpublic"),
    ({"10.1.2.3"}, "non_public"),
])
def test_unsafe_page_dns_class_reaches_mcp_without_addresses(monkeypatch, addresses, kind):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(safety, "_resolved_addresses", lambda *args: addresses)
    monkeypatch.setattr(socket, "create_connection", Mock(side_effect=AssertionError("must not connect")))
    obs = open_page({"url": "https://news.example/article"})
    payload = observation_payload(obs)
    assert payload["error_code"] == "unsafe_url"
    assert payload["diagnostics"]["dns_address_class"] == kind
    assert payload["diagnostics"]["transport_stage"] == "resolve"
    assert all(address not in str(payload) for address in addresses)


def test_address_change_before_socket_connect_stays_blocked_and_redacted(monkeypatch):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    public = {"93.184.216.34"}
    monkeypatch.setattr(safety, "_resolved_addresses", Mock(side_effect=[public, public | {"10.1.2.3"}]))
    dial = Mock(side_effect=AssertionError("must not connect"))
    monkeypatch.setattr(socket, "create_connection", dial)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: Mock(
        open=lambda request, timeout: safety._pinned_connect((request.host, 443), timeout),
    ))
    payload = observation_payload(open_page({"url": "https://news.example/article"}))
    assert payload["error_code"] == "unsafe_url" and payload["diagnostics"]["stage"] == "resolve"
    assert payload["diagnostics"]["dns_address_class"] == "mixed_public_nonpublic"
    assert "10.1.2.3" not in str(payload)
    dial.assert_not_called()


def test_redirect_validates_normalized_destination(monkeypatch):
    lookup = Mock(return_value={"93.184.216.34"})
    monkeypatch.setattr(safety, "_resolved_addresses", lookup)
    redirected = safety.PublicHttpRedirectHandler().redirect_request(
        urllib.request.Request("https://news.example"), None, 302, "Found", {},
        "https://%E4%BE%8B%E5%AD%90.example/铁路%20桥",
    )
    assert redirected.full_url == "https://xn--fsqu00a.example/%E9%93%81%E8%B7%AF%20%E6%A1%A5"
    lookup.assert_called_once_with("xn--fsqu00a.example", 443)


def framed_response(headers, body, status=200):
    wire = f"HTTP/1.1 {status} Test\r\nContent-Type: text/html\r\n{headers}\r\n".encode("ascii") + body
    sock = Mock()
    sock.makefile.return_value = BytesIO(wire)
    response = http.client.HTTPResponse(sock, method="GET")
    response.url = "https://articles.example/news?secret=private"
    response.begin()
    return response


@pytest.mark.parametrize("recover", [False, True])
def test_short_http_body_uses_existing_retry_without_delivering_partial_text(monkeypatch, recover):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(safety, "_resolved_addresses", lambda *args: {"93.184.216.34"})
    html = b"<html><title>Full</title><article>" + b"Real article text. " * 24 + b"</article></html>"
    responses = [html[:200], html] if recover else [html[:200]] * 3
    opener = Mock()
    opener.open.side_effect = [framed_response(f"Content-Length: {len(html)}\r\n", body) for body in responses]
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: opener)
    obs = open_page({"url": "https://news.example/redirect"})
    assert opener.open.call_count == len(responses)
    assert obs.diagnostics["retry_count"] == len(responses) - 1
    assert obs.diagnostics["endpoint_host"] == "articles.example"
    if recover:
        assert obs.ok and obs.result["title"] == "Full"
        assert obs.diagnostics["excerpt_chars"] > 200
    else:
        assert not obs.ok and obs.result is None and obs.error_code == "remote_disconnected"
        assert obs.diagnostics["transport_stage"] == "read_body"
        assert "secret" not in str(obs) and "private" not in str(obs)


def test_redirect_timeout_records_target_host_before_headers(monkeypatch):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(safety, "_resolved_addresses", lambda *args: {"93.184.216.34"})

    def build_opener(*handlers):
        redirect = next(h for h in handlers if isinstance(h, safety.PublicHttpRedirectHandler))
        def open_redirect(request, timeout):
            redirect.redirect_request(request, None, 302, "Found", {}, "https://articles.example/post?secret=private")
            raise TimeoutError()
        return Mock(open=open_redirect)

    monkeypatch.setattr(urllib.request, "build_opener", build_opener)
    obs = open_page({"url": "https://news.example/start"})
    assert obs.error_code == "timeout" and obs.diagnostics["retry_count"] == 2
    assert obs.diagnostics["endpoint_host"] == "articles.example"
    assert obs.diagnostics["transport_stage"] == "before_headers" and "secret" not in str(obs)


def test_body_timeout_names_response_host_and_read_stage(monkeypatch):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(safety, "_resolved_addresses", lambda *args: {"93.184.216.34"})

    def stalled_body(*args, **kwargs):
        response = framed_response("Content-Length: 200\r\n", b"")
        response.read1 = Mock(side_effect=TimeoutError())
        return response

    opener = Mock()
    opener.open.side_effect = stalled_body
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: opener)
    obs = open_page({"url": "https://news.example/start"})
    assert obs.error_code == "timeout" and opener.open.call_count == 3
    assert obs.diagnostics["transport_stage"] == "read_body"
    assert obs.diagnostics["endpoint_host"] == "articles.example" and "secret" not in str(obs)


@pytest.mark.parametrize(("status", "headers", "body", "expected"), [
    (204, "Content-Length: 100\r\n", b"", b""),
    (200, "Content-Length: 0\r\n", b"", b""),
    (200, "", b"abcd", b"abcd"),
    (200, "Transfer-Encoding: chunked\r\nContent-Length: 100\r\n", b"4\r\nabcd\r\n0\r\n\r\n", b"abcd"),
    (200, "Content-Length: 100\r\n", b"abcdef", None),
    (200, "", b"abcdef", None),
])
def test_limited_body_respects_http_framing_and_size_limit(status, headers, body, expected):
    with framed_response(headers, body, status) as response:
        assert _read._read_limited(response, 4, time.monotonic() + 2) == expected
