"""Exercise Commons original downloads with an operator-configured HTTPS proxy."""

import http.client
import io
import json
import ssl
import urllib.request
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import urllib3

from tool.video_frame_extract import _commons_curl, _extract


MEDIA = "https://upload.wikimedia.org/wikipedia/commons/8/8f/clip.webm"
PROXY = "http://test-reader:example-password@proxy.example:3128"


def configure_proxy(monkeypatch, settings, *, bypass=False):
    monkeypatch.setattr(urllib.request, "getproxies", lambda: settings)
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda host: bypass)


@pytest.mark.parametrize("proxy", [PROXY, "https://proxy.example:443"])
def test_official_original_uses_configured_https_route(monkeypatch, proxy):
    configure_proxy(monkeypatch, {"https": proxy, "http": "http://other.example:8080"})
    assert _commons_curl.commons_https_proxy(MEDIA) == proxy


@pytest.mark.parametrize("settings,bypass,url", [
    ({}, False, MEDIA),
    ({"http": PROXY}, False, MEDIA),
    ({"https": PROXY}, True, MEDIA),
    ({"https": PROXY}, False, MEDIA.replace("upload.wikimedia.org", "media.example")),
    ({"https": PROXY}, False, MEDIA.replace("/8/8f/", "/thumb/8/8f/")),
    ({"https": PROXY}, False, MEDIA.replace("https:", "http:")),
])
def test_direct_requests_keep_their_existing_transport(monkeypatch, settings, bypass, url):
    configure_proxy(monkeypatch, settings, bypass=bypass)
    assert _commons_curl.commons_https_proxy(url) is None


def test_tunnel_uses_public_peer_and_verifies_the_original_hostname(monkeypatch):
    peers = {"93.184.216.34", "93.184.216.35"}
    monkeypatch.setattr(_extract, "verified_commons_addresses", lambda url: peers)
    pool = Mock()
    pool.request.side_effect = lambda *a, **kw: io.BytesIO(b"clip")
    factory = Mock(return_value=pool)
    monkeypatch.setattr(urllib3, "ProxyManager", factory)
    host = "upload.wikimedia.org"
    for attempt, peer in enumerate(sorted(peers)):
        with _extract._open_commons_proxy(MEDIA, PROXY.replace("http:", "https:"), "test-agent", 3, attempt) as response:
            assert response.read() == b"clip"
        args, config = factory.call_args
        assert args == ("https://proxy.example:3128",)
        assert config["assert_hostname"] == config["server_hostname"] == host
        assert config["ssl_context"].verify_mode == ssl.CERT_REQUIRED
        assert config["proxy_ssl_context"].verify_mode == ssl.CERT_REQUIRED
        assert "proxy-authorization" in {key.lower() for key in config["proxy_headers"]}
        method_url, settings = pool.request.call_args
        assert method_url == ("GET", MEDIA.replace(host, peer))
        assert settings["headers"]["Host"] == host
        assert "proxy-authorization" not in {key.lower() for key in settings["headers"]}
        for flag in ("redirect", "retries", "preload_content", "decode_content"):
            assert settings[flag] is False
        assert 0 < settings["timeout"].total <= 3
    assert pool.clear.call_count == len(peers)


class MediaResponse(io.BytesIO):
    def __init__(self, content=b"clip", *, status=200, mime="video/webm", length=None):
        super().__init__(content)
        self.status = status
        self.headers = {"Content-Type": mime}
        if length is not None:
            self.headers["Content-Length"] = str(length)
        if status == 302:
            self.headers["Location"] = "https://media.example/next.webm"


class SmallChunkResponse(MediaResponse):
    def read1(self, size=-1):
        return super().read1(1)


@pytest.mark.parametrize("connection_owns_socket", [True, False])
def test_slow_tunnel_body_reads_share_the_download_deadline(tmp_path, connection_owns_socket):
    response = SmallChunkResponse(b"ok")
    socket = Mock()
    if connection_owns_socket:
        response.connection = SimpleNamespace(sock=socket)
    else:
        response._fp = SimpleNamespace(fp=SimpleNamespace(raw=SimpleNamespace(_sock=socket)))
    remaining = iter([8, 4, 1, 0.5])
    dest = tmp_path / "clip.webm"
    _extract._save_download(response, dest, 8, remaining.__next__, reserve_retry=True)
    assert [call.args[0] for call in socket.settimeout.call_args_list] == [4, 2, 0.5]
    assert dest.read_bytes() == b"ok"


def serve_proxy_responses(monkeypatch, outcomes):
    configure_proxy(monkeypatch, {"https": PROXY})
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(_extract, "_load_dotenv", lambda: None)
    monkeypatch.setattr(_extract, "require_public_page_url", lambda url: url)
    monkeypatch.setattr(_extract, "fetch_commons_once", lambda *a, **kw: pytest.fail("retried directly"))
    calls = []

    @contextmanager
    def open_media(url, proxy, user_agent, timeout, attempt):
        assert url == MEDIA and proxy == PROXY and user_agent and 0 < timeout <= 10
        assert attempt == len(calls)
        value = outcomes[len(calls)]
        calls.append(url)
        if isinstance(value, Exception):
            raise value
        with value:
            yield value

    monkeypatch.setattr(_extract, "_open_commons_proxy", open_media)
    return calls


def test_interrupted_proxy_download_retries_the_same_source_once(monkeypatch, tmp_path):
    calls = serve_proxy_responses(monkeypatch, [
        MediaResponse(b"short", length=9), MediaResponse(b"complete", length=8),
    ])
    dest = tmp_path / "clip.webm"
    assert _extract.HttpVideoFetcher(timeout_sec=10).fetch(MEDIA, dest) == dest
    assert dest.read_bytes() == b"complete"
    assert [path.name for path in tmp_path.iterdir()] == ["clip.webm"]
    assert calls == [MEDIA, MEDIA]


@pytest.mark.parametrize("outcomes,expected", [
    ([MediaResponse(status=302)], "http_error"),
    ([MediaResponse(status=206)], "unsupported_media"),
    ([MediaResponse(status=404)], "video_not_found"),
    ([MediaResponse(b"<html>please wait</html>", mime="text/html")], "unsupported_media"),
    ([SmallChunkResponse(b" <HTML>", mime="application/octet-stream")], "unsupported_media"),
    ([MediaResponse(b"123456789")], "video_too_large"),
    ([MediaResponse(b"short", length=9)], "video_too_large"),
    ([MediaResponse(b"cut", length=7), MediaResponse(b"cut", length=7)], "remote_disconnected"),
    ([ssl.SSLCertVerificationError("example-password")], "tls_certificate_failed"),
    ([http.client.RemoteDisconnected("example-password") for _ in range(2)], "remote_disconnected"),
])
def test_proxy_failure_never_publishes_partial_content(monkeypatch, tmp_path, outcomes, expected):
    calls = serve_proxy_responses(monkeypatch, outcomes)
    with pytest.raises(_extract.ExtractInputError) as exc:
        _extract.HttpVideoFetcher(timeout_sec=10, max_bytes=8).fetch(MEDIA, tmp_path / "clip.webm")
    assert exc.value.error_code == expected
    assert "example-password" not in str(exc.value) + json.dumps(exc.value.diagnostics)
    assert calls == [MEDIA] * len(outcomes)
    assert not list(tmp_path.iterdir())
