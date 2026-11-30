"""Contract tests for the conditional transport on the final Commons media URL."""

import http.client
import io
import ssl
import subprocess
import time
import urllib.error
from pathlib import Path

import pytest

from tool._call_control import CallControl, current_call
from tool.video_frame_extract import _commons_curl as curl
from tool.video_frame_extract import _extract


MEDIA = "https://upload.wikimedia.org/wikipedia/commons/8/8f/clip.webm"


@pytest.fixture(autouse=True)
def direct_connection(monkeypatch):
    # These tests exercise the direct HTTPS and system curl paths on every host.
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})


def phase(error, name):
    error.page_transport_stage = name
    return urllib.error.URLError(error)


class Response(io.BytesIO):
    headers = {"Content-Type": "video/webm", "Content-Length": "4"}
    status = 200

    def __init__(self, url):
        super().__init__(b"clip")
        self.url = url

    def geturl(self):
        return self.url


def python_responses(monkeypatch, responses):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(_extract, "_load_dotenv", lambda: None)
    monkeypatch.setattr(_extract, "require_public_page_url", lambda url: url)
    calls = []

    class Opener:
        def open(self, request, *, timeout):
            calls.append((request.full_url, timeout))
            item = responses[len(calls) - 1]
            if isinstance(item, Exception):
                raise item
            return item

    monkeypatch.setattr(
        _extract.urllib.request, "build_opener", lambda *handlers: Opener()
    )
    return calls


@pytest.mark.parametrize(
    "exception", [TimeoutError, ssl.SSLEOFError, http.client.RemoteDisconnected]
)
def test_handshake_retry_uses_one_curl_and_reports_it(monkeypatch, tmp_path, exception):
    native = python_responses(monkeypatch, [phase(exception(), "tls_handshake")])
    picks, fallback = [], []

    def pick(url, *, timeout):
        picks.append((url, timeout))
        return "/usr/bin/curl"

    def transfer(executable, url, dest, *, deadline, max_bytes, user_agent):
        fallback.append((executable, url, deadline, max_bytes))
        dest.write_bytes(b"clip")
        return dest

    monkeypatch.setattr(_extract, "commons_curl", pick)
    monkeypatch.setattr(_extract, "fetch_commons_once", transfer)
    control = CallControl(deadline=time.monotonic() + 4)
    token = current_call.set(control)
    try:
        dest = _extract.HttpVideoFetcher(timeout_sec=30, max_bytes=6).fetch(
            MEDIA, tmp_path / "test.webm"
        )
    finally:
        current_call.reset(token)
    assert dest.read_bytes() == b"clip"
    assert len(native) == len(picks) == len(fallback) == 1
    _, url, deadline, cap = fallback[0]
    assert url == MEDIA and cap == 6 and deadline <= control.deadline
    assert picks[0][0] == MEDIA and 0 < picks[0][1] <= 4
    info = control.retry_diagnostics()
    assert info["retry_count"] == 1
    assert info["attempts"][0]["retry_transport"] == "system_curl"
    assert info["attempts"][0]["transport_stage"] == "tls_handshake"


@pytest.mark.parametrize(
    "exc,retries",
    [
        (phase(TimeoutError(), "wait_headers"), 1),
        (phase(TimeoutError(), "connect"), 1),
        (phase(ssl.SSLCertVerificationError(), "tls_handshake"), 0),
        (urllib.error.HTTPError(MEDIA, 403, "permission", {}, None), 0),
    ],
)
def test_non_handshake_failure_preserves_native_policy(
    monkeypatch, tmp_path, exc, retries
):
    native = python_responses(monkeypatch, [exc, Response(MEDIA)])
    monkeypatch.setattr(
        _extract,
        "fetch_commons_once",
        lambda *a, **kw: pytest.fail("incorrect curl retry"),
    )
    dest = tmp_path / "test.webm"
    if retries:
        assert _extract.HttpVideoFetcher().fetch(MEDIA, dest).read_bytes() == b"clip"
    else:
        with pytest.raises(_extract.ExtractInputError):
            _extract.HttpVideoFetcher().fetch(MEDIA, dest)
        assert not dest.exists()
    assert len(native) == 1 + retries


def test_unavailable_system_curl_uses_remaining_native_attempt(monkeypatch, tmp_path):
    native = python_responses(
        monkeypatch, [phase(TimeoutError(), "tls_handshake"), Response(MEDIA)]
    )
    monkeypatch.setattr(_extract, "commons_curl", lambda url, *, timeout: None)
    monkeypatch.setattr(
        _extract, "fetch_commons_once", lambda *a, **kw: pytest.fail("no system curl")
    )
    assert (
        _extract.HttpVideoFetcher().fetch(MEDIA, tmp_path / "clip.webm").read_bytes()
        == b"clip"
    )
    assert len(native) == 2


def test_tls_failure_after_redirect_stays_on_the_normal_retry_path(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(_extract, "require_public_page_url", lambda url: url)
    monkeypatch.setattr(_extract, "_load_dotenv", lambda: None)
    monkeypatch.setattr(
        _extract,
        "commons_curl",
        lambda *args, **kwargs: pytest.fail(
            "redirect handshake must not switch transport"
        ),
    )
    native = []

    class RedirectThenRecover:
        def open(self, request, *, timeout):
            native.append(request.full_url)
            if len(native) == 1:
                # urllib propagates its redirect history on the original request.
                request.redirect_dict = {"https://example.org/alternate.webm": 1}
                raise phase(TimeoutError(), "tls_handshake")
            return Response(MEDIA)

    monkeypatch.setattr(
        _extract.urllib.request, "build_opener", lambda *handlers: RedirectThenRecover()
    )
    assert (
        _extract.HttpVideoFetcher().fetch(MEDIA, tmp_path / "clip.webm").read_bytes()
        == b"clip"
    )
    assert native == [MEDIA, MEDIA]


@pytest.mark.parametrize(
    "url",
    [
        MEDIA.replace("https:", "http:"),
        MEDIA.replace("wikimedia.org", "wikimedia.org.example"),
        MEDIA.replace("wikimedia.org", "wikimedia.org:8443"),
        MEDIA.replace("https://", "https://user@"),
        MEDIA.replace("upload.wikimedia.org", "example.com"),
        MEDIA.replace("/8/8f/", "/thumb/8/8f/"),
        MEDIA.replace("clip.webm", "other%2Fclip.webm"),
    ],
)
def test_untrusted_urls_never_select_curl(monkeypatch, url):
    monkeypatch.setattr(curl, "_installed_curl", lambda: "/usr/bin/curl")
    monkeypatch.setattr(curl, "_usable_curl", lambda *args, **kwargs: True)
    assert curl.commons_curl(url) is None


PEER = "93.184.216.34"
CURL = "/usr/bin/curl"


def install_test_curl(
    monkeypatch,
    *,
    status=200,
    mime="video/webm",
    body=b"video",
    reported_size=None,
    peer=PEER,
    verified=0,
    returncode=0,
    stall=None,
    separator="\n",
):
    """Stand in only for the subprocess. URL policy and file validation stay real."""
    monkeypatch.setattr(curl, "_installed_curl", lambda: CURL)
    monkeypatch.setattr(curl, "_usable_curl", lambda *args: True)
    monkeypatch.setattr(curl, "require_public_page_url", lambda url: url)
    monkeypatch.setattr(curl, "_page_addresses", lambda host, port: {PEER})
    created = []

    class Process:
        def __init__(self, args, **kwargs):
            self.args = args
            self.config = None
            self.returncode = None
            self.killed = False
            self.path = Path(args[args.index("--output") + 1])
            created.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def poll(self):
            return self.returncode

        def kill(self):
            self.killed = True
            self.returncode = -9

        def communicate(self, config=None, timeout=None):
            if self.killed:
                return b"", None
            self.config = config
            self.path.write_bytes(body)
            if stall:
                stall()
                raise subprocess.TimeoutExpired("curl", timeout)
            size = len(body) if reported_size is None else reported_size
            self.returncode = returncode
            return separator.join(
                (f"{status:03d}", mime, str(size), peer, str(verified))
            ).encode(), None

    monkeypatch.setattr(curl.subprocess, "Popen", Process)
    return created


def fetch(path, url=MEDIA):
    return curl.fetch_commons_once(
        CURL,
        url,
        path,
        deadline=time.monotonic() + 10,
        max_bytes=64,
        user_agent="geoagent-test",
    )


@pytest.mark.parametrize("separator", ["\n", "\r\n"])
def test_curl_pins_https_and_publishes_verified_body(monkeypatch, tmp_path, separator):
    procs = install_test_curl(monkeypatch, separator=separator)
    url = MEDIA + "?source=test"
    dest = tmp_path / "cache.webm"
    assert fetch(dest, url) == dest and dest.read_bytes() == b"video"
    (proc,) = procs
    args = proc.args
    assert args[:2] == [CURL, "--disable"]
    for opt, val in [
        ("--proto", "=https"),
        ("--noproxy", "*"),
        ("--max-filesize", "64"),
        ("--resolve", f"upload.wikimedia.org:443:{PEER}"),
    ]:
        assert args[args.index(opt) + 1] == val
    assert "--globoff" in args and not {
        "--location",
        "-L",
        "--retry",
        "--insecure",
        "-k",
    }.intersection(args)
    assert url not in args and url.encode() in proc.config
    assert proc.path.parent == dest.parent and list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize(
    "kwargs,code",
    [
        ({"status": 302}, "http_error"),
        ({"status": 206}, "unsupported_media"),
        ({"status": 429, "returncode": 22}, "rate_limited"),
        ({"returncode": 63}, "video_too_large"),
        ({"body": b"x" * 65}, "video_too_large"),
        ({"body": b""}, "empty_video"),
        ({"peer": "127.0.0.1"}, "unsafe_url"),
        ({"verified": 60}, "tls_certificate_failed"),
        ({"reported_size": 2}, "remote_disconnected"),
        ({"returncode": 18}, "remote_disconnected"),
        ({"mime": "text/html"}, "unsupported_media"),
        ({"body": b" <html>oops"}, "unsupported_media"),
    ],
)
def test_bad_curl_response_never_replaces_an_existing_file(
    monkeypatch, tmp_path, kwargs, code
):
    proc = install_test_curl(monkeypatch, **kwargs)
    dest = tmp_path / "existing.webm"
    dest.write_bytes(b"previous")
    with pytest.raises(curl.CommonsDownloadError) as exc:
        fetch(dest)
    assert exc.value.error_code == code
    assert (
        len(proc) == 1
        and list(tmp_path.iterdir()) == [dest]
        and dest.read_bytes() == b"previous"
    )


def test_mixed_dns_and_expired_budget_stop_before_curl(monkeypatch, tmp_path):
    procs = install_test_curl(monkeypatch)
    monkeypatch.setattr(curl, "_page_addresses", lambda host, port: {PEER, "127.0.0.1"})
    with pytest.raises(curl.CommonsDownloadError) as exc:
        fetch(tmp_path / "test.webm")
    assert exc.value.error_code == "unsafe_url"
    with pytest.raises(curl.CommonsDownloadError) as expired:
        curl.fetch_commons_once(
            CURL,
            MEDIA,
            tmp_path / "test.webm",
            deadline=time.monotonic() - 1,
            max_bytes=64,
            user_agent="test",
        )
    assert expired.value.error_code == "timeout"
    assert not procs and not list(tmp_path.iterdir())


def test_cancel_stalled_curl_kills_child_and_discards_part(monkeypatch, tmp_path):
    control = CallControl()
    procs = install_test_curl(monkeypatch, stall=control.cancelled.set)
    token = current_call.set(control)
    try:
        with pytest.raises(curl.CommonsDownloadError) as exc:
            fetch(tmp_path / "test.webm")
        assert exc.value.error_code == "cancelled"
    finally:
        current_call.reset(token)
    assert len(procs) == 1 and procs[0].killed and not list(tmp_path.iterdir())


def test_failed_curl_is_terminal_and_diagnostics_record_both_transports(
    monkeypatch, tmp_path
):
    native = python_responses(monkeypatch, [phase(TimeoutError(), "tls_handshake")])
    procs = install_test_curl(monkeypatch, status=403, returncode=22)
    with pytest.raises(_extract.ExtractInputError) as exc:
        _extract.HttpVideoFetcher().fetch(MEDIA, tmp_path / "clip.webm")
    assert len(native) == len(procs) == 1
    assert exc.value.error_code == "permission_denied"
    diagnostics = exc.value.diagnostics
    assert (
        diagnostics["retry_count"] == 1
        and diagnostics["retry_transport"] == "system_curl"
    )
    assert diagnostics["http_status"] == 403
    assert diagnostics["attempts"][0]["error_code"] == "timeout"
    assert not list(tmp_path.iterdir())
