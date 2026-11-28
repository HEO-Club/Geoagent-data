"""OpenSky HTTPS reads with one optional system curl retry after a failed TLS handshake."""
from __future__ import annotations

from functools import partial
import http.client
import os
import shutil
import socket
import ssl
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

from tool._call_control import current_call
from tool._http_retry import read_with_retry
from tool._network_errors import HttpCallCancelled

_OPENSKY_HEADERS = {"accept", "authorization", "content-type", "user-agent"}


def _system_curl() -> str | None:
    name = "curl.exe" if os.name == "nt" else "curl"
    if os.name == "nt" and (windows := os.environ.get("SystemRoot")):
        installed = shutil.which(os.path.join(windows, "System32", name))
        if installed:
            return installed
    # Windows can implicitly search the working directory before PATH.
    # A workspace executable should not receive the provider's credentials.
    candidate = shutil.which(name)
    if candidate and os.path.isabs(candidate):
        directory = os.path.dirname(os.path.realpath(candidate))
        if os.path.normcase(directory) != os.path.normcase(os.path.realpath(os.curdir)):
            return candidate
    return None


def read_opensky(request: urllib.request.Request, *, timeout: float, max_attempts: int,
                 diagnostics: dict[str, Any]) -> bytes:
    curl = _system_curl() if request.type == "https" else None
    return read_with_retry(request, timeout=timeout, max_attempts=max_attempts,
                           read=lambda response: response.read(), diagnostics=diagnostics,
                           handshake_fallback=partial(_curl_read, curl) if curl else None)


def _config_line(option: str, value: str) -> str:
    # Each value is exactly one quoted curl config argument, including header values.
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise OSError("OpenSky 请求中存在无效控制字符")
    return option + ' = "' + value.replace('\\', '\\\\').replace('"', '\\"') + '"\n'


def _curl_read(executable: str, request: urllib.request.Request, timeout: float) -> bytes:
    control = current_call.get()
    deadline = time.monotonic() + timeout

    def remaining() -> float:
        if control and control.cancelled.is_set():
            raise HttpCallCancelled("工具调用已取消")
        limit = min(deadline, control.deadline) if control and control.deadline is not None else deadline
        seconds = limit - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("OpenSky HTTPS 请求超时")
        return seconds

    # Keep the bearer token, OAuth form, and URL out of argv and files. Redirects
    # are not followed, and --disable as the first option ignores user curlrc.
    config = _config_line("url", request.full_url)
    for key, value in request.header_items():
        if key.lower() in _OPENSKY_HEADERS:
            config += _config_line("header", f"{key}: {value}")
    if request.data is not None:
        # OpenSky's only POST is an ASCII, percent-encoded OAuth form.
        config += _config_line("data-raw", request.data.decode("ascii"))
    payload = config.encode("utf-8")
    args = [executable, "--disable", "--config", "-", "--silent", "--globoff",
            "--proto", "=https", "--max-time", f"{max(0.001, remaining()):.3f}", "--write-out", "\n%{http_code}"]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        try:
            while True:
                try:
                    output, _ = proc.communicate(payload, timeout=min(0.25, remaining()))
                    break
                except subprocess.TimeoutExpired:
                    payload = None  # communicate retains the first write across timeouts
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        remaining()
        if proc.returncode:
            raise _curl_error(proc.returncode)

    body, sep, code = output.rpartition(b"\n")
    if not sep or len(code) != 3 or not code.isdigit():
        raise OSError("OpenSky HTTPS 回执缺少状态码")
    status = int(code)
    if not 200 <= status < 300:
        raise urllib.error.HTTPError(request.full_url, status, "OpenSky HTTP error", {}, None)
    return body


def _curl_error(code: int) -> OSError:
    if code in (5, 6):
        return socket.gaierror("OpenSky 域名解析失败")
    if code == 7:
        return ConnectionRefusedError("OpenSky HTTPS 连接失败")
    if code == 28:
        return TimeoutError("OpenSky HTTPS 请求超时")
    if code in (51, 60, 77, 83, 90, 91):
        return ssl.SSLCertVerificationError("OpenSky TLS 证书验证失败")
    if code == 35:
        return ssl.SSLError("OpenSky TLS 握手失败")
    if code in (18, 52, 55, 56):
        return http.client.RemoteDisconnected("OpenSky HTTPS 连接中断")
    return OSError(f"OpenSky curl 传输失败（退出码 {code}）")
