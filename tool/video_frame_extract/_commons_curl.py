"""One size-bounded, pinned HTTPS transfer of an original Wikimedia Commons video."""
from __future__ import annotations

import ctypes
import ipaddress
import os
import re
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

from tool._call_control import current_call
from tool._http_safety import (
    UnsafeHttpUrlError, _check_public_addresses, _page_addresses, normalize_http_url, require_public_page_url,
)
from tool.runtime.file_io import retry_file_busy


_HOST = "upload.wikimedia.org"
_ORIGINAL = re.compile(
    r"/wikipedia/commons/([a-f0-9])/\1[a-f0-9]/[^/\\]+\.(?:webm|ogv|ogg|mp4|mpeg|mpg|mov|mkv|m4v|avi)",
    re.IGNORECASE,
)
_WRITE_OUT = "%{http_code}\n%{content_type}\n%{size_download}\n%{remote_ip}\n%{ssl_verify_result}"
_VERSION_CACHE: dict[str, tuple[int, int, bool]] = {}


class CommonsDownloadError(Exception):
    def __init__(self, message: str, error_code: str, stage: str, status: int | None = None):
        super().__init__(message)
        self.error_code = error_code
        self.diagnostics: dict[str, str | int] = {"stage": "download", "endpoint_host": _HOST, "transport_stage": stage}
        if status:
            self.diagnostics["http_status"] = status


def video_http_error_code(status: int) -> str:
    if 500 <= status < 600:
        return "provider_error"
    return {401: "authentication_failed", 403: "permission_denied", 404: "video_not_found",
            408: "timeout", 410: "video_not_found", 429: "rate_limited"}.get(status, "http_error")


def _is_original(url: str) -> bool:
    try:
        parts = urllib.parse.urlsplit(url)
        path = urllib.parse.unquote(parts.path, errors="strict")
        return (not any(ord(c) < 32 or ord(c) == 127 for c in (url + path))
                and parts.scheme == "https" and parts.netloc.lower() in {_HOST, _HOST + ":443"}
                and not parts.fragment and "\\" not in url and path.count("/") == parts.path.count("/")
                and not re.search(r"%[a-fA-F0-9]{2}", path) and _ORIGINAL.fullmatch(path) is not None)
    except (TypeError, ValueError):
        return False


def commons_https_proxy(url: str) -> str | None:
    """Select the host's configured forward proxy only for exact Commons original URLs."""
    if not _is_original(url):
        return None
    proxy = urllib.request.getproxies().get("https")
    if not proxy or urllib.request.proxy_bypass(_HOST):
        return None
    if "://" not in proxy:
        proxy = "http://" + proxy
    return proxy


def _installed_curl() -> str | None:
    if os.name == "nt":
        # Use the OS directory, independent of PATH, the working directory and environment overrides.
        folder = ctypes.create_unicode_buffer(32768)
        size = ctypes.windll.kernel32.GetSystemDirectoryW(folder, len(folder))
        if not 0 < size < len(folder):
            return None
        path = Path(folder.value) / "curl.exe"
        return str(path) if path.is_file() else None
    for path in (Path("/usr/bin/curl"), Path("/bin/curl")):
        try:
            stat = path.stat()
        except OSError:
            continue
        if path.is_file() and os.access(path, os.X_OK) and stat.st_uid == 0 and stat.st_mode & 0o022 == 0:
            return str(path)
    return None


def _usable_curl(path: str, timeout: float) -> bool:
    try:
        stat = os.stat(path)
        cached = _VERSION_CACHE.get(path)
        if cached and cached[:2] == (stat.st_mtime_ns, stat.st_size):
            return cached[2]
        if timeout <= 0:
            return False
        info = subprocess.run([path, "--disable", "--version"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=min(timeout, 2.0), check=False,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        version = re.match(rb"curl (\d+)\.(\d+)\.(\d+)", info.stdout)
        usable = info.returncode == 0 and version is not None and tuple(map(int, version.groups())) >= (8, 4, 0)
        _VERSION_CACHE[path] = (stat.st_mtime_ns, stat.st_size, usable)
        return usable
    except (OSError, subprocess.TimeoutExpired):
        return False


def commons_curl(url: str, *, timeout: float = 2.0) -> str | None:
    if timeout <= 0 or not _is_original(url):
        return None
    path = _installed_curl()
    return path if path and _usable_curl(path, timeout) else None


def _verified_addresses(url: str) -> set[str]:
    if not _is_original(url):
        raise UnsafeHttpUrlError("仅支持 Commons 原始视频 HTTPS 地址")
    require_public_page_url(url)
    addresses = _page_addresses(_HOST, 443)
    _check_public_addresses(addresses)
    return addresses


def _remaining(deadline: float, stage: str) -> float:
    control = current_call.get()
    if control and (stop := control.stop_reason()):
        raise CommonsDownloadError(*stop, stage)
    if control and control.deadline is not None:
        deadline = min(deadline, control.deadline)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise CommonsDownloadError("下载远程视频超时", "timeout", stage)
    return remaining


def _curl_failure(code: int, status: int | None) -> CommonsDownloadError:
    if code == 63:
        return CommonsDownloadError("远程视频超过大小上限", "video_too_large", "read_body", status)
    errors = {
        5: ("dns_resolution_failed", "resolve"), 6: ("dns_resolution_failed", "resolve"),
        7: ("connection_refused", "connect"), 18: ("remote_disconnected", "read_body"),
        23: ("download_write_failed", "read_body"), 28: ("timeout", "read_body" if status else "before_headers"),
        35: ("tls_error", "tls_handshake"), 52: ("remote_disconnected", "before_headers"),
        55: ("remote_disconnected", "before_headers"), 56: ("remote_disconnected", "read_body" if status else "before_headers"),
    }
    if code in {51, 60, 77, 83, 90, 91}:
        return CommonsDownloadError("TLS 证书验证失败", "tls_certificate_failed", "tls_handshake", status)
    error, stage = errors.get(code, ("network_error", "before_headers"))
    return CommonsDownloadError(f"Commons 视频传输失败（curl 退出码 {code}）", error, stage, status)


def fetch_commons_once(executable: str, url: str, dest: Path, *, deadline: float,
                       max_bytes: int, user_agent: str) -> Path:
    seconds = _remaining(deadline, "before_headers")
    if not _is_original(url):
        raise CommonsDownloadError("仅支持 Commons 原始视频 HTTPS 地址", "unsafe_url", "resolve")
    url = normalize_http_url(url)
    if commons_curl(url, timeout=seconds) != executable:
        raise CommonsDownloadError("缺少可用于限量下载的系统 curl", "engine_unavailable", "before_headers")
    if max_bytes <= 0 or any(ord(c) < 32 or ord(c) == 127 for c in user_agent):
        raise CommonsDownloadError("视频下载设置无效", "invalid_input", "before_headers")
    try:
        addresses = _verified_addresses(url)
    except UnsafeHttpUrlError as exc:
        raise CommonsDownloadError(str(exc), exc.error_code, "resolve") from exc
    pin_list = ",".join(f"[{ip}]" if ":" in ip else ip for ip in sorted(addresses))
    seconds = _remaining(deadline, "resolve")
    # --disable must be the first switch. No redirects, retry flags or proxy are allowed.
    # --max-filesize also caps streams with unknown length starting in curl 8.4.
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as output:
        part = Path(output.name)
    try:
        args = [executable, "--disable", "--config", "-", "--proto", "=https", "--noproxy", "*",
                "--globoff", "--silent", "--fail", "--resolve", f"{_HOST}:443:{pin_list}",
                "--max-time", f"{max(0.001, seconds):.3f}", "--max-filesize", str(max_bytes),
                "--user-agent", user_agent, "--output", str(part), "--write-out", _WRITE_OUT]
        # The public URL can include a query. Keep it out of argv and diagnostics.
        config = ('url = "' + url.replace('"', '\\"') + '"\n').encode("utf8")
        try:
            with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
                try:
                    while True:
                        try:
                            data, _ = proc.communicate(config, timeout=min(0.25, _remaining(deadline, "before_headers")))
                            break
                        except subprocess.TimeoutExpired:
                            config = None
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.communicate()
                returncode = proc.returncode
        except OSError as exc:
            raise CommonsDownloadError("无法运行系统 curl", "engine_unavailable", "before_headers") from exc

        fields = data.decode("utf8", errors="replace").splitlines()
        status = int(fields[0]) if fields and re.fullmatch(r"[0-9]{3}", fields[0]) else None
        if status and status != 200:
            code = "unsupported_media" if status == 206 else video_http_error_code(status)
            raise CommonsDownloadError(f"无法下载视频：HTTP {status}", code, "response", status)
        if returncode:
            raise _curl_failure(returncode, status)
        if status != 200 or len(fields) != 5:
            raise CommonsDownloadError("Commons 未返回有效的下载状态", "provider_error", "response", status)
        _, content_type, size, remote, verified = fields
        if verified.strip() != "0":
            raise CommonsDownloadError("TLS 证书验证失败", "tls_certificate_failed", "tls_handshake", status)
        if remote not in addresses:
            try:
                same_address = ipaddress.ip_address(remote) in {ipaddress.ip_address(ip) for ip in addresses}
            except ValueError:
                same_address = False
            if not same_address:
                raise CommonsDownloadError("连接地址与已校验公网地址不符", "unsafe_url", "connect", status)
        length = part.stat().st_size
        if length > max_bytes:
            raise CommonsDownloadError("远程视频超过大小上限", "video_too_large", "read_body", status)
        if not length:
            raise CommonsDownloadError("远程视频下载为空", "empty_video", "read_body", status)
        if not size.isascii() or not size.isdigit() or int(size) != length:
            raise CommonsDownloadError("远程视频下载不完整", "remote_disconnected", "read_body", status)
        with part.open("rb") as downloaded:
            start = downloaded.read(512).lstrip().lower()
        if ("html" in content_type.lower() or start.startswith((b"<!doctype html", b"<html"))):
            raise CommonsDownloadError("链接返回播放网页，请提供可下载视频", "unsupported_media", "read_body", status)
        def publish():
            _remaining(deadline, "read_body")
            return part.replace(dest)

        retry_file_busy(publish)
        return dest
    except OSError as exc:
        _remaining(deadline, "read_body")
        raise CommonsDownloadError("无法写入本地视频缓存", "download_write_failed", "read_body") from exc
    finally:
        part.unlink(missing_ok=True)
