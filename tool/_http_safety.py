"""User-controlled HTTP URL safety checks shared by Tool downloaders."""

from __future__ import annotations

import ipaddress
import http.client
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager

import idna

from tool._http_retry import read_with_retry
from tool._network_errors import classify_network_error

_DOH_CACHE: dict[str, tuple[float, set[str]]] = {}
_FAKE_IP = ipaddress.ip_network('198.18.0.0/15')


def _doh_addresses(host: str) -> set[str]:
    """Resolve public names independently of TUN Fake-IP; never trust its IPs.

    Only a fixed authenticated HTTPS resolver is used. Returned addresses still
    pass the same public-IP checks, and the HTTP transport pins those addresses.
    """
    cached = _DOH_CACHE.get(host)
    if cached and cached[0] > time.monotonic():
        return set(cached[1])
    query = urllib.parse.urlencode({'name': host, 'type': 'A'})
    request = urllib.request.Request('https://cloudflare-dns.com/dns-query?' + query,
                                     headers={'Accept': 'application/dns-json'})
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    try:
        data = read_with_retry(request, timeout=8, opener=urllib.request.build_opener(NoRedirect()).open,
                               read=lambda response: json.loads(response.read(65537)))
        addresses = {str(row['data']) for row in data.get('Answer', []) if row.get('type') in (1, 28)}
        if data.get('Status') != 0 or not addresses:
            raise DnsResolutionError('独立公网 DNS 未返回可用地址')
        _check_public_addresses(addresses)
    except UnsafeHttpUrlError:
        raise
    except Exception as exc:
        code, detail = classify_network_error(exc)
        if code == 'network_error':
            raise DnsResolutionError('独立公网 DNS 查询失败') from exc
        raise DnsResolutionError(f'独立公网 DNS 请求失败：{detail}', code) from exc
    if len(_DOH_CACHE) >= 128:
        _DOH_CACHE.clear()
    _DOH_CACHE[host] = (time.monotonic() + 60, addresses)
    return addresses


def _page_addresses(host: str, port: int) -> set[str]:
    addresses = _resolved_addresses(host, port)
    enabled = os.environ.get('WEB_PAGE_PUBLIC_DNS_FALLBACK', '').lower() in {'true', '1', 'yes'}
    try:
        ipaddress.ip_address(host)
        literal = True
    except ValueError:
        literal = False
    # No fallback for private, mixed public/private, loopback, or IP-literal URLs.
    if enabled and not literal and addresses and all(ipaddress.ip_address(a) in _FAKE_IP for a in addresses):
        return _doh_addresses(host)
    return addresses


def require_public_page_url(url: str) -> str:
    """Page-only Fake-IP compatibility; generic URL validation stays strict."""
    url = normalize_http_url(url)
    _validate_url(url, resolver=_page_addresses)
    return url


class HeaderDeadline(urllib.request.BaseHandler):
    """Keep redirects inside the same request-header time budget."""

    def __init__(self, deadline: float) -> None:
        self.deadline = deadline

    def http_request(self, request: urllib.request.Request) -> urllib.request.Request:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("等待 HTTP 响应已达到时间上限")
        request.timeout = min(request.timeout, remaining)
        return request

    https_request = http_request


def _pinned_connect(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None):
    host, port = address
    addresses = _page_addresses(host, port)
    _check_public_addresses(addresses)
    last = None
    deadline = time.monotonic() + (float(timeout) if isinstance(timeout, (float, int)) else 30.0)
    ordered = sorted(addresses)
    for index, ip in enumerate(ordered):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            return socket.create_connection((ip, port), remaining / (len(ordered) - index), source_address)
        except OSError as exc:
            last = exc
    raise last or OSError('public connection failed')


@contextmanager
def _io_phase(name):
    """Keep the most specific observed phase on the original network error."""
    try:
        yield
    except (OSError, http.client.HTTPException) as exc:
        if not hasattr(exc, "page_transport_stage"):
            exc.page_transport_stage = name
        raise


class PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = _pinned_connect

    def connect(self):
        with _io_phase("connect"):
            super().connect()

    def send(self, data):
        with _io_phase("send_request"):
            return super().send(data)

    def getresponse(self):
        with _io_phase("wait_headers"):
            return super().getresponse()


class PinnedHTTPSConnection(http.client.HTTPSConnection, PinnedHTTPConnection):
    def connect(self):
        # HTTPSConnection calls super().connect() for TCP, then wraps the socket
        # using the original hostname and SSL context for TLS verification.
        with _io_phase("tls_handshake"):
            super().connect()


class PublicPageHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, request):
        require_public_page_url(request.full_url)
        return self.do_open(PinnedHTTPConnection, request)


class PublicPageHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, request):
        require_public_page_url(request.full_url)
        # HTTPSConnection retains the original hostname for SNI/certificate checks.
        return self.do_open(PinnedHTTPSConnection, request, context=self._context)


class UnsafeHttpUrlError(ValueError):
    """The URL can reach a local, private, reserved, or otherwise unsafe host."""

    error_code = "unsafe_url"
    dns_address_class: str | None = None


class DnsResolutionError(UnsafeHttpUrlError):
    """Resolution failed before the downloader could verify a public address."""

    def __init__(self, message: str, code: str = "dns_resolution_failed") -> None:
        super().__init__(message)
        self.error_code = code


class InvalidHttpUrlError(UnsafeHttpUrlError):
    error_code = "invalid_url"


def ascii_hostname(host: str) -> str:
    """Use the same DNS spelling for scoped search and subsequent HTTP requests."""
    if host.isascii():
        return host.encode("idna").decode("ascii")
    return idna.encode(host, uts46=True).decode("ascii")


def normalize_http_url(value: str) -> str:
    """Encode an HTTP IRI for urllib while preserving existing URI escapes."""
    try:
        parts = urllib.parse.urlsplit(value)
        host, port = parts.hostname, parts.port
        if parts.scheme not in {"http", "https"} or not host:
            raise InvalidHttpUrlError("url 必须是 http 或 https 地址")
        if parts.username is not None or parts.password is not None:
            raise UnsafeHttpUrlError("URL 不允许包含用户名或密码")
        if ":" in host:
            if "%" in host:
                raise InvalidHttpUrlError("URL 不支持带接口标识的 IPv6 地址")
            authority = f"[{ipaddress.IPv6Address(host)}]"
        else:
            # urllib percent-escapes non-ASCII bytes in redirect Location headers.
            host = urllib.parse.unquote(host, errors="strict")
            authority = ascii_hostname(host)
            if not re.fullmatch(r"[a-zA-Z0-9._-]+", authority):
                raise InvalidHttpUrlError("URL 主机名无效")
        if port is not None:
            authority += f":{port}"
        path = urllib.parse.quote(parts.path, safe="/%:@!$&'()*+,;=")
        query = urllib.parse.quote(parts.query, safe="/?%:@!$&'()*+,;=")
        fragment = urllib.parse.quote(parts.fragment, safe="/?%:@!$&'()*+,;=")
    except UnsafeHttpUrlError:
        raise
    except ValueError as exc:
        raise InvalidHttpUrlError("URL 编码、主机或端口无效") from exc
    return urllib.parse.urlunsplit((parts.scheme, authority, path, query, fragment))


def require_public_http_url(url: str) -> str:
    """Validate an HTTP(S) URL and every address currently returned by DNS.

    Rejecting the whole hostname when any answer is non-public avoids choosing a
    safe address during validation and a private address during the actual request.
    Redirect handlers must call this function again for every new target.
    """

    url = normalize_http_url(url)
    _validate_url(url, resolver=_resolved_addresses)
    return url


def _validate_url(url: str, *, resolver) -> None:
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise UnsafeHttpUrlError("URL 主机或端口无效") from exc
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise UnsafeHttpUrlError("仅允许 http 或 https URL")
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeHttpUrlError("URL 不允许包含用户名或密码")
    host = parsed.hostname
    if not host:
        raise UnsafeHttpUrlError("URL 缺少主机名")
    lowered = host.rstrip(".").lower()
    if lowered == "localhost" or lowered.endswith((".localhost", ".local")):
        raise UnsafeHttpUrlError("URL 不允许访问本机或局域网主机")

    addresses = resolver(host, port or (443 if parsed.scheme.lower() == "https" else 80))
    _check_public_addresses(addresses)


def _check_public_addresses(addresses: set[str]) -> None:
    if not addresses:
        raise DnsResolutionError("URL 主机没有可用地址")
    kinds = {_is_public_address(address) for address in addresses}
    if False in kinds:
        mixed = True in kinds
        error = UnsafeHttpUrlError("域名同时解析到公网和非公网地址" if mixed else "目标解析到非公网地址")
        error.dns_address_class = "mixed_public_nonpublic" if mixed else "non_public"
        raise error


def _resolved_addresses(host: str, port: int) -> set[str]:
    try:
        literal = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        try:
            answers = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise DnsResolutionError("URL 主机 DNS 解析失败") from exc
        return {str(answer[4][0]).split("%", 1)[0] for answer in answers}
    return {str(literal)}


def _is_public_address(raw: str) -> bool:
    try:
        return ipaddress.ip_address(raw).is_global
    except ValueError:
        return False


class PublicHttpRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Revalidate every redirect and cap the redirect chain."""

    def __init__(self, max_redirects: int = 5, *, validator=None) -> None:
        super().__init__()
        self._max_redirects = max_redirects
        self._validator = validator

    def redirect_request(  # type: ignore[no-untyped-def]
        self,
        req,
        fp,
        code,
        msg,
        headers,
        newurl,
    ):
        redirect_dict = getattr(req, "redirect_dict", {}) if req is not None else {}
        if len(redirect_dict) >= self._max_redirects:
            raise urllib.error.HTTPError(
                str(newurl),
                int(code),
                "redirect limit exceeded",
                headers,
                fp,
            )
        newurl = normalize_http_url(str(newurl))
        (self._validator or require_public_http_url)(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


__all__ = ["PublicHttpRedirectHandler", "UnsafeHttpUrlError", "require_public_http_url"]
