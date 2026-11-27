"""Classify transport errors without copying URLs, headers or credentials."""

from __future__ import annotations

import errno
import http.client
import socket
import ssl
import urllib.error


class HttpCallCancelled(OSError):
    """The caller cancelled before a request or its retry could complete."""


def classify_network_error(exc: BaseException) -> tuple[str, str]:
    """Return an observation error code and a short, non-sensitive description."""
    cause = exc
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, BaseException):
        cause = exc.reason
    if isinstance(cause, HttpCallCancelled):
        return "cancelled", "工具调用已取消"
    if isinstance(cause, socket.gaierror):
        return "dns_resolution_failed", "域名解析失败"
    if isinstance(cause, ssl.SSLCertVerificationError):
        return "tls_certificate_failed", "TLS 证书验证失败"
    if (isinstance(cause, ssl.SSLEOFError) or getattr(cause, "reason", None) == "UNEXPECTED_EOF_WHILE_READING"
            or isinstance(cause, OSError) and cause.args == ("UNEXPECTED_EOF_WHILE_READING",)):
        return "tls_eof", "TLS 连接提前结束（EOF）"
    if isinstance(cause, ssl.SSLError):
        return "tls_error", "TLS 协议错误"
    if isinstance(cause, (http.client.RemoteDisconnected, http.client.IncompleteRead, ConnectionResetError,
                          ConnectionAbortedError, BrokenPipeError)):
        return "remote_disconnected", "连接在完整响应前中断"
    if isinstance(cause, TimeoutError) or getattr(cause, "errno", None) == errno.ETIMEDOUT:
        return "timeout", "网络请求超时"
    if isinstance(cause, ConnectionRefusedError):
        return "connection_refused", "目标服务拒绝连接"
    return "network_error", "网络传输失败"
