"""video_frame_extract 共享执行器：按媒体时间戳抽帧并登记图片 ID。

使用 imageio-ffmpeg 自带的 ffmpeg 做 output seeking（``-ss`` 在 ``-i`` 之后），
按 PTS 定位，而不是「秒数 × 标称帧率」换算帧号。
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import ssl
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable
from uuid import uuid4

from PIL import Image

from tool._call_control import current_call
from tool._gate import allow_real_api as _allow_real_api
from tool._gate import load_tool_dotenv as _load_dotenv
from tool._http_safety import (
    HeaderDeadline,
    PublicHttpRedirectHandler,
    PublicPageHTTPHandler,
    PublicPageHTTPSHandler,
    UnsafeHttpUrlError,
    require_public_page_url,
)
from tool._network_errors import classify_network_error
from tool.contract import Observation, RuntimeContext
from tool.media_search._results import registered_hit
from tool.runtime.file_io import retry_file_busy
from tool.video_frame_extract._commons_curl import (
    CommonsDownloadError,
    _verified_addresses as verified_commons_addresses,
    commons_curl,
    commons_https_proxy,
    fetch_commons_once,
    video_http_error_code,
)

_DEFAULT_FETCH_TIMEOUT_SEC = 60.0
_DEFAULT_MAX_BYTES = 100 * 1024 * 1024
_DEFAULT_USER_AGENT = "geoagent-dataset/1.0 (video_frame_extract; local)"
_VIDEO_KEYS = ("video", "video_id", "result_id", "链接", "视频")
_VIEW_KEYS = ("view", "视角", "方向")
_VIDEO_SUFFIXES = {".mp4", ".webm", ".mkv", ".avi", ".mov", ".m4v", ".mpeg", ".mpg"}
_ASSUMPTIONS = [
    "抽帧按媒体时间戳定位，不是秒数乘标称帧率",
    "extracted_time_sec 是实际帧 PTS，可变帧率时可能与请求时间不同",
    "只能提取已有画面，不能判断该帧是否为正确题图",
    "view 只作记录，不改变抽帧位置",
]
_DURATION_RE = re.compile(
    r"Duration:\s*(?:(\d+):(\d+):(\d+(?:\.\d+)?)|N/A)",
    re.IGNORECASE,
)
_PTS_TIME_RE = re.compile(r"pts_time:(-?\d+(?:\.\d+)?)")
_SHOWINFO_SIZE_RE = re.compile(r"\bs:(\d+)x(\d+)\b")
_TIMECODE_RE = re.compile(
    r"^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$",
)

class ExtractInputError(Exception):
    """video / timestamps 等输入无法按合同解析。"""

    def __init__(self, message: str, error_code: str, *, diagnostics: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.diagnostics = dict(diagnostics or {})

class ExtractFailedError(Exception):
    """单次抽帧失败（越界、解码失败或输出为空）。"""

    def __init__(self, message: str, error_code: str = "extract_failed") -> None:
        super().__init__(message)
        self.error_code = error_code

class EngineUnavailableError(Exception):
    """默认下载器被闸门拒绝，或注入对象不合合同。"""

    def __init__(self, message: str, error_code: str = "engine_unavailable") -> None:
        super().__init__(message)
        self.error_code = error_code

@dataclass(frozen=True)
class ExtractedFrame:
    """一次抽帧的媒体时间与画面尺寸。"""

    requested_time_sec: float
    extracted_time_sec: float
    width: int
    height: int

@runtime_checkable
class FrameExtractor(Protocol):
    """可注入的抽帧后端；测试用 extras['frame_extractor'] 替换默认 ffmpeg。"""

    def extract(
        self,
        video: Path,
        timestamp_sec: float,
        out_path: Path,
    ) -> ExtractedFrame:
        """按媒体时间戳写出一帧并返回实际 PTS 与尺寸。"""

@runtime_checkable
class VideoFetcher(Protocol):
    """可注入的远程视频下载器；测试用 extras['video_fetcher'] 替换。"""

    def fetch(self, url: str, dest: Path) -> Path:
        """把 URL 下载到 dest（已存在且非空则可复用），返回本地路径。"""

class FfmpegFrameExtractor:
    """用 imageio-ffmpeg 自带的 ffmpeg 按 PTS 精确抽一帧。"""

    name = "ffmpeg"

    def extract(
        self,
        video: Path,
        timestamp_sec: float,
        out_path: Path,
    ) -> ExtractedFrame:
        ffmpeg = _ffmpeg_exe()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-i",
            str(video),
            "-ss",
            f"{timestamp_sec:.3f}",
            "-frames:v",
            "1",
            "-vf",
            "showinfo",
            "-q:v",
            "2",
            "-y",
            str(out_path),
        ]
        timeout = max(30.0, float(timestamp_sec) * 3.0 + 15.0)
        try:
            completed = _run_ffmpeg(command, timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            out_path.unlink(missing_ok=True)
            raise ExtractFailedError(f"ffmpeg 抽帧失败: {exc}") from exc
        log = (completed.stderr or "") + (completed.stdout or "")
        if completed.returncode != 0 or not out_path.is_file() or out_path.stat().st_size <= 0:
            out_path.unlink(missing_ok=True)
            detail = log.strip()[-500:]
            raise ExtractFailedError(f"ffmpeg 抽帧失败: {detail or 'empty output'}")
        pts, width, height = _parse_showinfo(log)
        if width is None or height is None:
            with retry_file_busy(Image.open, out_path) as opened:
                width, height = opened.size
        extracted = pts if pts is not None else timestamp_sec
        return ExtractedFrame(
            requested_time_sec=timestamp_sec,
            extracted_time_sec=extracted,
            width=int(width),
            height=int(height),
        )

    def probe_duration(self, video: Path) -> float | None:
        """读取容器 Duration（秒）；探测失败时返回 None。"""

        ffmpeg = _ffmpeg_exe()
        command = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-i",
            str(video),
        ]
        try:
            completed = _run_ffmpeg(command, 30.0)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return _parse_duration((completed.stderr or "") + (completed.stdout or ""))


def _check_cancelled() -> None:
    control = current_call.get()
    if control and (stopped := control.stop_reason()):
        raise ExtractInputError(*stopped)


def _run_ffmpeg(command: list[str], timeout: float) -> subprocess.CompletedProcess:
    control = current_call.get()
    if control is None:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    _check_cancelled()
    deadline = time.monotonic() + timeout
    if control.deadline is not None:
        deadline = min(deadline, control.deadline)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        try:
            while True:
                _check_cancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    stdout, stderr = proc.communicate(timeout=min(0.1, remaining))
                except subprocess.TimeoutExpired:
                    continue
                _check_cancelled()
                return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()


@contextmanager
def _open_commons_proxy(url: str, proxy: str, user_agent: str, timeout: float, attempt: int):
    """Tunnel to a checked public IP. Authenticate the original HTTPS hostname inside the tunnel."""
    import urllib3

    deadline = time.monotonic() + timeout
    addresses = sorted(verified_commons_addresses(url))
    address = addresses[attempt % len(addresses)]
    authority = f"[{address}]" if ":" in address else address
    origin = urllib.parse.urlsplit(url)
    target = origin._replace(netloc=authority).geturl()
    try:
        config = urllib3.util.parse_url(proxy)
        if config.scheme not in {"http", "https"} or not config.host:
            raise ValueError
        proxy_headers = urllib3.make_headers(proxy_basic_auth=urllib.parse.unquote(config.auth)) if config.auth else {}
        pool = urllib3.ProxyManager(
            config._replace(auth=None).url, proxy_headers=proxy_headers,
            ssl_context=ssl.create_default_context(), server_hostname=origin.hostname, assert_hostname=origin.hostname,
            proxy_ssl_context=ssl.create_default_context() if config.scheme == "https" else None,
        )
    except ValueError as exc:
        raise ExtractInputError("系统 HTTPS 代理地址无效或协议不受支持", "invalid_proxy") from exc
    try:
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError
        with pool.request(
            "GET", target, headers={"Host": origin.hostname, "User-Agent": user_agent, "Accept-Encoding": "identity"},
            timeout=urllib3.Timeout(total=seconds), redirect=False, retries=False, preload_content=False, decode_content=False,
        ) as response:
            yield response
    except urllib3.exceptions.HTTPError as exc:
        # Preserve the transport category without copying proxy URLs or credentials into receipts.
        for cause in (getattr(exc, "original_error", None), exc.__cause__, *exc.args):
            if isinstance(cause, (OSError, http.client.HTTPException)):
                raise cause from exc
        if isinstance(exc, urllib3.exceptions.TimeoutError):
            raise TimeoutError from exc
        if isinstance(exc, urllib3.exceptions.ProtocolError):
            raise http.client.RemoteDisconnected from exc
        if isinstance(exc, urllib3.exceptions.SSLError):
            raise ssl.SSLError from exc
        raise OSError("系统代理传输失败") from exc
    finally:
        pool.clear()


class HttpVideoFetcher:
    """HTTP(S) 下载远程视频；受 ALLOW_REAL_TOOL_API 闸门约束。"""

    name = "http"

    def __init__(
        self,
        *,
        timeout_sec: float = _DEFAULT_FETCH_TIMEOUT_SEC,
        max_bytes: int = _DEFAULT_MAX_BYTES,
        user_agent: str = _DEFAULT_USER_AGENT,
    ) -> None:
        self.timeout_sec = timeout_sec
        self.max_bytes = max_bytes
        self.user_agent = user_agent

    def fetch(self, url: str, dest: Path) -> Path:
        _load_dotenv()
        if not _allow_real_api():
            raise EngineUnavailableError(
                "ALLOW_REAL_TOOL_API=false，禁止下载远程视频",
            )
        control = current_call.get()
        deadline = time.monotonic() + self.timeout_sec
        if control and control.deadline is not None:
            deadline = min(deadline, control.deadline)

        info: dict[str, Any] = {"stage": "download", "transport_stage": "resolve", "retry_count": 0}

        def remaining() -> float:
            if control and (reason := control.stop_reason()):
                raise ExtractInputError(*reason, diagnostics=info)
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise ExtractInputError("下载远程视频超时", "timeout", diagnostics=info)
            return seconds

        def validate_target(target: str) -> str:
            info["transport_stage"] = "resolve"
            validated = require_public_page_url(target)
            info["endpoint_host"] = urllib.parse.urlsplit(validated).hostname
            info["transport_stage"] = "before_headers"
            return validated

        try:
            remaining()
            url = validate_target(url)
        except UnsafeHttpUrlError as exc:
            raise ExtractInputError(str(exc), exc.error_code, diagnostics=info) from exc
        remaining()
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and dest.stat().st_size > 0:
            return dest

        proxy = commons_https_proxy(url)
        previous_error = None
        retry_commons_handshake = False
        for attempt in range(2):
            # Split the waiting time for a stalled connection. A progressing
            # download may keep using the common deadline while chunks arrive.
            timeout = remaining() / (2 - attempt)
            info = {"stage": "download", "endpoint_host": urllib.parse.urlsplit(url).hostname,
                    "transport_stage": "before_headers", "retry_count": attempt}
            if proxy:
                info["transport"] = "system_proxy"
            if previous_error is not None:
                executable = commons_curl(url, timeout=timeout) if retry_commons_handshake else None
                timeout = remaining()
                if executable:
                    previous_error["retry_transport"] = info["retry_transport"] = "system_curl"
                info["attempts"] = [previous_error]
                if control:
                    control.record_retry(previous_error)
                if executable:
                    try:
                        return fetch_commons_once(executable, url, dest, deadline=deadline,
                                                  max_bytes=self.max_bytes, user_agent=self.user_agent)
                    except CommonsDownloadError as exc:
                        raise ExtractInputError(str(exc), exc.error_code, diagnostics={**info, **exc.diagnostics}) from exc
            request = urllib.request.Request(url, method="GET", headers={"User-Agent": self.user_agent})
            try:
                if proxy:
                    transfer = _open_commons_proxy(url, proxy, self.user_agent, timeout, attempt)
                else:
                    opener = urllib.request.build_opener(
                        urllib.request.ProxyHandler({}), PublicPageHTTPHandler(), PublicPageHTTPSHandler(),
                        PublicHttpRedirectHandler(validator=validate_target),
                        HeaderDeadline(min(deadline, time.monotonic() + timeout)),
                    )
                    transfer = opener.open(request, timeout=timeout)
                with transfer as response:
                    status = getattr(response, "status", None)
                    if isinstance(status, int):
                        info["http_status"] = status
                    if proxy and status not in (200, 206):
                        code = video_http_error_code(status)
                        info["transport_stage"] = "response"
                        raise ExtractInputError(f"无法下载 Commons 原片：HTTP {status}", code)
                    if not proxy:
                        validate_target(str(response.geturl() or url))
                    info["transport_stage"] = "read_body"
                    content_type = str(response.headers.get("Content-Type", "")).lower()
                    if "text/html" in content_type or "application/xhtml" in content_type:
                        raise ExtractInputError(
                            "链接返回播放网页，请提供合法可下载的媒体 URL 或本地视频", "unsupported_media",
                        )
                    if status == 206:
                        raise ExtractInputError("链接仅返回视频的一部分", "unsupported_media")
                    _save_download(response, dest, self.max_bytes, remaining, reserve_retry=(attempt == 0))
                return dest
            except urllib.error.HTTPError as exc:
                exc.close()
                info.update(transport_stage="response", http_status=exc.code)
                code = video_http_error_code(exc.code)
                raise ExtractInputError(f"无法下载视频：HTTP {exc.code}", code, diagnostics=info) from exc
            except UnsafeHttpUrlError as exc:
                info["transport_stage"] = "resolve"
                raise ExtractInputError(str(exc), exc.error_code, diagnostics=info) from exc
            except ExtractInputError as exc:
                exc.diagnostics.update(info)
                raise
            except (OSError, http.client.HTTPException) as exc:
                code, detail = classify_network_error(exc)
                cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                info["transport_stage"] = getattr(cause, "page_transport_stage", info["transport_stage"])
                if attempt == 0 and code in {"tls_eof", "remote_disconnected", "timeout"}:
                    previous_error = {**info, "error_code": code}
                    retry_commons_handshake = (
                        not proxy and info["transport_stage"] == "tls_handshake" and not getattr(request, "redirect_dict", None)
                    )
                    continue
                raise ExtractInputError(f"无法下载视频：{detail}", code, diagnostics=info) from exc
        raise AssertionError("missing video download attempt")


def execute_frame_retrieve(
    *,
    purpose: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
) -> Observation:
    """从已找到的视频按时间戳抽帧，登记图片 ID 并记录实际 PTS。"""

    del purpose
    try:
        _check_cancelled()
        video_ref = _parse_video_ref(inputs)
        timestamps = _parse_timestamps(inputs.get("timestamps"))
        view = _parse_view(inputs)
        video_path = _resolve_video(video_ref, ctx)
        _reject_still_image(video_path)
        extractor = _resolve_extractor(ctx)
        duration = _probe_duration(extractor, video_path)
        _check_cancelled()
        limit = ctx.extras.get("_video_frame_delivery_limit") if ctx else None
        if limit is not None and sum(duration is None or t < duration for t in timestamps) > limit:
            raise ExtractInputError(f"本次 MCP 最多交付 {limit} 帧，请将时间点分批调用", "too_many_frames")
    except ExtractInputError as exc:
        return Observation(ok=False, error=str(exc), error_code=exc.error_code, diagnostics=exc.diagnostics)
    except EngineUnavailableError as exc:
        return _fail(str(exc), exc.error_code)

    artifact = _artifact_dir(ctx)
    frame_run_id = uuid4().hex
    frames: list[dict[str, Any]] = []
    image_ids: list[str] = []
    image_paths: list[str] = []
    missing: list[dict[str, Any]] = []
    pending: list[tuple[Path, ExtractedFrame]] = []

    for index, timestamp_sec in enumerate(timestamps):
        if duration is not None and timestamp_sec >= duration:
            missing.append(
                {
                    "requested_time_sec": timestamp_sec,
                    "error_code": "timestamp_out_of_range",
                    "error": "时间点超出视频时长",
                }
            )
            continue
        out_path = artifact / f"frame_{frame_run_id}_{index}_{_stamp(timestamp_sec)}.jpg"
        try:
            _check_cancelled()
            extracted = extractor.extract(video_path, timestamp_sec, out_path)
            _check_cancelled()
        except ExtractInputError as exc:
            out_path.unlink(missing_ok=True)
            for path, _ in pending:
                path.unlink(missing_ok=True)
            return _fail(str(exc), exc.error_code)
        except (ExtractFailedError, OSError, RuntimeError) as exc:
            out_path.unlink(missing_ok=True)
            missing.append(
                {
                    "requested_time_sec": timestamp_sec,
                    "error": str(exc),
                }
            )
            continue
        if not out_path.is_file() or out_path.stat().st_size <= 0:
            out_path.unlink(missing_ok=True)
            missing.append(
                {
                    "requested_time_sec": timestamp_sec,
                    "error": "抽帧输出为空",
                }
            )
            continue
        pending.append((out_path, extracted))
    for out_path, extracted in pending:
        image_id, stored = _register_frame(out_path, ctx)
        frames.append(
            {
                "image_id": image_id,
                "requested_time_sec": extracted.requested_time_sec,
                "extracted_time_sec": extracted.extracted_time_sec,
                "width": extracted.width,
                "height": extracted.height,
                "source_video": video_ref,
            }
        )
        image_ids.append(image_id)
        image_paths.append(str(stored))

    if not frames:
        detail = missing[0]["error"] if missing else "未能提取任何帧"
        failure = _fail(str(detail), "extract_failed")
        if duration is not None:
            failure.diagnostics = {"duration_sec": duration}
            if missing and all(item.get("error_code") == "timestamp_out_of_range" for item in missing):
                failure.diagnostics["error_code"] = "timestamp_out_of_range"
        return failure

    applied: dict[str, Any] = {
        "timestamps": timestamps,
        "seek": "ffmpeg_timestamp",
    }
    if view is not None:
        applied["view"] = view

    result: dict[str, Any] = {
        "operation": "frame_retrieve",
        "video": video_ref,
        "frames": frames,
        "applied": applied,
        "assumptions": list(_ASSUMPTIONS),
    }
    if duration is not None:
        result["duration_sec"] = duration
    if missing:
        result["missing"] = missing
    return Observation(
        ok=True,
        result=result,
        artifacts={
            "image_ids": image_ids,
            "image_paths": image_paths,
        },
    )

def _parse_video_ref(inputs: dict[str, Any]) -> str:
    for key in _VIDEO_KEYS:
        raw = inputs.get(key)
        if raw is None or raw == "":
            continue
        if not isinstance(raw, str):
            raise ExtractInputError("video 必须是字符串", "missing_input")
        token = raw.strip()
        if token:
            return token
    raise ExtractInputError("缺少必填输入 video", "missing_input")

def _parse_timestamps(raw: Any) -> list[float]:
    if raw is None or raw == "":
        raise ExtractInputError("缺少必填输入 timestamps", "missing_input")
    value: Any = raw
    if isinstance(raw, str):
        stripped = raw.strip()
        loaded = _try_json(stripped)
        if loaded is not None:
            value = loaded
        elif "," in stripped:
            value = [part.strip() for part in stripped.split(",") if part.strip()]
        else:
            value = [stripped]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = [value]
    if not isinstance(value, list) or not value:
        raise ExtractInputError("timestamps 必须是时间点或时间点列表", "invalid_timestamp")
    times: list[float] = []
    for item in value:
        times.append(_parse_one_timestamp(item))
    return times

def _parse_one_timestamp(raw: Any) -> float:
    if isinstance(raw, bool) or raw is None:
        raise ExtractInputError("无法解析时间点", "invalid_timestamp")
    if isinstance(raw, (int, float)):
        if float(raw) < 0:
            raise ExtractInputError("时间点不能为负数", "invalid_timestamp")
        return float(raw)
    if not isinstance(raw, str) or not raw.strip():
        raise ExtractInputError("无法解析时间点", "invalid_timestamp")
    text = raw.strip()
    match = _TIMECODE_RE.match(text)
    if match:
        hours = int(match.group(1) or 0)
        minutes = int(match.group(2))
        seconds = float(match.group(3))
        total = hours * 3600 + minutes * 60 + seconds
        if total < 0:
            raise ExtractInputError("时间点不能为负数", "invalid_timestamp")
        return total
    try:
        value = float(text)
    except ValueError as exc:
        raise ExtractInputError(f"无法解析时间点: {text}", "invalid_timestamp") from exc
    if value < 0:
        raise ExtractInputError("时间点不能为负数", "invalid_timestamp")
    return value

def _parse_view(inputs: dict[str, Any]) -> str | None:
    for key in _VIEW_KEYS:
        raw = inputs.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None

def _resolve_video(token: str, ctx: RuntimeContext | None) -> Path:
    path = Path(token)
    if path.is_file():
        return path.resolve()
    url = _as_http_url(token)
    if url is not None:
        return _fetch_url(url, ctx)
    looked_up = _lookup_previous_media(token, ctx)
    if looked_up is not None:
        nested_url = _as_http_url(looked_up)
        if nested_url is not None:
            return _fetch_url(nested_url, ctx)
        nested = Path(looked_up)
        if nested.is_file():
            return nested.resolve()
        raise ExtractInputError(f"找不到视频: {looked_up}", "video_not_found")
    if _looks_like_path(token):
        raise ExtractInputError(f"找不到视频: {token}", "video_not_found")
    raise ExtractInputError(f"找不到搜索结果 {token}", "unknown_result_id")

def _lookup_previous_media(result_id: str, ctx: RuntimeContext | None) -> str | None:
    item = registered_hit(result_id, ctx)
    if item is None:
        # Retain support for callers supplying older, non-ms_ handles in the preceding result.
        previous = ctx.previous_tool_result if ctx is not None else None
        rows = previous.get("results") if isinstance(previous, dict) else None
        if not isinstance(rows, list):
            return None
        item = next((row for row in rows if isinstance(row, dict) and
                     any(result_id == str(row.get(k, "")).strip() for k in ("result_id", "media_id", "video_id"))), None)
    if item is None:
        return None
    if item.get("media_kind") == "photo":
        raise ExtractInputError("搜索结果是照片，抽帧需要视频文件或视频搜索结果", "invalid_media_type")
    for key in ("source_url", "url"):
        raw = item.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    raise ExtractInputError(f"搜索结果 {result_id} 没有有效视频地址", "video_not_found")


def _reject_still_image(path: Path) -> None:
    # Older search handles and direct URLs may carry no media type. Inspect the file
    # header, including when a downloaded image has been saved with a video extension.
    try:
        with retry_file_busy(Image.open, path, formats=("JPEG", "PNG", "WEBP", "GIF", "BMP", "TIFF")) as opened:
            if not getattr(opened, "is_animated", False):
                raise ExtractInputError("输入文件是静态图片，抽帧需要视频", "invalid_media_type")
    except Image.DecompressionBombError as exc:
        raise ExtractInputError("输入图像尺寸超出可读取范围", "invalid_media_type") from exc
    except (OSError, SyntaxError):
        pass  # Delegate video formats and unrecognized files to the configured decoder.

def _fetch_url(url: str, ctx: RuntimeContext | None) -> Path:
    fetcher = _resolve_fetcher(ctx)
    dest = _download_dest(url, ctx)
    return Path(fetcher.fetch(url, dest)).resolve()

def _download_dest(url: str, ctx: RuntimeContext | None) -> Path:
    cache = _artifact_dir(ctx) / "video_cache"
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    suffix = Path(urllib.parse.urlparse(url).path).suffix.lower()
    if suffix not in _VIDEO_SUFFIXES:
        suffix = ".mp4"
    return cache / f"{digest}{suffix}"

def _as_http_url(token: str) -> str | None:
    parsed = urllib.parse.urlparse(token)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return token
    return None

def _looks_like_path(token: str) -> bool:
    path = Path(token)
    if path.suffix.lower() in _VIDEO_SUFFIXES:
        return True
    return "/" in token or "\\" in token or path.is_absolute()

def _resolve_extractor(ctx: RuntimeContext | None) -> FrameExtractor:
    extras = ctx.extras if ctx is not None else {}
    injected = extras.get("frame_extractor")
    if injected is None:
        return FfmpegFrameExtractor()
    if not isinstance(injected, FrameExtractor):
        raise EngineUnavailableError("frame_extractor 必须提供 extract(video, timestamp_sec, out_path)")
    return injected

def _resolve_fetcher(ctx: RuntimeContext | None) -> VideoFetcher:
    extras = ctx.extras if ctx is not None else {}
    injected = extras.get("video_fetcher")
    if injected is None:
        return HttpVideoFetcher()
    if not isinstance(injected, VideoFetcher):
        raise EngineUnavailableError("video_fetcher 必须提供 fetch(url, dest)")
    return injected

def _probe_duration(extractor: FrameExtractor, video: Path) -> float | None:
    probe = getattr(extractor, "probe_duration", None)
    if not callable(probe):
        return None
    try:
        value = probe(video)
    except (OSError, RuntimeError, ExtractFailedError):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value)
    return None

def _register_frame(path: Path, ctx: RuntimeContext | None) -> tuple[str, Path]:
    store = ctx.image_store if ctx is not None else None
    resolved = Path(path).resolve()
    if store is not None:
        image_id = store.register(resolved)
        return image_id, store.path_for(image_id)
    return resolved.stem, resolved

def _artifact_dir(ctx: RuntimeContext | None) -> Path:
    extras = ctx.extras if ctx is not None else {}
    raw = extras.get("artifact_dir")
    if raw:
        directory = Path(str(raw))
        directory.mkdir(parents=True, exist_ok=True)
        return directory
    return Path(tempfile.mkdtemp(prefix="video_frame_extract_"))

def _ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ExtractFailedError("未安装 imageio-ffmpeg，无法抽帧") from exc
    return str(imageio_ffmpeg.get_ffmpeg_exe())

def _parse_showinfo(text: str) -> tuple[float | None, int | None, int | None]:
    pts: float | None = None
    width: int | None = None
    height: int | None = None
    for line in text.splitlines():
        if "pts_time:" not in line:
            continue
        match_pts = _PTS_TIME_RE.search(line)
        if match_pts:
            pts = float(match_pts.group(1))
        match_size = _SHOWINFO_SIZE_RE.search(line)
        if match_size:
            width = int(match_size.group(1))
            height = int(match_size.group(2))
    return pts, width, height

def _parse_duration(text: str) -> float | None:
    match = _DURATION_RE.search(text)
    if match is None or match.group(1) is None:
        return None
    hours = int(match.group(1))
    minutes = int(match.group(2))
    seconds = float(match.group(3))
    return hours * 3600 + minutes * 60 + seconds

def _save_download(
    response: Any, dest: Path, max_bytes: int, remaining: Callable[[], float],
    *, reserve_retry: bool,
) -> None:
    try:
        expected = int(response.headers.get("Content-Length", ""))
    except ValueError:
        expected = -1
    if expected > max_bytes:
        raise ExtractInputError("远程视频超过大小上限", "video_too_large")

    read = getattr(response, "read1", response.read)
    temporary_path = None
    total = 0
    prefix = bytearray()
    try:
        with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as output:
            temporary_path = Path(output.name)
            while True:
                seconds = remaining()
                # urllib3 exposes the live tunnel on its connection. A closing HTTP/1
                # response may own the socket itself until its last byte has been read.
                sock = getattr(getattr(response, "connection", None), "sock", None)
                if sock is None:
                    http_response = getattr(response, "_fp", response)
                    sock = getattr(getattr(getattr(http_response, "fp", None), "raw", None), "_sock", None)
                if sock is not None:
                    sock.settimeout(seconds / 2 if reserve_retry else seconds)
                chunk = read(64 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ExtractInputError("远程视频超过大小上限", "video_too_large")
                if len(prefix) < 512:
                    prefix.extend(chunk[:512 - len(prefix)])
                    if prefix.lstrip().lower().startswith((b"<!doctype html", b"<html")):
                        raise ExtractInputError("链接返回播放网页，请提供可下载视频", "unsupported_media")
                output.write(chunk)
        remaining()
        if total < expected:
            raise http.client.IncompleteRead(b"", expected - total)
        if not total:
            raise ExtractInputError("远程视频下载为空", "empty_video")
        retry_file_busy(temporary_path.replace, dest)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

def _stamp(timestamp_sec: float) -> str:
    return f"t{timestamp_sec:.3f}".replace(".", "p")

def _try_json(text: str) -> Any:
    if not text or text[0] not in "[{":
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None

def _fail(error: str, error_code: str) -> Observation:
    return Observation(ok=False, result=None, error=error, error_code=error_code)
