"""video_frame_extract 执行器测试；禁止真实外网。"""

from __future__ import annotations

import http.client
import io
import socket
import ssl
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from dotenv import load_dotenv
from PIL import Image

from tool import execute
from tool._call_control import CallControl, current_call
from tool.contract import Observation, RuntimeContext
from tool.mcp.session import observation_payload
from tool.runtime import FilesystemImageStore
from tool.video_frame_extract import _extract
from tool.video_frame_extract._extract import ExtractFailedError, ExtractInputError, ExtractedFrame, HttpVideoFetcher


class FakeFrameExtractor:
    """测试替身：按秒级时间戳写图，可返回与请求不同的实际 PTS。"""

    name = "fake"

    def __init__(
        self,
        *,
        actual_offset: float = 0.0,
        max_time: float | None = None,
        size: tuple[int, int] = (32, 24),
        duration_sec: float | None = None,
        color: tuple[int, int, int] = (10, 20, 30),
    ) -> None:
        self.actual_offset = actual_offset
        self.max_time = max_time
        self.size = size
        self.duration_sec = duration_sec
        self.color = color
        self.calls: list[tuple[str, float]] = []

    def extract(
        self,
        video: Path,
        timestamp_sec: float,
        out_path: Path,
    ) -> ExtractedFrame:
        self.calls.append((str(video), timestamp_sec))
        if self.max_time is not None and timestamp_sec > self.max_time:
            raise ExtractFailedError(f"时间点超出视频: {timestamp_sec}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", self.size, self.color).save(out_path, format="JPEG")
        return ExtractedFrame(
            requested_time_sec=timestamp_sec,
            extracted_time_sec=timestamp_sec + self.actual_offset,
            width=self.size[0],
            height=self.size[1],
        )

    def probe_duration(self, video: Path) -> float | None:
        del video
        return self.duration_sec


class FakeVideoFetcher:
    """测试替身：把预置本地视频复制到 dest，不访问网络。"""

    name = "fake"

    def __init__(self, source: Path) -> None:
        self.source = source
        self.calls: list[tuple[str, str]] = []

    def fetch(self, url: str, dest: Path) -> Path:
        self.calls.append((url, str(dest)))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.source.read_bytes())
        return dest


def _video(path: Path, frames: int = 10, fps: float = 10.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (32, 24))
    assert writer.isOpened()
    for index in range(frames):
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        frame[:, :] = (index * 12, 40, 80)
        writer.write(frame)
    writer.release()
    return path


def _retrieve(
    *,
    video: Path | None = None,
    inputs: dict[str, object] | None = None,
    extractor: FakeFrameExtractor | None = None,
    fetcher: FakeVideoFetcher | None = None,
    ctx: RuntimeContext | None = None,
    tmp_path: Path | None = None,
) -> Observation:
    payload: dict[str, object] = {}
    if video is not None:
        payload["video"] = str(video)
        payload["timestamps"] = 0.2
    if inputs:
        payload.update(inputs)
    runtime = ctx
    extras: dict[str, Any]
    if runtime is None:
        extras = {}
        if tmp_path is not None:
            extras["artifact_dir"] = str(tmp_path / "out")
        runtime = RuntimeContext(extras=extras)
    else:
        extras = runtime.extras
        if tmp_path is not None and "artifact_dir" not in extras:
            extras["artifact_dir"] = str(tmp_path / "out")
    if extractor is not None:
        extras["frame_extractor"] = extractor
    if fetcher is not None:
        extras["video_fetcher"] = fetcher
    return execute(
        "video_frame_extract",
        "frame_retrieve",
        purpose="抽取指定时刻画面",
        inputs=payload,
        ctx=runtime,
    )


def test_missing_video_and_timestamps_are_missing_input() -> None:
    empty = _retrieve(inputs={})
    assert empty.ok is False
    assert empty.error_code == "missing_input"

    no_time = _retrieve(inputs={"video": "clip.mp4"})
    assert no_time.ok is False
    assert no_time.error_code == "missing_input"


def test_ffmpeg_extracts_frame_by_seconds_and_timecode(tmp_path: Path) -> None:
    source = _video(tmp_path / "clip.mp4")
    store = FilesystemImageStore(tmp_path / "store")
    ctx = RuntimeContext(
        extras={"artifact_dir": str(tmp_path / "out")},
        image_store=store,
    )
    observation = _retrieve(
        video=source,
        inputs={"timestamps": ["00:00:00.300", 0.5]},
        ctx=ctx,
        tmp_path=tmp_path,
    )
    assert observation.ok is True
    assert observation.result is not None
    frames = observation.result["frames"]
    assert len(frames) == 2
    for item in frames:
        assert item["width"] == 32
        assert item["height"] == 24
        assert item["source_video"] == str(source)
        opened = Image.open(store.path_for(item["image_id"]))
        assert opened.size == (32, 24)
        assert abs(item["extracted_time_sec"] - item["requested_time_sec"]) < 0.2
    assert observation.result["applied"]["seek"] == "ffmpeg_timestamp"
    assert observation.artifacts["image_ids"] == [item["image_id"] for item in frames]


def test_fake_extractor_records_seconds_not_frame_index(tmp_path: Path) -> None:
    source = _video(tmp_path / "clip.mp4")
    extractor = FakeFrameExtractor(actual_offset=-0.02)
    observation = _retrieve(
        video=source,
        inputs={"timestamps": 0.5, "view": "aerial"},
        extractor=extractor,
        tmp_path=tmp_path,
    )
    assert observation.ok is True
    assert observation.result is not None
    assert extractor.calls == [(str(source.resolve()), 0.5)]
    frame = observation.result["frames"][0]
    assert frame["requested_time_sec"] == 0.5
    assert frame["extracted_time_sec"] == 0.48
    assert observation.result["applied"]["view"] == "aerial"
    assert "view" not in frame
    assert "只能提取已有画面" in observation.result["assumptions"][2]


def test_result_id_uses_previous_source_url_and_fake_fetcher(tmp_path: Path) -> None:
    source = _video(tmp_path / "clip.mp4")
    fetcher = FakeVideoFetcher(source)
    extractor = FakeFrameExtractor()
    ctx = RuntimeContext(
        extras={"artifact_dir": str(tmp_path / "out")},
        previous_tool_result={
            "results": [
                {
                    "result_id": "ms_1",
                    "media_id": "File:Bridge_drone.webm",
                    "url": "https://commons.example/wiki/File:Bridge_drone.webm",
                    "source_url": "https://upload.example/v/v1/drone.webm",
                }
            ]
        },
    )
    observation = _retrieve(
        inputs={"video": "ms_1", "timestamps": [0.1]},
        extractor=extractor,
        fetcher=fetcher,
        ctx=ctx,
        tmp_path=tmp_path,
    )
    assert observation.ok is True
    assert fetcher.calls[0][0] == "https://upload.example/v/v1/drone.webm"
    assert extractor.calls[0][1] == 0.1
    assert observation.result is not None
    assert observation.result["video"] == "ms_1"


def test_registered_photo_is_rejected_before_download(tmp_path: Path) -> None:
    from tool.media_search._results import register_hits

    ctx = RuntimeContext()
    hit, = register_hits([{"media_kind": "photo", "source_url": "https://example.org/photo.png"}], ctx)
    fetcher = FakeVideoFetcher(tmp_path / "unused")
    obs = _retrieve(inputs={"video": hit["result_id"], "timestamps": 0}, fetcher=fetcher, ctx=ctx)
    assert not obs.ok and obs.error_code == "invalid_media_type"
    assert not fetcher.calls


def test_legacy_photo_with_a_video_extension_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "cached.mp4"
    Image.new("RGB", (12, 12)).save(path, format="PNG")
    ctx = RuntimeContext(previous_tool_result={"results": [{"result_id": "old_hit", "source_url": str(path)}]})
    extractor = FakeFrameExtractor()
    obs = _retrieve(inputs={"video": "old_hit", "timestamps": 0}, extractor=extractor, ctx=ctx)
    assert not obs.ok and obs.error_code == "invalid_media_type"
    assert not extractor.calls


def test_unknown_result_id_is_rejected(tmp_path: Path) -> None:
    observation = _retrieve(
        inputs={"video": "ms_missing", "timestamps": 0.1},
        extractor=FakeFrameExtractor(),
        ctx=RuntimeContext(previous_tool_result={"results": []}),
        tmp_path=tmp_path,
    )
    assert observation.ok is False
    assert observation.error_code == "unknown_result_id"


def test_out_of_range_timestamp_goes_to_missing(tmp_path: Path) -> None:
    source = _video(tmp_path / "clip.mp4")
    extractor = FakeFrameExtractor(duration_sec=1.0, max_time=1.0)
    observation = _retrieve(
        video=source,
        inputs={"timestamps": [0.2, 9.0]},
        extractor=extractor,
        tmp_path=tmp_path,
    )
    assert observation.ok is True
    assert observation.result is not None
    assert len(observation.result["frames"]) == 1
    assert observation.result["frames"][0]["requested_time_sec"] == 0.2
    assert observation.result["missing"][0]["requested_time_sec"] == 9.0
    assert extractor.calls == [(str(source.resolve()), 0.2)]


def test_all_timestamps_fail_is_extract_failed(tmp_path: Path) -> None:
    source = _video(tmp_path / "clip.mp4")
    extractor = FakeFrameExtractor(duration_sec=1.0)
    observation = _retrieve(
        video=source,
        inputs={"timestamps": 99},
        extractor=extractor,
        tmp_path=tmp_path,
    )
    assert observation.ok is False
    assert observation.error_code == "extract_failed"


def test_invalid_timestamp_is_rejected(tmp_path: Path) -> None:
    source = _video(tmp_path / "clip.mp4")
    observation = _retrieve(
        video=source,
        inputs={"timestamps": "not-a-time"},
        extractor=FakeFrameExtractor(),
        tmp_path=tmp_path,
    )
    assert observation.ok is False
    assert observation.error_code == "invalid_timestamp"


def test_missing_local_video_is_video_not_found(tmp_path: Path) -> None:
    observation = _retrieve(
        inputs={"video": str(tmp_path / "absent.mp4"), "timestamps": 0.1},
        extractor=FakeFrameExtractor(),
        tmp_path=tmp_path,
    )
    assert observation.ok is False
    assert observation.error_code == "video_not_found"


def test_json_timestamp_array_and_image_store(tmp_path: Path) -> None:
    source = _video(tmp_path / "clip.mp4")
    store = FilesystemImageStore(tmp_path / "store")
    extractor = FakeFrameExtractor()
    observation = _retrieve(
        video=source,
        inputs={"timestamps": "[0.1, 0.4]"},
        extractor=extractor,
        ctx=RuntimeContext(
            extras={"artifact_dir": str(tmp_path / "out")},
            image_store=store,
        ),
        tmp_path=tmp_path,
    )
    assert observation.ok is True
    assert observation.result is not None
    assert [item["requested_time_sec"] for item in observation.result["frames"]] == [0.1, 0.4]
    assert extractor.calls[0][1] == 0.1
    assert extractor.calls[1][1] == 0.4
    for item in observation.result["frames"]:
        assert store.path_for(item["image_id"]).is_file()


def test_same_timestamp_in_one_session_keeps_both_frames(tmp_path: Path) -> None:
    first_video = tmp_path / "first.mp4"
    second_video = tmp_path / "second.mp4"
    first_video.touch()
    second_video.touch()
    store = FilesystemImageStore(tmp_path / "store")
    ctx = RuntimeContext(image_store=store)

    first = _retrieve(video=first_video, ctx=ctx, extractor=FakeFrameExtractor(color=(255, 0, 0)), tmp_path=tmp_path)
    assert first.ok
    first_path = store.path_for(first.artifacts["image_ids"][0])
    first_bytes = first_path.read_bytes()

    second = _retrieve(video=second_video, ctx=ctx, extractor=FakeFrameExtractor(color=(0, 0, 255)), tmp_path=tmp_path)
    assert second.ok
    second_path = store.path_for(second.artifacts["image_ids"][0])
    assert first_path != second_path
    assert first_path.read_bytes() == first_bytes
    assert second_path.read_bytes() != first_bytes


_MEDIA_URL = "https://example.com/clip.mp4"


class _DownloadResponse(io.BytesIO):
    def __init__(self, content: bytes, *, length: int | None = None) -> None:
        super().__init__(content)
        self.headers = {"Content-Type": "video/mp4", "Content-Length": str(len(content) if length is None else length)}

    def geturl(self) -> str:
        return _MEDIA_URL


class _TimeoutDuringBody(_DownloadResponse):
    def read1(self, size=-1):
        if self.tell():
            raise TimeoutError("timed out after the first chunk")
        return super().read1(size)


def _mock_downloads(monkeypatch, *results: _DownloadResponse | http.client.HTTPResponse | Exception,
                    on_open: Callable[[float], None] | None = None) -> list[float]:
    monkeypatch.setattr(_extract, "require_public_page_url", lambda url: url)
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(_extract, "_load_dotenv", lambda: None)
    remaining = iter(results)
    timeouts: list[float] = []

    class Opener:
        def __init__(self, result: _DownloadResponse | http.client.HTTPResponse | Exception) -> None:
            self.result = result

        def open(self, request, *, timeout):
            assert request.full_url == _MEDIA_URL
            timeouts.append(timeout)
            if on_open:
                on_open(timeout)
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

    monkeypatch.setattr(_extract.urllib.request, "build_opener", lambda *handlers: Opener(next(remaining)))
    return timeouts


@pytest.mark.parametrize("first_response", [
    urllib.error.URLError(ssl.SSLEOFError()),
    http.client.RemoteDisconnected(),
    _DownloadResponse(b"truncated", length=20),
])
def test_disconnected_video_reopens_once_then_caches_complete_body(monkeypatch, tmp_path: Path, first_response) -> None:
    timeouts = _mock_downloads(monkeypatch, first_response, _DownloadResponse(b"complete"))
    dest = tmp_path / "cache" / "video.mp4"
    fetcher = HttpVideoFetcher(timeout_sec=10)

    assert fetcher.fetch(_MEDIA_URL, dest) == dest
    assert dest.read_bytes() == b"complete"
    assert fetcher.fetch(_MEDIA_URL, dest) == dest
    assert list(dest.parent.iterdir()) == [dest]
    assert all(0 < value <= 10 for value in timeouts)
    assert len(timeouts) == 2


def test_repeated_truncation_leaves_no_cache(monkeypatch, tmp_path: Path) -> None:
    timeouts = _mock_downloads(
        monkeypatch, _DownloadResponse(b"partial", length=10), _DownloadResponse(b"part", length=10),
    )
    dest = tmp_path / "cache" / "video.mp4"

    with pytest.raises(ExtractInputError) as error:
        HttpVideoFetcher().fetch(_MEDIA_URL, dest)

    assert error.value.error_code == "remote_disconnected"
    assert list(dest.parent.iterdir()) == []
    assert len(timeouts) == 2


def test_certificate_failure_is_not_retried(monkeypatch, tmp_path: Path) -> None:
    failure = urllib.error.URLError(ssl.SSLCertVerificationError())
    timeouts = _mock_downloads(monkeypatch, failure)
    with pytest.raises(ExtractInputError) as error:
        HttpVideoFetcher().fetch(_MEDIA_URL, tmp_path / "video.mp4")
    assert error.value.error_code == "tls_certificate_failed"
    assert len(timeouts) == 1


@pytest.mark.parametrize("at_read", [False, True], ids=["connect", "read_after_partial_body"])
def test_video_timeout_can_retry_and_only_commits_complete_bytes(monkeypatch, tmp_path, at_read):
    first = _TimeoutDuringBody(b"partial") if at_read else urllib.error.URLError(TimeoutError())
    timeouts = _mock_downloads(monkeypatch, first, _DownloadResponse(b"complete"))
    dest = tmp_path / "video.mp4"
    assert HttpVideoFetcher(timeout_sec=10).fetch(_MEDIA_URL, dest) == dest
    assert len(timeouts) == 2
    assert dest.read_bytes() == b"complete"
    assert list(tmp_path.iterdir()) == [dest]


def test_last_sized_chunk_closes_http_socket_before_eof_check(monkeypatch, tmp_path):
    client, peer = socket.socketpair()
    with client, peer:
        peer.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nContent-Length: 8\r\n\r\ncomplete")
        with http.client.HTTPResponse(client, url=_MEDIA_URL) as response:
            response.begin()
            # urllib's response reader is the last owner of the socket. Its final
            # sized read releases that owner before the download checks for EOF.
            client.close()
            response.url = _MEDIA_URL
            timeouts = _mock_downloads(monkeypatch, response)
            dest = tmp_path / "video.mp4"
            assert HttpVideoFetcher(timeout_sec=5).fetch(_MEDIA_URL, dest) == dest
            assert response.fp is None and client.fileno() == -1
    assert dest.read_bytes() == b"complete"
    assert len(timeouts) == 1 and list(tmp_path.iterdir()) == [dest]


def test_connect_timeout_reserves_part_of_overall_budget_for_last_attempt(monkeypatch, tmp_path):
    clock = [100.0]
    monkeypatch.setattr(_extract.time, "monotonic", lambda: clock[0])

    def use_first_attempt_budget(timeout):
        if clock[0] == 100:
            clock[0] += timeout

    timeouts = _mock_downloads(monkeypatch, TimeoutError(), _DownloadResponse(b"complete"),
                               on_open=use_first_attempt_budget)
    token = current_call.set(CallControl(deadline=110.0))
    try:
        HttpVideoFetcher(timeout_sec=60).fetch(_MEDIA_URL, tmp_path / "video.mp4")
    finally:
        current_call.reset(token)
    assert len(timeouts) == 2
    assert 0 < timeouts[0] < 10
    assert 0 < timeouts[1] <= 10 - timeouts[0] + 1e-8


def test_expired_overall_deadline_prevents_retry(monkeypatch, tmp_path):
    clock = [100.0]
    monkeypatch.setattr(_extract.time, "monotonic", lambda: clock[0])

    def exhaust_remaining_time(_timeout):
        clock[0] = 104.0

    timeouts = _mock_downloads(monkeypatch, TimeoutError(), on_open=exhaust_remaining_time)
    token = current_call.set(CallControl(deadline=104.0))
    try:
        with pytest.raises(ExtractInputError) as error:
            HttpVideoFetcher(timeout_sec=60).fetch(_MEDIA_URL, tmp_path / "video.mp4")
    finally:
        current_call.reset(token)
    assert error.value.error_code == "timeout"
    assert len(timeouts) == 1
    assert not list(tmp_path.iterdir())


def test_both_timeout_stages_reach_the_tool_observation_without_leaving_cache(monkeypatch, tmp_path):
    timeouts = _mock_downloads(monkeypatch, TimeoutError(), _TimeoutDuringBody(b"part"))
    observed = _retrieve(inputs={"video": _MEDIA_URL, "timestamps": [0]}, tmp_path=tmp_path)
    assert not observed.ok and observed.error_code == "timeout"
    assert len(timeouts) == 2
    info = observation_payload(observed)["diagnostics"]
    assert info["endpoint_host"] == "example.com"
    assert info["retry_count"] == 1 and info["transport_stage"] == "read_body"
    assert any(row.get("transport_stage") == "before_headers" and row.get("error_code") == "timeout"
               for row in info["attempts"])
    assert not list((tmp_path / "out" / "video_cache").iterdir())


@pytest.mark.parametrize(("status", "code"), [
    (401, "authentication_failed"), (403, "permission_denied"), (404, "video_not_found"),
    (410, "video_not_found"), (429, "rate_limited"), (500, "provider_error"),
    (503, "provider_error"),
])
def test_video_http_failure_preserves_status_without_replaying(monkeypatch, tmp_path, status, code):
    timeouts = _mock_downloads(monkeypatch, urllib.error.HTTPError(_MEDIA_URL, status, "failure", {}, None))
    observed = _retrieve(inputs={"video": _MEDIA_URL, "timestamps": [0]}, tmp_path=tmp_path)
    assert not observed.ok and observed.error_code == code
    info = observation_payload(observed)["diagnostics"]
    assert info["http_status"] == status and info["transport_stage"] == "response"
    assert info["endpoint_host"] == "example.com"
    assert info["retry_count"] == 0
    assert len(timeouts) == 1
    assert not list((tmp_path / "out" / "video_cache").iterdir())


@pytest.mark.parametrize(("content", "length", "code"), [
    (b"not read", "1000", "video_too_large"),
    (b"oversized stream", None, "video_too_large"),
    (b"", "0", "empty_video"),
])
def test_size_and_empty_video_fail_without_replay_or_partial_cache(monkeypatch, tmp_path, content, length, code):
    response = _DownloadResponse(content)
    if length is None:
        del response.headers["Content-Length"]
    else:
        response.headers["Content-Length"] = length
    timeouts = _mock_downloads(monkeypatch, response)
    with pytest.raises(ExtractInputError) as error:
        HttpVideoFetcher(max_bytes=8).fetch(_MEDIA_URL, tmp_path / "clip.mp4")
    assert error.value.error_code == code
    assert len(timeouts) == 1
    assert not list(tmp_path.iterdir())


def test_cancel_between_attempts_skips_retry_and_cleans_up(monkeypatch, tmp_path):
    control = CallControl()
    timeouts = _mock_downloads(monkeypatch, TimeoutError(), on_open=lambda timeout: control.cancelled.set())
    token = current_call.set(control)
    try:
        with pytest.raises(ExtractInputError) as error:
            HttpVideoFetcher(timeout_sec=10).fetch(_MEDIA_URL, tmp_path / "video.mp4")
    finally:
        current_call.reset(token)
    assert error.value.error_code == "cancelled"
    assert len(timeouts) == 1
    assert not list(tmp_path.iterdir())


def test_remote_video_gate_loads_dotenv_and_respects_host_override(monkeypatch, tmp_path: Path) -> None:
    timeouts = _mock_downloads(monkeypatch, _DownloadResponse(b"complete"))
    dotenv = tmp_path / ".env"
    dotenv.write_text("ALLOW_REAL_TOOL_API=true\n", encoding="utf-8")
    monkeypatch.setattr(_extract, "_load_dotenv", lambda: load_dotenv(dotenv, override=False))

    fetcher = HttpVideoFetcher()
    dest = tmp_path / "video.mp4"
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "false")
    with pytest.raises(_extract.EngineUnavailableError):
        fetcher.fetch(_MEDIA_URL, dest)
    assert not timeouts

    monkeypatch.delenv("ALLOW_REAL_TOOL_API")
    assert fetcher.fetch(_MEDIA_URL, dest) == dest
    assert len(timeouts) == 1
