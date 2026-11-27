"""Validate duration and per-frame range reports at the MCP boundary."""

from pathlib import Path

import pytest

from tests.test_video_frame_extract import _video
from tool.mcp.media import local_image_content
from tool.mcp.session import McpSession
from tool.video_frame_extract._extract import FfmpegFrameExtractor


OP = "video_frame_extract__frame_retrieve"


@pytest.fixture
def clip(tmp_path: Path):
    video = _video(tmp_path / "one_second.mp4", frames=10, fps=10)
    session = McpSession(tmp_path / "mcp", allowed_file_roots=[tmp_path])
    return session, video


def retrieve(clip, timestamps):
    session, source = clip
    return session.call(OP, {"purpose": "核对实际画面与片长", "video": str(source), "timestamps": timestamps})


def test_mixed_timestamps_preserve_image_and_report_range_errors(clip):
    payload = retrieve(clip, [0.5, 1, 2])
    assert payload["ok"]
    result = payload["result"]
    assert result["duration_sec"] == pytest.approx(1)
    assert [row["requested_time_sec"] for row in result["frames"]] == [0.5]
    assert [(row["requested_time_sec"], row["error_code"]) for row in result["missing"]] == [
        (1, "timestamp_out_of_range"), (2, "timestamp_out_of_range"),
    ]
    images = local_image_content(clip[0], OP, payload)
    assert len(images) == 1 and images[0].data


def test_all_out_of_range_keeps_failure_code_and_exposes_duration(clip):
    payload = retrieve(clip, [1, 2])
    assert not payload["ok"]
    assert payload["error_code"] == "extract_failed"
    assert payload["result"] is None
    assert payload["diagnostics"]["error_code"] == "timestamp_out_of_range"
    assert payload["diagnostics"]["duration_sec"] == pytest.approx(1)
    assert not local_image_content(clip[0], OP, payload)


def test_unknown_duration_leaves_range_undetermined(clip, monkeypatch):
    monkeypatch.setattr(FfmpegFrameExtractor, "probe_duration", lambda self, video: None)
    payload = retrieve(clip, [0.5, 2])
    assert payload["ok"]
    result = payload["result"]
    assert "duration_sec" not in result
    assert [row["requested_time_sec"] for row in result["frames"]] == [0.5]
    assert [row["requested_time_sec"] for row in result["missing"]] == [2]
    assert "error_code" not in result["missing"][0]
