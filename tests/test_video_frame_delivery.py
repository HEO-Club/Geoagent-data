import subprocess
import sys

import pytest
from PIL import Image

from tool._call_control import CallControl, current_call
from tool.contract import Observation
from tool.mcp.media import call_with_images
from tool.mcp.session import McpSession
from tool.video_frame_extract import _extract as video


OPERATION = "video_frame_extract__frame_retrieve"


class LocalExtractor:
    def __init__(self, on_extract=None):
        self.calls = []
        self.on_extract = on_extract

    def probe_duration(self, path):
        return 1.4

    def extract(self, path, timestamp, output):
        self.calls.append(timestamp)
        Image.new("RGB", (10,10), (int(timestamp*100),20,35)).save(output)
        if self.on_extract:
            self.on_extract()
        return video.ExtractedFrame(timestamp, timestamp, 10, 10)


@pytest.mark.parametrize(("timestamps","expected"), [
    ([0],1), ([0,0.5],2), ([0,0.5,2],2), ([0,0.5,1],0),
])
def test_mcp_frame_limit_counts_only_in_range_times(tmp_path, timestamps, expected):
    path = tmp_path / "source.mp4"
    path.touch()
    session = McpSession(tmp_path)
    extractor = LocalExtractor()
    session.ctx.extras["frame_extractor"] = extractor
    payload, blocks = call_with_images(session, OPERATION,
                                      {"purpose":"Inspect the submitted times", "video":str(path), "timestamps":timestamps})
    assert payload["ok"] is bool(expected)
    assert len(blocks) == len(extractor.calls) == expected
    if expected:
        assert payload["artifacts"]["model_image_ids"] == [f["image_id"] for f in payload["result"]["frames"]]
        assert payload["artifacts"]["model_image_count"] == expected
        if 2 in timestamps:
            assert payload["result"]["missing"][0]["error_code"] == "timestamp_out_of_range"
    else:
        assert payload["error_code"] == "too_many_frames" and not session.step_results


def test_unreadable_video_frame_never_publishes_success(tmp_path):
    def missing(*args, **kwargs):
        return Observation(ok=True,result={"frames":[{"image_id":"img_9000"}]})
    session = McpSession(tmp_path,dispatcher=missing)
    payload, blocks = call_with_images(session, OPERATION,
        {"purpose":"Read frame", "video":"ms_1", "timestamps":[0]})
    assert not blocks and not payload["ok"] and payload["error_code"] == "image_delivery_failed"
    assert not session.step_results and session.ctx.previous_tool_result is None


def test_cancel_mid_extraction_does_not_start_next_frame(tmp_path):
    path = tmp_path / "source.mp4"
    path.touch()
    session = McpSession(tmp_path)
    control = CallControl()
    extractor = LocalExtractor(control.cancelled.set)
    session.ctx.extras["frame_extractor"] = extractor
    token = current_call.set(control)
    try:
        observed = video.execute_frame_retrieve(purpose="cancel", inputs={"video":str(path),"timestamps":[0,0.5,1]},
                                                ctx=session.ctx)
    finally:
        current_call.reset(token)
    assert observed.error_code == "cancelled" and extractor.calls == [0]
    assert not list(tmp_path.rglob("frame_*.jpg"))


def test_cancel_kills_and_reaps_active_decoder(monkeypatch):
    control = CallControl()
    original = subprocess.Popen
    processes = []
    def cancel_after_launch(*args, **kwargs):
        proc = original(*args, **kwargs)
        processes.append(proc)
        control.cancelled.set()
        return proc
    monkeypatch.setattr(subprocess, "Popen", cancel_after_launch)
    token = current_call.set(control)
    try:
        with pytest.raises(video.ExtractInputError) as failure:
            video._run_ffmpeg([sys.executable,"-c","import time; time.sleep(10)"], 15)
    finally:
        current_call.reset(token)
    assert failure.value.error_code == "cancelled"
    assert len(processes)==1 and processes[0].poll() is not None
