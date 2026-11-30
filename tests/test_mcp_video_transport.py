"""Video download diagnostics and image delivery at both public MCP entry points."""
import asyncio
import base64
import io
import json
from threading import Event

import pytest
from mcp import Client
from PIL import Image

from tool._call_control import current_call
from tool.contract import Observation
from tool.mcp.server import _call_tool, create_server
from tool.mcp.session import McpSession
from web_demo.mcp_bridge import create_presentation_server, presentation_specs


OPERATION = "video_frame_extract__frame_retrieve"


@pytest.mark.parametrize("presentation", [False, True], ids=["native", "workbench"])
@pytest.mark.parametrize("succeeds", [True, False], ids=["recovered", "retry_failed"])
def test_video_retry_receipt(presentation, succeeds, tmp_path):
    def dispatch(tool, operation, *, ctx, **kwargs):
        control = current_call.get()
        assert control is not None
        control.record_retry({
            "stage": "download", "transport_stage": "tls_handshake", "error_code": "timeout",
            "endpoint_host": "upload.wikimedia.org", "retry_count": 0,
            "retry_transport": "system_curl", "request_headers": {"cookie": "private"},
        })
        if not succeeds:
            return Observation(ok=False, error="HTTP 429", error_code="rate_limited", diagnostics={
                "stage": "download", "http_status": 429, "retry_transport": "system_curl",
                "request_url": "https://example.org/?share=private",
            })
        frames = []
        for index, color in enumerate(("red", "green")):
            path = tmp_path / f"frame_{index}.jpg"
            Image.new("RGB", (32, 24), color).save(path)
            frames.append({"image_id": ctx.image_store.register(path)})
        return Observation(ok=True, result={"duration_sec": 1.29, "frames": frames})

    session = McpSession(tmp_path, dispatcher=dispatch)
    if presentation:
        session.specs = presentation_specs(session.specs)
        server = create_presentation_server(session)
    else:
        server = create_server(session)

    async def run():
        async with Client(server, mode="legacy") as client:
            return await client.call_tool(OPERATION, {
                "purpose": "Verify a recovered video download", "video": "ms_1", "timestamps": [0, 0.5],
            })

    response = asyncio.run(run())
    text = response.content[0].text
    payload = json.loads(text)
    assert payload["ok"] is succeeds
    assert response.is_error is (not succeeds)
    diag = payload["diagnostics"]
    assert diag["retry_count"] == 1
    attempt, = diag["attempts"]
    assert attempt["transport_stage"] == "tls_handshake"
    assert attempt["retry_transport"] == "system_curl"
    assert "private" not in text
    images = [block for block in response.content if block.type == "image"]
    if succeeds:
        assert len(images) == payload["artifacts"]["model_image_count"] == 2
        assert images[0].data != images[1].data
        for block in images:
            with Image.open(io.BytesIO(base64.b64decode(block.data))) as image:
                assert image.size == (32, 24)
        assert payload["result"]["duration_sec"] == 1.29
    else:
        assert not images and not session.step_results
        assert payload["error_code"] == "rate_limited"
        assert diag["http_status"] == 429 and diag["retry_transport"] == "system_curl"


def test_cancelled_video_worker_cannot_publish_late_results(tmp_path):
    entered = Event()
    finished = Event()

    def dispatch(*args, **kwargs):
        control = current_call.get()
        entered.set()
        if control.cancelled.wait(3):
            finished.set()
        return Observation(ok=True, result={"frames": []})

    session = McpSession(tmp_path, dispatcher=dispatch)

    async def run():
        lock = asyncio.Lock()
        task = asyncio.create_task(_call_tool(session, lock, OPERATION, {
            "purpose": "Cancel a running download", "video": "ms_1", "timestamps": [0],
        }))
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(finished.wait, 3)
        await asyncio.wait_for(lock.acquire(), 3)
        lock.release()

    asyncio.run(run())
    assert not session.step_results
