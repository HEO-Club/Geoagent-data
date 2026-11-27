"""stdio MCP 服务：把目录中的 operation 暴露给本地 Agent。"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from mcp.server.lowlevel.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
)

from tool._call_control import CallControl, current_call
from tool.mcp.session import McpSession
from tool.mcp.media import call_with_images

SERVER_NAME = "geoagent-tools"


async def _call_tool(session, lock, name, arguments):
    if name != "video_frame_extract__frame_retrieve":
        async with lock:
            return await asyncio.to_thread(call_with_images, session, name, arguments)

    await lock.acquire()
    control = CallControl()
    token = current_call.set(control)
    worker = asyncio.create_task(asyncio.to_thread(call_with_images, session, name, arguments))
    current_call.reset(token)

    def release_after_worker(task):
        lock.release()
        if not task.cancelled():
            task.exception()

    # A cancelled client can leave a synchronous download in its cleanup block.
    # Keep the session locked until the worker has discarded its partial file.
    worker.add_done_callback(release_after_worker)
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        control.cancelled.set()
        raise


def create_server(session: McpSession | None = None, *, name: str = SERVER_NAME) -> Server:
    """创建 stdio MCP Server；未传入会话时按环境变量初始化。"""

    bound = session or McpSession.from_env()
    tool_lock = asyncio.Lock()

    async def on_list_tools(
        _ctx: Any,
        _params: PaginatedRequestParams | None,
    ) -> ListToolsResult:
        return ListToolsResult(
            tools=[
                Tool(
                    name=spec.name,
                    description=spec.description,
                    input_schema=spec.input_schema,
                )
                for spec in bound.list_specs()
            ]
        )

    async def on_call_tool(
        _ctx: Any,
        params: CallToolRequestParams,
    ) -> CallToolResult:
        arguments = params.arguments if isinstance(params.arguments, dict) else {}
        payload, images = await _call_tool(bound, tool_lock, params.name, arguments)
        return CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text=json.dumps(payload, ensure_ascii=False),
                ), *images
            ]
        )

    return Server(
        name,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


async def run_stdio(session: McpSession | None = None) -> None:
    """以标准输入输出运行 MCP 服务，直到宿主关闭连接。"""

    app = create_server(session)
    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


def main() -> None:
    """``python -m tool.mcp`` 入口。"""

    asyncio.run(run_stdio())
