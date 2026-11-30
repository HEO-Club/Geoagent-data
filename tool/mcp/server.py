"""stdio MCP 服务：把目录中的 operation 暴露给本地 Agent。"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import ExitStack, asynccontextmanager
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

from tool._call_control import (
    CallControl, OSM_CALL_BUDGET_SECONDS, OSM_TIMEOUT_MESSAGE, OVERPASS_ATTEMPT_LIMIT, current_call,
)
from tool.mcp.session import McpSession, observation_payload
from tool.contract import Observation
from tool.mcp.media import call_with_images

SERVER_NAME = "geoagent-tools"
SATELLITE_QUERY_TIMEOUT_SEC = 75.0
SATELLITE_COMPARE_TIMEOUT_SEC = 120.0
STREETVIEW_CALL_TIMEOUTS = {
    "streetview_query__open": 40.0,
    "streetview_query__navigate": 40.0,
    "streetview_query__change_time": 40.0,
    "streetview_query__capture": 30.0,
}


def _start_tool_worker(session, name, arguments, control):
    token = current_call.set(control)
    try:
        return asyncio.create_task(asyncio.to_thread(call_with_images, session, name, arguments))
    finally:
        current_call.reset(token)


def _overpass_poi_timeout(budget: asyncio.Timeout):
    # Count from request arrival, but only arm the timeout after actual provider selection.
    loop = asyncio.get_running_loop()
    deadline = time.monotonic() + OSM_CALL_BUDGET_SECONDS
    when = loop.time() + OSM_CALL_BUDGET_SECONDS

    def activate(control: CallControl) -> None:
        control.deadline = deadline
        control.retry_on_timeout = True

        def arm_timer() -> None:
            if not control.cancelled.is_set():
                budget.reschedule(when)

        loop.call_soon_threadsafe(arm_timer)

    return activate


async def _call_tool(session, lock, name, arguments):
    is_osm = name.startswith("osm_query__")
    is_poi_search = name == "poi_search__poi_search"
    is_map = name == "map_layer_query__load_layer"
    timeout = OSM_CALL_BUDGET_SECONDS if is_osm else STREETVIEW_CALL_TIMEOUTS.get(name)
    timeout_message = OSM_TIMEOUT_MESSAGE if is_osm else "街景工具调用已达到总时间预算"
    if is_poi_search:
        timeout_message = "Overpass POI 查询已达到总时间预算"
    if is_map:
        received_at = time.monotonic()
        from tool.map_layer_query._layers import MAP_LAYER_TIMEOUT_MESSAGE, map_layer_timeout_sec

        timeout = max(0.0, received_at + map_layer_timeout_sec() - time.monotonic())
        timeout_message = MAP_LAYER_TIMEOUT_MESSAGE
    if name.startswith("satellite_imagery_"):
        timeout = SATELLITE_COMPARE_TIMEOUT_SEC if name.startswith("satellite_imagery_compare__") else SATELLITE_QUERY_TIMEOUT_SEC
        timeout_message = "卫星影像调用已达到总时间预算"
    run_stage = "query" if is_osm else name.split("__", 1)[-1]
    worker = None
    lock_acquired = False
    step_number = None
    first_timeout_diagnostics = {}
    poi_fallback_error = None
    try:
        for retry_count in (0, 1):
            if is_poi_search and retry_count:
                timeout = OSM_CALL_BUDGET_SECONDS
            control = CallControl(
                deadline=time.monotonic() + timeout if timeout is not None else None,
                timeout_message=timeout_message,
                step_number=step_number,
                call_attempt=retry_count + 1,
                poi_fallback_error=poi_fallback_error,
            )
            budget = asyncio.timeout(timeout)
            if is_poi_search and not retry_count:
                control.on_overpass_poi = _overpass_poi_timeout(budget)
            stage = "retry_wait" if retry_count else "queue"
            if is_map:
                control.progress_diagnostics = {"stage": stage, "retry_count": 0}
            try:
                async with budget:
                    if worker is None:
                        await lock.acquire()
                        lock_acquired = True
                        step_number = session.step_index + 1
                    else:
                        # Keep the session locked so references resolve to the same inputs.
                        # The timed-out worker must finish before the retry can publish.
                        await asyncio.wait((worker,))
                        if not worker.cancelled() and worker.exception() is None:
                            completed = worker.result()
                            if completed[0].get("ok"):
                                diagnostics = completed[0].setdefault("diagnostics", {})
                                diagnostics["call_retry_count"] = 0
                                diagnostics.setdefault("endpoint_attempt_count", 0)
                                return completed
                    stage = run_stage
                    if is_map:
                        control.progress_diagnostics = {"stage": stage, "retry_count": 0}
                    worker = _start_tool_worker(session, name, arguments, control)
                    payload, images = await asyncio.shield(worker)
                    if not payload.get("ok") and control.provider_stage:
                        payload.setdefault("diagnostics", {})["stage"] = control.provider_stage
            except TimeoutError:
                if not budget.expired():
                    raise
                control.cancelled.set()
                diagnostics: dict[str, Any] = {"stage": control.provider_stage or stage}
                if is_osm or is_poi_search or is_map:
                    diagnostics.update(control.transport_diagnostics(timed_out=True))
                payload = observation_payload(Observation(
                    ok=False, error=timeout_message, error_code="timeout", diagnostics=diagnostics,
                ))
                images = []
            except asyncio.CancelledError:
                control.cancelled.set()
                raise

            if is_osm or control.retry_on_timeout or retry_count:
                diagnostics = payload.setdefault("diagnostics", {})
                diagnostics["call_retry_count"] = int(retry_count == 1 and stage != "retry_wait")
                diagnostics.setdefault("endpoint_attempt_count", 0)
            if retry_count:
                diagnostics["retry_count"] = diagnostics["call_retry_count"]
                diagnostics["endpoint_attempt_count"] += first_timeout_diagnostics.get("endpoint_attempt_count", 0)
                attempts = first_timeout_diagnostics.get("attempts", []) + diagnostics.get("attempts", [])
                if attempts:
                    diagnostics["attempts"] = attempts[-OVERPASS_ATTEMPT_LIMIT:]
                return payload, images
            if payload.get("error_code") != "timeout" or not control.retry_on_timeout:
                return payload, images
            poi_fallback_error = control.poi_fallback_error
            control.cancelled.set()
            first_timeout_diagnostics = payload.get("diagnostics") or {}
    finally:
        if lock_acquired:
            if worker is not None and not worker.done():
                # The handler can end while the synchronous worker is still running.
                def release_after_worker(task):
                    lock.release()
                    if not task.cancelled():
                        task.exception()
                worker.add_done_callback(release_after_worker)
            else:
                lock.release()


def create_server(session: McpSession | None = None, *, name: str = SERVER_NAME) -> Server:
    """创建 stdio MCP Server；未传入会话时按环境变量初始化。"""

    bound = session or McpSession.from_env()
    tool_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_server):
        with ExitStack() as resources:
            bound.ctx.extras["_mcp_resources"] = resources
            try:
                yield {}
            finally:
                # A cancelled request may still have a synchronous worker using a connection.
                async with tool_lock:
                    bound.ctx.extras.pop("_mcp_resources", None)
                    resources.close()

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
            is_error=payload.get("ok") is False,
            content=[
                TextContent(
                    type="text",
                    text=json.dumps(payload, ensure_ascii=False),
                ), *images
            ]
        )

    return Server(
        name,
        lifespan=lifespan,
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
