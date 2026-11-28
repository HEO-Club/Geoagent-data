"""streetview_query.open：打开指定地点或候选点的街景"""

from __future__ import annotations

from typing import Any

from tool.contract import Observation, RuntimeContext
from tool.streetview_query._streetview import execute_open


def execute(
    *,
    purpose: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
) -> Observation:
    """解析目标位置，按坐标选择街景源、查找附近全景并建立会话。"""

    return execute_open(purpose=purpose, inputs=inputs, ctx=ctx)
