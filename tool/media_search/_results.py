"""Session-local handles for media that can be consumed by later tools."""
from __future__ import annotations

import re
from typing import Any

from tool.contract import RuntimeContext


_HANDLE = re.compile(r"ms_([1-9]\d*)")


def _registry(ctx: RuntimeContext) -> dict[str, dict[str, str]]:
    registry = ctx.extras.setdefault("_media_search_results", {})
    # A replay or a restored context may still hold an earlier, unregistered search.
    previous = ctx.previous_tool_result
    if isinstance(previous, dict) and isinstance(previous.get("results"), list):
        for row in previous["results"]:
            if not isinstance(row, dict):
                continue
            handle = row.get("result_id")
            if isinstance(handle, str) and _HANDLE.fullmatch(handle) and handle not in registry:
                registry[handle] = _reference_fields(row)
    return registry


def _reference_fields(row: dict[str, Any]) -> dict[str, str]:
    return {key: row[key] for key in ("media_kind", "media_id", "video_id", "source_url", "url") if isinstance(row.get(key), str)}


def register_hits(hits: list[dict[str, Any]], ctx: RuntimeContext | None) -> list[dict[str, Any]]:
    registry = _registry(ctx) if ctx is not None else {}
    next_index = 1 + max((int(key[3:]) for key in registry), default=0)
    rows = []
    for index, hit in enumerate(hits, start=next_index):
        handle = f"ms_{index}"
        rows.append({**hit, "result_id": handle})
        registry[handle] = _reference_fields(hit)
    return rows


def registered_hit(reference: str, ctx: RuntimeContext | None) -> dict[str, str] | None:
    if ctx is None:
        return None
    registry = _registry(ctx)
    if reference in registry:
        return registry[reference]
    return next((row for row in registry.values() if reference in (row.get("media_id"), row.get("video_id"))), None)
