"""只读训练 JSONL，并还原本仓库导出的 Thought/Action/Tool 消息。"""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import Any, TextIO
from zipfile import ZipFile

from pipeline.schemas.dataset import DatasetEntry
from pipeline.schemas.trajectory import Action, Trajectory, TrajectoryStep


def iter_jsonl_lines(input_path: Path) -> Iterator[tuple[Path, str, str]]:
    """返回 (来源文件, 含成员名/行号的位置, 非空行)，ZIP 不落盘解压。

    目录或 ZIP 同时包含合并文件和 shards 时，只读 shards，避免重复采样。
    """
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        with ZipFile(input_path) as archive:
            members = _prefer_shards(
                name for name in archive.namelist() if name.lower().endswith(".jsonl")
            )
            if not members:
                raise ValueError(f"ZIP 中没有 JSONL：{input_path}")
            for name in members:
                with (
                    archive.open(name) as raw,
                    io.TextIOWrapper(raw, encoding="utf-8-sig") as stream,
                ):
                    yield from _lines(stream, input_path, f"{input_path}::{name}")
        return
    if input_path.is_dir():
        names = _prefer_shards(
            path.relative_to(input_path).as_posix()
            for path in input_path.rglob("*.jsonl")
        )
        paths = [input_path / name for name in names]
    elif input_path.is_file() and input_path.suffix.lower() == ".jsonl":
        paths = [input_path]
    else:
        raise ValueError(f"需要轨迹目录、JSONL 文件或 ZIP：{input_path}")
    if not paths:
        raise ValueError(f"输入目录没有阶段3轨迹或 JSONL：{input_path}")
    for path in paths:
        with path.open(encoding="utf-8-sig") as stream:
            yield from _lines(stream, path, str(path))


def _prefer_shards(names: Iterator[str]) -> list[str]:
    all_names = sorted(names)
    shards = [name for name in all_names if "shards" in PurePosixPath(name).parts[:-1]]
    return shards or all_names


def _lines(stream: TextIO, path: Path, source: str) -> Iterator[tuple[Path, str, str]]:
    for number, line in enumerate(stream, start=1):
        if line.strip():
            yield path, f"{source}:{number}", line


def trajectory_from_entry(payload: dict[str, Any]) -> Trajectory:
    """还原结构，不改写推理、参数和回执，不读取图片或外部资料。"""
    entry = DatasetEntry.model_validate(payload)
    messages = entry.messages
    if len(messages) < 3 or [m.role for m in messages[:2]] != ["system", "user"]:
        raise ValueError("消息必须由 system、user 开始，随后包含轨迹步骤")
    if not entry.id.strip():
        raise ValueError("轨迹 id 不能为空")
    user_lines = messages[1].content.split("\n")
    image_paths = [line[8:-1] for line in user_lines if _is_image_line(line)]
    user_query = "\n".join(line for line in user_lines if not _is_image_line(line))
    steps: list[TrajectoryStep] = []
    for message in messages[2:]:
        if message.role == "assistant":
            if steps and steps[-1].event_type == "final":
                raise ValueError("final_answer 后不能再有步骤")
            content = message.content
            if not content.startswith("Thought: "):
                raise ValueError("assistant 消息缺少 Thought: 前缀")
            thought, separator, action_text = content[9:].rpartition("\nAction: ")
            if separator:
                raw_action = json.loads(action_text)
                action = Action.model_validate(raw_action)
                event_type = "final" if action.tool == "final_answer" else "tool_call"
                steps.append(
                    TrajectoryStep(
                        event_type=event_type, thought=thought, action=action
                    )
                )
            else:
                steps.append(
                    TrajectoryStep(event_type="reasoning", thought=content[9:])
                )
        elif message.role == "tool":
            if (
                not steps
                or steps[-1].event_type != "tool_call"
                or steps[-1].observation is not None
            ):
                raise ValueError("tool 回执必须紧随尚无回执的工具调用")
            observation = json.loads(message.content)
            if not isinstance(observation, dict):
                raise ValueError("tool 回执必须是 JSON 对象")
            steps[-1].observation = observation
        else:
            raise ValueError(f"轨迹中出现额外的 {message.role} 消息")
    return Trajectory(
        id=entry.id,
        system_prompt=messages[0].content,
        user_query=user_query,
        image_paths=image_paths,
        steps=steps,
    )


def _is_image_line(line: str) -> bool:
    return line.startswith("[Image: ") and line.endswith("]")
