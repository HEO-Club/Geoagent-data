"""训练消息还原、输入发现和离线准入；不访问真实模型。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest

import run_skill_distill as cli
from pipeline.schemas.trajectory import Action, Trajectory, TrajectoryStep
from pipeline.skill_distill.jsonl import trajectory_from_entry
from pipeline.skill_distill.load import admit_trajectories
from pipeline.skill_distill.run import run_skill_distill
from pipeline.skill_distill.schemas import (
    AnalystResult,
    AtomizeResult,
    DraftSentence,
    SkillBank,
    SkillPatch,
)
from pipeline.stage3_normalize_format.format_jsonl import format_dataset_entry


def _trajectory(trajectory_id: str = "video__t01") -> Trajectory:
    return Trajectory(
        id=trajectory_id,
        system_prompt="geolocate",
        user_query="定位画面\nWorking scope: 辽宁",
        image_paths=["image/第一张.jpg", "image/second.jpg"],
        steps=[
            TrajectoryStep(
                event_type="reasoning", thought="先观察列车涂装\n再比较车门"
            ),
            TrajectoryStep(
                thought="检索两座城市的列车",
                action=Action(
                    tool="web_search",
                    params={
                        "operation": "keyword_search",
                        "inputs": {"query": ["沈阳", "大连"]},
                    },
                ),
                observation={"result": "两种车型均不匹配", "matches": []},
            ),
            TrajectoryStep(event_type="reasoning", thought="扩大候选范围"),
            TrajectoryStep(
                event_type="final",
                thought="结合后续证据给出地点",
                action=Action(tool="final_answer", params={"location": "示例地点"}),
            ),
        ],
    )


def _entry(trajectory_id: str = "video__t01", score: Any = 0.9) -> dict[str, Any]:
    payload = format_dataset_entry(
        _trajectory(trajectory_id), source_video="video"
    ).model_dump()
    payload["quality_score"] = score
    return payload


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8-sig",
    )


def test_exported_messages_round_trip_without_changing_evidence() -> None:
    assert trajectory_from_entry(_entry()).model_dump() == _trajectory().model_dump()


@pytest.mark.parametrize("input_kind", ["file", "directory", "zip"])
def test_input_forms_prefer_shards_and_skip_empty_files(
    tmp_path: Path, input_kind: str
) -> None:
    rows = [_entry("keep", 0.85), _entry("low", 0.84)]
    shard = tmp_path / "dataset" / "shards" / "video.jsonl"
    _write(shard, rows)
    _write(tmp_path / "dataset" / "geolocate_agent.jsonl", rows)
    (shard.parent / "empty.jsonl").touch()
    # 收据不提供逐任务 decision；加载器不读取它。
    (tmp_path / "dataset" / "receipts").mkdir()
    (tmp_path / "dataset" / "receipts" / "video.json").write_text("not JSON")
    if input_kind == "zip":
        source = tmp_path / "dataset.zip"
        with ZipFile(source, "w") as archive:
            for path in (tmp_path / "dataset").rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(tmp_path).as_posix())
    else:
        source = shard if input_kind == "file" else tmp_path / "dataset"
    admitted, skipped = admit_trajectories(source)
    assert [item.trajectory_id for item in admitted] == ["keep"]
    assert admitted[0].trajectory == _trajectory("keep")
    assert len(skipped) == 1 and skipped[0].trajectory_id == "low"
    assert "video.jsonl:2" in skipped[0].path


def test_jsonl_quality_gate_and_duplicate_ids(tmp_path: Path) -> None:
    rejected = _entry("rejected", 0.99)
    rejected["decision"] = "reject"
    rows = [
        _entry("keep"),
        _entry("keep"),
        _entry("low", 0.3),
        rejected,
        _entry("unscored", None),
        _entry("bool", True),
        _entry("nan", float("nan")),
        _entry("over_one", 1.1),
    ]
    source = tmp_path / "samples.jsonl"
    _write(source, rows)
    admitted, skipped = admit_trajectories(source)
    assert [item.trajectory_id for item in admitted] == ["keep"]
    reasons = {item.trajectory_id: item.reason for item in skipped}
    assert reasons["keep"] == "重复 trajectory id"
    assert reasons["rejected"] == "JSONL decision=reject"
    assert "quality_score" in reasons["unscored"]
    assert len(skipped) == 7
    admitted, _ = admit_trajectories(source, allow_unscored=True)
    assert [item.trajectory_id for item in admitted] == ["keep", "unscored"]


@pytest.mark.parametrize(
    "broken", ["action", "orphan_tool", "double_tool", "after_final"]
)
def test_bad_message_pairing_is_reported_without_losing_next_row(
    tmp_path: Path, broken: str
) -> None:
    bad = _entry("broken")
    messages = bad["messages"]
    if broken == "action":
        messages[3]["content"] = "Thought: 查询\nAction: {bad JSON}"
    elif broken == "orphan_tool":
        messages.pop(3)
    elif broken == "double_tool":
        messages.insert(5, dict(messages[4]))
    else:
        messages.append({"role": "assistant", "content": "Thought: 额外步骤"})
    source = tmp_path / "samples.jsonl"
    _write(source, [bad, _entry("good")])
    with source.open("a", encoding="utf-8") as stream:
        stream.write("{invalid JSON}\n")
    admitted, skipped = admit_trajectories(source)
    assert [item.trajectory_id for item in admitted] == ["good"]
    assert len(skipped) == 2
    assert skipped[0].path.endswith("samples.jsonl:1")
    assert skipped[1].path.endswith("samples.jsonl:3")
    assert all("无法解析" in item.reason for item in skipped)


def test_stage3_directory_keeps_priority_over_exported_jsonl(tmp_path: Path) -> None:
    task = tmp_path / "task"
    task.mkdir()
    (task / "stage3_trajectory.json").write_text(
        _trajectory().model_dump_json(), encoding="utf-8"
    )
    (task / "stage4_confidence.json").write_text(
        '{"quality_score": 0.9}', encoding="utf-8"
    )
    _write(tmp_path / "shards" / "video.jsonl", [_entry("duplicate_export")])
    admitted, skipped = admit_trajectories(tmp_path)
    assert [item.trajectory_id for item in admitted] == ["video__t01"]
    assert skipped == []


def test_jsonl_reuses_existing_distillation_and_merge(tmp_path: Path) -> None:
    source = tmp_path / "samples.jsonl"
    _write(source, [_entry("t1"), _entry("t2"), _entry("low", 0.3)])
    catalog = tmp_path / "catalog.json"
    catalog.write_text(
        json.dumps(
            {
                "trees": [
                    {
                        "canonical": {
                            "name": "web_search",
                            "operations": [{"name": "keyword_search"}],
                        }
                    }
                ]
            }
        )
    )
    sentence = DraftSentence(
        kind="planning",
        text="候选车型不匹配时扩大搜索范围",
        applicability="已检索候选城市但外观均不符",
        level="region",
    )
    calls = []

    def fake_call(prompt: str, response_model: type[Any]) -> Any:
        calls.append(prompt)
        assert "两种车型均不匹配" in prompt
        if response_model is AtomizeResult:
            return AtomizeResult(sentences=[sentence])
        return AnalystResult(patches=[SkillPatch(op="add", sentence=sentence)])

    output = tmp_path / "out"
    report = run_skill_distill(source, output, catalog_path=catalog, caller=fake_call)
    assert report.admitted == 2 and len(report.skipped) == 1
    assert report.skills == 1 and len(calls) == 4
    bank = SkillBank.model_validate_json(
        (output / "skill_bank.json").read_text(encoding="utf-8")
    )
    assert bank.sentences[0].source_trajectory_ids == ["t1", "t2"]


def test_cli_dry_run_never_loads_model_settings_or_calls_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "samples.jsonl"
    _write(source, [_entry("keep"), _entry("low", 0.3)])
    output = tmp_path / "out"

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("dry-run 不应加载模型设置或启动蒸馏")

    monkeypatch.setattr(cli, "get_settings", forbidden)
    monkeypatch.setattr(cli, "run_skill_distill", forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_skill_distill.py",
            "--input",
            str(source),
            "--output",
            str(output),
            "--dry-run",
        ],
    )
    cli.main()
    report = json.loads((output / "admission_report.json").read_text(encoding="utf-8"))
    assert report["input_trajectories"] == 2 and report["admitted"] == 1
    assert report["trajectory_ids"] == ["keep"]
    assert not (output / "skill_bank.json").exists()
