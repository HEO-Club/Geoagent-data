"""技能蒸馏 CLI。支持阶段3/4 目录、训练 JSONL 和数据集 ZIP。"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from pipeline.config import get_settings
from pipeline.skill_distill import run_skill_distill
from pipeline.skill_distill.load import admit_trajectories


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从阶段3轨迹或训练 JSONL 蒸馏技能库。不读取 groundtruth，不改输入。"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="阶段3产物目录、JSONL 分片目录、单个 .jsonl 或数据集 .zip",
    )
    parser.add_argument(
        "--output",
        default="data/skill_bank",
        help="写出 skill_bank.json、patches.jsonl、merge_report.json",
    )
    parser.add_argument(
        "--catalog",
        default=None,
        help="正式工具目录，缺省为 TOOL_CATALOG_PATH",
    )
    parser.add_argument(
        "--bank",
        default=None,
        help="已有 skill_bank.json。提供时在冻结副本上加深，而不是从空库开始",
    )
    parser.add_argument("--min-quality", type=float, default=0.85)
    parser.add_argument(
        "--allow-unscored",
        action="store_true",
        help="允许缺少阶段4文件或 JSONL quality_score 的轨迹；无效分数仍跳过",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只做本地解析与质量筛选，写 admission_report.json，不调用模型",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.dry_run:
        admitted, skipped = admit_trajectories(
            Path(args.input),
            min_quality=args.min_quality,
            allow_unscored=args.allow_unscored,
        )
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        report_path = output / "admission_report.json"
        report_path.write_text(
            json.dumps(
                {
                    "input": args.input,
                    "min_quality": args.min_quality,
                    "input_trajectories": len(admitted) + len(skipped),
                    "admitted": len(admitted),
                    "trajectory_ids": [item.trajectory_id for item in admitted],
                    "skipped": [item.model_dump() for item in skipped],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"admitted={len(admitted)} skipped={len(skipped)} report={report_path}")
        return
    settings = get_settings()
    report = run_skill_distill(
        Path(args.input),
        Path(args.output),
        catalog_path=Path(args.catalog or settings.TOOL_CATALOG_PATH),
        min_quality=args.min_quality,
        allow_unscored=args.allow_unscored,
        bank_path=Path(args.bank) if args.bank else None,
    )
    print(
        f"admitted={report.admitted} skipped={len(report.skipped)} "
        f"skills={report.skills} examples={report.examples} "
        f"review={report.review_queue}"
    )


if __name__ == "__main__":
    main()
