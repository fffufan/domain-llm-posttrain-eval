"""Unit tests for multi-dimensional benchmark evaluation, pass^k stability, and regression reporting."""

from __future__ import annotations

import json
from pathlib import Path

from posttrain_eval.evaluator import (
    compute_pass_k_stability,
    detect_regressions,
    evaluate_stage,
    generate_markdown_report,
)
from posttrain_eval.schema import BenchmarkCase

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _load_bench() -> list[BenchmarkCase]:
    return [
        BenchmarkCase.model_validate(json.loads(line))
        for line in (EXAMPLES_DIR / "benchmark_predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_stage_progression_and_honest_regression_detection() -> None:
    cases = _load_bench()
    base_m = evaluate_stage(cases, "base_pred", "Base")
    sft_m = evaluate_stage(cases, "sft_pred", "SFT")
    dpo_m = evaluate_stage(cases, "dpo_pred", "DPO")

    assert base_m.overall_acc < sft_m.overall_acc < dpo_m.overall_acc
    assert dpo_m.json_valid_rate == 100.0
    assert dpo_m.refusal_acc == 100.0

    # Must honestly catch eval_09 where SFT passed and DPO over-conservatively regressed
    regs = detect_regressions(cases)
    assert len(regs) == 1
    assert regs[0]["case_id"] == "eval_09"
    assert regs[0]["transition"] == "SFT -> DPO 退化"

    pass_at_3, pass_hat_3, n_eval = compute_pass_k_stability(cases)
    assert n_eval == 10
    assert pass_at_3 > pass_hat_3

    md = generate_markdown_report(cases)
    assert "eval_09" in md
    assert "SFT -> DPO 退化" in md
    assert "pass^3" in md
    assert "### 2. 按业务考点分类准确率" in md
    assert "| 采购招标合规 | 2 |" in md
