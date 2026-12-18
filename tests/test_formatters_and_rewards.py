"""Unit tests for SFT/DPO/GRPO formatters, RLVR anti-hacking rewards, and GRPO variance filter."""

from __future__ import annotations

import json
from pathlib import Path

from posttrain_eval.formatters import (
    export_dpo_messages_jsonl,
    export_grpo_rlvr_jsonl,
    export_sft_messages_jsonl,
    dataset_mixture_sample_counts,
    filter_grpo_by_pass_rate,
)
from posttrain_eval.quality_filter import PostTrainQualityFilter
from posttrain_eval.rewards import (
    compute_grpo_group_advantages,
    schema_and_grounding_reward,
    think_format_reward,
    tri_state_accuracy_reward,
)
from posttrain_eval.schema import PreferencePair, SyntheticCandidate

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_anti_reward_hacking_ignores_labels_inside_think_block() -> None:
    # Model tries to cheat by listing all 3 labels inside <think>, while final JSON says 复核通过
    hacked_completion = (
        "<think>\n候选标签包括复核通过、复核需补充、复核不通过，这里我选通过。\n</think>\n"
        '{"review_status": "复核通过", "risk_level": "低", '
        '"evidence_quotes": [{"doc_name": "a.pdf", "page_no": 1, "quote": "含税总金额36万元"}], '
        '"reasoning": "金额低于50万门槛且审批齐全。", "rectification_advice": "无需修改"}'
    )
    # Gold label is 复核不通过 -> anti-hacking reward MUST score 0.0 (naive substring check would score 1.0!)
    scores_wrong = tri_state_accuracy_reward([hacked_completion], ["复核不通过"])
    assert scores_wrong == [0.0]

    scores_right = tri_state_accuracy_reward([hacked_completion], ["复核通过"])
    assert scores_right == [1.0]

    fmt_scores = think_format_reward([hacked_completion, "无思考标签直接输出"])
    assert fmt_scores == [0.2, 0.0]

    grd_scores = schema_and_grounding_reward(
        [hacked_completion],
        source_context=["《耗材协议》含税总金额36万元，已签批。"],
        source_doc_name=["a.pdf"],
        source_page_no=[1],
    )
    assert grd_scores == [0.6]

    # Partial malformed JSON guessing the right review_status MUST earn 0.0 accuracy (anti-hacking!)
    malformed_guess = '<think>快速猜个标签拿分</think>{"review_status": "复核通过"}'
    assert tri_state_accuracy_reward([malformed_guess], ["复核通过"]) == [0.0]

    # Unparseable JSON inside braces MUST earn 0.0 format reward
    broken_json_think = "<think>推理超过十二个汉字满足长度条件</think>{not_valid_json}"
    assert think_format_reward([broken_json_think]) == [0.0]

    # Fabricated page_no metadata MUST not earn the +0.3 citation grounding bonus
    wrong_page_scores = schema_and_grounding_reward(
        [hacked_completion],
        source_context=["《耗材协议》含税总金额36万元，已签批。"],
        source_doc_name=["a.pdf"],
        source_page_no=[99],
    )
    assert wrong_page_scores == [0.3]


def test_grpo_zero_variance_diagnosis_and_pass_rate_filter() -> None:
    adv_zero, is_zero = compute_grpo_group_advantages([1.0, 1.0, 1.0, 1.0])
    assert is_zero is True
    assert adv_zero == [0.0, 0.0, 0.0, 0.0]

    adv_mixed, is_zero_mixed = compute_grpo_group_advantages([1.0, 0.0, 1.0, 0.0])
    assert is_zero_mixed is False
    assert adv_mixed[0] > 0 and adv_mixed[1] < 0

    items = [
        {"id": "too_easy", "baseline_pass_rate": 1.0},
        {"id": "sweet_spot", "baseline_pass_rate": 0.5},
        {"id": "too_hard", "baseline_pass_rate": 0.0},
    ]
    kept = filter_grpo_by_pass_rate(items, min_pass_rate=0.125, max_pass_rate=0.875)
    assert [x["id"] for x in kept] == ["sweet_spot"]

    assert dataset_mixture_sample_counts(800) == (800, 200)
    assert dataset_mixture_sample_counts(9) == (9, 2)


def test_sft_dpo_grpo_exporters(tmp_path: Path) -> None:
    raw = [
        SyntheticCandidate.model_validate(json.loads(line))
        for line in (EXAMPLES_DIR / "raw_synthetic_candidates.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clean, _ = PostTrainQualityFilter().run(raw)

    sft_path = tmp_path / "sft.jsonl"
    assert export_sft_messages_jsonl(clean[:3], sft_path) == 3
    first_sft = json.loads(sft_path.read_text(encoding="utf-8").splitlines()[0])
    assert [m["role"] for m in first_sft["messages"]] == ["system", "user", "assistant"]
    assert "<think>" in first_sft["messages"][2]["content"]

    pairs = [
        PreferencePair.model_validate(json.loads(line))
        for line in (EXAMPLES_DIR / "preference_pairs_raw.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dpo_path = tmp_path / "dpo.jsonl"
    assert export_dpo_messages_jsonl(pairs, dpo_path) == 3
    first_dpo = json.loads(dpo_path.read_text(encoding="utf-8").splitlines()[0])
    assert "rejected_messages" in first_dpo

    grpo_path = tmp_path / "grpo.jsonl"
    pass_rates = {clean[0].sample_id: 1.0, clean[1].sample_id: 0.375}
    assert export_grpo_rlvr_jsonl(clean[:2], grpo_path, baseline_pass_rates=pass_rates) == 1
