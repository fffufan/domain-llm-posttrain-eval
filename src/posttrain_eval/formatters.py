"""Dataset formatters exporting ms-swift / LLaMA-Factory SFT, DPO, and GRPO JSONL files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from posttrain_eval.schema import PreferencePair, SyntheticCandidate

DEFAULT_REVIEW_SYSTEM_PROMPT = (
    "你是企业合规与法律文档智能审查模型。请严格依据给定的审核要点标准与原文证据片段进行逐项核对，"
    "先在 <think>...</think> 中输出分步核证推理链，再输出严格符合 Schema 的 JSON 审查结论。"
    "若原文未提供足够依据，必须返回“证据不足拒答”，严禁编造条款或原文摘录。"
)


def dataset_mixture_sample_counts(
    domain_sample_count: int,
    domain_fraction: float = 0.8,
) -> tuple[int, int]:
    """Return domain and general sample counts for a requested dataset mixture."""
    if domain_sample_count < 0:
        raise ValueError("domain_sample_count must be non-negative")
    if not 0.0 < domain_fraction < 1.0:
        raise ValueError("domain_fraction must be between 0 and 1")
    general_sample_count = round(domain_sample_count * (1.0 - domain_fraction) / domain_fraction)
    return domain_sample_count, general_sample_count


def format_user_turn(sample: SyntheticCandidate) -> str:
    return (
        f"【审核分类】：{sample.category}\n"
        f"【审核标准】：{sample.rule_standard}\n"
        f"【送审原文证据】：\n{sample.evidence_context}\n\n"
        f"【审查任务】：{sample.instruction}"
    )


def format_assistant_turn(sample: SyntheticCandidate, include_think: bool = True) -> str:
    pretty_json = json.dumps(json.loads(sample.response_json), ensure_ascii=False)
    if include_think and sample.thought_trace.strip():
        return f"<think>\n{sample.thought_trace.strip()}\n</think>\n{pretty_json}"
    return pretty_json


def export_sft_messages_jsonl(
    samples: Iterable[SyntheticCandidate],
    output_path: Path,
    include_think: bool = True,
    system_prompt: str = DEFAULT_REVIEW_SYSTEM_PROMPT,
) -> int:
    """Export ChatML `messages` JSONL ready for ms-swift `swift sft` or LLaMA-Factory."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for s in samples:
            record = {
                "id": s.sample_id,
                "entity_id": s.entity_id,
                "category": s.category,
                "difficulty": s.difficulty,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": format_user_turn(s)},
                    {"role": "assistant", "content": format_assistant_turn(s, include_think)},
                ],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def export_dpo_messages_jsonl(
    pairs: Iterable[PreferencePair],
    output_path: Path,
    system_prompt: str = DEFAULT_REVIEW_SYSTEM_PROMPT,
) -> int:
    """
    Convert preference pairs into ms-swift `messages` + `rejected_messages` format.
    Automatically skips degenerate pairs where `chosen` and `rejected` are identical.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for p in pairs:
            if p.chosen.strip() == p.rejected.strip():
                continue
            record = {
                "id": p.pair_id,
                "entity_id": p.entity_id,
                "category": p.category,
                "failure_type": p.failure_type,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": p.prompt},
                    {"role": "assistant", "content": p.chosen},
                ],
                "rejected_messages": [
                    {"role": "assistant", "content": p.rejected},
                ],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def filter_grpo_by_pass_rate(
    items: Sequence[Dict[str, Any]],
    min_pass_rate: float = 0.125,
    max_pass_rate: float = 0.875,
) -> List[Dict[str, Any]]:
    """
    Filter out trivial (all-correct, pass_rate=1.0) or impossible (all-wrong, pass_rate=0.0)
    prompts before GRPO training. When group reward variance is 0, GRPO advantage is 0
    and wastes rollout compute without producing useful gradients.
    """
    filtered: List[Dict[str, Any]] = []
    for item in items:
        pr = item.get("baseline_pass_rate")
        if pr is None or (min_pass_rate <= float(pr) <= max_pass_rate):
            filtered.append(item)
    return filtered


def export_grpo_rlvr_jsonl(
    samples: Iterable[SyntheticCandidate],
    output_path: Path,
    baseline_pass_rates: Dict[str, float] | None = None,
    min_pass_rate: float = 0.125,
    max_pass_rate: float = 0.875,
) -> int:
    """Export verifiable RLVR tasks (`messages` + `solution` + `source_context`) for `swift rlhf --rlhf_type grpo`."""
    raw_items: List[Dict[str, Any]] = []
    for s in samples:
        parsed = json.loads(s.response_json)
        item: Dict[str, Any] = {
            "id": s.sample_id,
            "entity_id": s.entity_id,
            "messages": [
                {"role": "system", "content": DEFAULT_REVIEW_SYSTEM_PROMPT},
                {"role": "user", "content": format_user_turn(s)},
            ],
            "solution": parsed["review_status"],
            "source_context": s.evidence_context,
        }
        if baseline_pass_rates and s.sample_id in baseline_pass_rates:
            item["baseline_pass_rate"] = baseline_pass_rates[s.sample_id]
        raw_items.append(item)

    kept = filter_grpo_by_pass_rate(raw_items, min_pass_rate=min_pass_rate, max_pass_rate=max_pass_rate)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(kept)
