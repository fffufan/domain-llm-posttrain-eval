"""Unit tests for the 4-gate post-training quality filter and entity-grouped leakage-free splitter."""

from __future__ import annotations

import json
from pathlib import Path

from posttrain_eval.quality_filter import (
    PostTrainQualityFilter,
    _lsh_band_keys,
    split_by_entity_group,
    verify_zero_entity_leakage,
)
from posttrain_eval.schema import SyntheticCandidate

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_lsh_banding_builds_disjoint_band_keys() -> None:
    signature = tuple(range(32))
    keys = _lsh_band_keys(signature, bands=8)

    assert len(keys) == 8
    assert keys[0] == (0, (0, 1, 2, 3))
    assert keys[-1] == (7, (28, 29, 30, 31))
    assert len(set(keys)) == 8

    try:
        PostTrainQualityFilter(num_perm=30, lsh_bands=8)
    except ValueError as exc:
        assert "divisible" in str(exc)
    else:
        raise AssertionError("invalid MinHash band configuration should fail")


def _load_raw_candidates() -> list[SyntheticCandidate]:
    rows = []
    for line in (EXAMPLES_DIR / "raw_synthetic_candidates.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(SyntheticCandidate.model_validate(json.loads(line)))
    return rows


def test_four_gate_filter_catches_all_dirty_categories() -> None:
    raw = _load_raw_candidates()
    assert len(raw) == 18

    qf = PostTrainQualityFilter(dedup_jaccard_threshold=0.80, max_per_category=5, min_judge_score=0.75)
    kept, stats = qf.run(raw)

    assert stats.total_input == 18
    # Gate 1 catches: broken JSON, AI boilerplate, repetition loop, CoT-conclusion contradiction (4 items)
    assert stats.rejected_gate1_format_or_loop == 4
    # Gate 2 catches: near-duplicate of cand_001 (1 item)
    assert stats.rejected_gate2_near_duplicate == 1
    # Gate 3 catches: hallucinated quote not present in source context (1 item)
    assert stats.rejected_gate3_ungrounded_or_judge == 1
    assert len(kept) == 12
    assert stats.retained_total == 12


def test_entity_grouped_split_guarantees_zero_leakage() -> None:
    raw = _load_raw_candidates()
    kept, _ = PostTrainQualityFilter().run(raw)

    splits = split_by_entity_group(kept, train_ratio=0.70, val_ratio=0.15, seed=42)
    assert verify_zero_entity_leakage(splits) is True

    # cand_001 and cand_011 share entity_id == "contract_101" and MUST stay in the same bucket
    buckets_for_101 = {
        bucket
        for bucket, items in splits.items()
        for item in items
        if item.entity_id == "contract_101"
    }
    assert len(buckets_for_101) == 1


def test_citation_metadata_mismatch_and_lazy_refusal_are_rejected() -> None:
    raw = _load_raw_candidates()
    base_clean = raw[0]

    # 1. Wrong page_no metadata when source_page_no is specified -> rejected at Gate 3
    wrong_page = base_clean.model_copy(
        update={"sample_id": "meta_bad_page", "source_doc_name": "设备采购合同.pdf", "source_page_no": 99}
    )
    # 2. Lazy refusal ("证据不足拒答") on a non-boundary task that HAS evidence -> rejected at Gate 3
    lazy_refusal = base_clean.model_copy(
        update={
            "sample_id": "lazy_refusal",
            "is_boundary_negative": False,
            "response_json": json.dumps(
                {
                    "review_status": "证据不足拒答",
                    "risk_level": "无现行依据",
                    "evidence_quotes": [],
                    "reasoning": "偷懒不审直接拒答规避错误风险。",
                    "rectification_advice": "请补充送审材料。",
                },
                ensure_ascii=False,
            ),
        }
    )
    kept, stats = PostTrainQualityFilter().run([wrong_page, lazy_refusal])
    assert len(kept) == 0
    assert stats.rejected_gate3_ungrounded_or_judge == 2


def test_synthesizer_records_dead_letter_failures(tmp_path: Path) -> None:
    import asyncio
    from posttrain_eval.synthesizer import SeedAnchor, build_synthesis_user_prompt, synthesize_batch

    seed = SeedAnchor(
        entity_id="ent_fail_1",
        category="采购招标合规",
        doc_name="采购制度.pdf",
        page_no=2,
        rule_standard="单项满50万须公开招标。",
        evidence_context="本次采购总价70万元采用直接采购。",
    )

    neg_prompt = build_synthesis_user_prompt(seed, "hard", is_boundary_negative=True)
    pos_prompt = build_synthesis_user_prompt(seed, "hard", is_boundary_negative=False)
    assert "证据不足拒答" in neg_prompt and "[]" in neg_prompt
    assert "复核需补充" in pos_prompt

    async def _always_fail(_sys: str, _usr: str) -> dict:
        raise RuntimeError("Upstream 503 rate limit simulated")

    out_jsonl = tmp_path / "syn.jsonl"
    res = asyncio.run(
        synthesize_batch([seed], out_jsonl, completion_fn=_always_fail, max_rpm=6000, max_retries=2)
    )
    assert res == []
    dlq_path = out_jsonl.with_suffix(".failures.jsonl")
    assert dlq_path.exists()
    dlq_lines = dlq_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(dlq_lines) == 4  # easy_pos, medium_pos, hard_pos, hard_neg tasks all audited in dead-letter log
