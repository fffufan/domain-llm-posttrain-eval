"""End-to-end runnable CLI demo executing data filtering, leakage check, formatting, and evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from posttrain_eval.evaluator import CostLedger, generate_markdown_report
from posttrain_eval.formatters import (
    export_dpo_messages_jsonl,
    export_grpo_rlvr_jsonl,
    export_sft_messages_jsonl,
)
from posttrain_eval.quality_filter import (
    PostTrainQualityFilter,
    split_by_entity_group,
    verify_zero_entity_leakage,
)
from posttrain_eval.schema import BenchmarkCase, PreferencePair, SyntheticCandidate


def _load_jsonl(path: Path, model_cls: type) -> list:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(model_cls.model_validate(json.loads(line)))
    return items


def main() -> None:
    raw_cand_path = ROOT_DIR / "examples" / "raw_synthetic_candidates.jsonl"
    raw_dpo_path = ROOT_DIR / "examples" / "preference_pairs_raw.jsonl"
    bench_path = ROOT_DIR / "examples" / "benchmark_predictions.jsonl"
    grpo_pass_rates_path = ROOT_DIR / "examples" / "grpo_baseline_pass_rates.json"
    out_dir = ROOT_DIR / "output" / "datasets"
    report_path = ROOT_DIR / "docs" / "sample_eval_report.md"

    candidates = _load_jsonl(raw_cand_path, SyntheticCandidate)
    pref_pairs = _load_jsonl(raw_dpo_path, PreferencePair)
    bench_cases = _load_jsonl(bench_path, BenchmarkCase)
    grpo_baseline_pass_rates = json.loads(grpo_pass_rates_path.read_text(encoding="utf-8"))

    # 1. Run 4-gate quality filter
    qf = PostTrainQualityFilter(dedup_jaccard_threshold=0.80, max_per_category=5, min_judge_score=0.75)
    clean_samples, stats = qf.run(candidates)

    # 2. Entity-grouped leakage-free split
    splits = split_by_entity_group(clean_samples, train_ratio=0.70, val_ratio=0.15, seed=42)
    assert verify_zero_entity_leakage(splits), "CRITICAL: Entity leakage detected across splits!"

    # 3. Export ms-swift / LLaMA-Factory ready JSONL datasets
    n_sft_train = export_sft_messages_jsonl(splits["train"], out_dir / "sft_train.jsonl")
    n_sft_val = export_sft_messages_jsonl(splits["val"], out_dir / "sft_val.jsonl")
    n_dpo = export_dpo_messages_jsonl(pref_pairs, out_dir / "dpo_train.jsonl")
    grpo_candidates = splits["train"]
    n_grpo = export_grpo_rlvr_jsonl(
        grpo_candidates,
        out_dir / "grpo_rlvr_train.jsonl",
        baseline_pass_rates=grpo_baseline_pass_rates,
    )
    grpo_filtered = len(grpo_candidates) - n_grpo

    # 4. Run multi-dimensional evaluation & generate honest Markdown report
    report_md = generate_markdown_report(
        cases=bench_cases,
        filter_stats=stats,
        cost=CostLedger(),
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")

    print("=== Post-Training Pipeline Demo Summary ===")
    print(f"Raw synthetic candidates : {stats.total_input}")
    print(f"  Rejected Gate 1 (Schema/Loop/Boilerplate/CoT): {stats.rejected_gate1_format_or_loop}")
    print(f"  Rejected Gate 2 (MinHash Dedup / Quota)      : {stats.rejected_gate2_near_duplicate + stats.rejected_gate2_quota_overflow}")
    print(f"  Rejected Gate 3 (Ungrounded Quote / Judge)   : {stats.rejected_gate3_ungrounded_or_judge}")
    print(f"Retained high-quality    : {stats.retained_total} (Rejection rate: {stats.overall_rejection_rate:.1%})")
    print(f"Entity-isolated splits   : train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])} (Zero-Leakage Verified)")
    print(f"Exported JSONL files     : SFT_train={n_sft_train}, SFT_val={n_sft_val}, DPO={n_dpo}, GRPO={n_grpo}")
    print(f"GRPO baseline pass-rate filter: kept={n_grpo}, filtered={grpo_filtered}")
    print(f"Generated Eval Report    : {report_path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
