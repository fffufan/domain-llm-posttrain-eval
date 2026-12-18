"""4-Gate Post-Training Data Quality Funnel & Entity-Grouped Leakage-Free Splitter."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from pydantic import ValidationError

from posttrain_eval.schema import (
    FilterStats,
    StructuredReviewOutput,
    SyntheticCandidate,
)

AI_BOILERPLATE_PATTERNS = (
    "作为一个人工智能",
    "作为AI语言模型",
    "作为一个AI助手",
    "我无法提供法律意见",
    "As an AI language model",
)


def _normalize_text(text: str) -> str:
    """Collapse whitespace and punctuation variations for robust span & shingle matching."""
    return re.sub(r"\s+", "", text.strip().lower())


def has_ngram_repetition_loop(text: str, n: int = 6, max_repeats: int = 3) -> bool:
    """Detect degenerate repetition loops commonly seen in long synthetic CoT / JSON tails."""
    norm = _normalize_text(text)
    if len(norm) < n * max_repeats:
        return False
    counts: Counter[str] = Counter(norm[i : i + n] for i in range(len(norm) - n + 1))
    most_common_cnt = counts.most_common(1)[0][1]
    return most_common_cnt > max_repeats * 2


def char_shingles(text: str, k: int = 3) -> set[str]:
    norm = _normalize_text(text)
    if len(norm) <= k:
        return {norm} if norm else set()
    return {norm[i : i + k] for i in range(len(norm) - k + 1)}


def minhash_signature(shingles: set[str], num_perm: int = 32) -> Tuple[int, ...]:
    """Deterministic MinHash signature using salted BLAKE2b digests (zero third-party C deps)."""
    if not shingles:
        return tuple(0 for _ in range(num_perm))
    sig: List[int] = []
    encoded = [s.encode("utf-8") for s in shingles]
    for seed_idx in range(num_perm):
        salt = seed_idx.to_bytes(2, "little")
        min_h = min(
            int.from_bytes(hashlib.blake2b(b, digest_size=4, person=salt).digest(), "little")
            for b in encoded
        )
        sig.append(min_h)
    return tuple(sig)


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _lsh_band_keys(signature: Tuple[int, ...], bands: int) -> Tuple[Tuple[int, Tuple[int, ...]], ...]:
    rows = len(signature) // bands
    return tuple(
        (band, signature[band * rows : (band + 1) * rows])
        for band in range(bands)
    )


def _check_thought_conclusion_consistency(thought: str, status: str) -> bool:
    """Reject samples where CoT explicitly concludes non-compliance while JSON outputs pass."""
    if not thought.strip():
        return True
    if status == "复核通过" and ("严重违反" in thought or "应判不通过" in thought):
        return False
    if status == "复核不通过" and ("完全符合所有规定" in thought and "未见违规" in thought):
        return False
    return True


def _verify_evidence_grounding(
    cand: SyntheticCandidate,
    parsed_output: StructuredReviewOutput,
) -> bool:
    """
    Gate 3 deterministic groundedness & boundary-refusal consistency check:
    - Refusal boundary tasks (`is_boundary_negative=True`) must output `证据不足拒答` with empty quotes.
    - Non-refusal tasks (`is_boundary_negative=False`) must NOT lazily refuse, must cite >= 1 verbatim
      span from `evidence_context`, and must match `source_doc_name` / `source_page_no` when supplied.
    """
    norm_ctx = _normalize_text(cand.evidence_context)
    if cand.is_boundary_negative:
        return (
            parsed_output.review_status == "证据不足拒答"
            and len(parsed_output.evidence_quotes) == 0
        )

    if parsed_output.review_status == "证据不足拒答":
        return False

    if not parsed_output.evidence_quotes:
        return False

    for eq in parsed_output.evidence_quotes:
        norm_quote = _normalize_text(eq.quote)
        if len(norm_quote) < 4 or norm_quote not in norm_ctx:
            return False
        if cand.source_doc_name:
            nd = _normalize_text(cand.source_doc_name)
            nqd = _normalize_text(eq.doc_name)
            if nd not in nqd and nqd not in nd:
                return False
        if cand.source_page_no is not None and eq.page_no != cand.source_page_no:
            return False
    return True


class PostTrainQualityFilter:
    """
    Four-stage post-training data quality funnel:
      1. Schema validity, boilerplate removal, repetition-loop check, CoT-to-verdict consistency.
      2. MinHash + Jaccard near-duplicate deduplication & per-category quota balancing.
      3. Verbatim source-evidence grounding & cross-model judge score threshold.
    """

    def __init__(
        self,
        dedup_jaccard_threshold: float = 0.82,
        max_per_category: Optional[int] = None,
        min_judge_score: float = 0.75,
        num_perm: int = 32,
        lsh_bands: int = 8,
    ) -> None:
        self.dedup_jaccard_threshold = dedup_jaccard_threshold
        self.max_per_category = max_per_category
        self.min_judge_score = min_judge_score
        self.num_perm = num_perm
        if num_perm <= 0 or lsh_bands <= 0 or num_perm % lsh_bands:
            raise ValueError("num_perm must be positive and divisible by lsh_bands")
        self.lsh_bands = lsh_bands

    def run(
        self,
        candidates: Iterable[SyntheticCandidate],
    ) -> Tuple[List[SyntheticCandidate], FilterStats]:
        stats = FilterStats()
        kept: List[SyntheticCandidate] = []
        kept_shingles: List[set[str]] = []
        lsh_buckets: Dict[Tuple[int, Tuple[int, ...]], set[int]] = defaultdict(set)
        category_counts: Dict[str, int] = defaultdict(int)

        for cand in candidates:
            stats.total_input += 1

            # --- Gate 1: Schema, boilerplate, repetition loop, CoT consistency ---
            combined_text = f"{cand.instruction}\n{cand.thought_trace}\n{cand.response_json}"
            if any(pat in combined_text for pat in AI_BOILERPLATE_PATTERNS):
                stats.rejected_gate1_format_or_loop += 1
                continue

            if has_ngram_repetition_loop(cand.thought_trace) or has_ngram_repetition_loop(
                cand.response_json
            ):
                stats.rejected_gate1_format_or_loop += 1
                continue

            try:
                raw_obj = json.loads(cand.response_json)
                parsed_out = StructuredReviewOutput.model_validate(raw_obj)
            except (json.JSONDecodeError, ValidationError):
                stats.rejected_gate1_format_or_loop += 1
                continue

            if not _check_thought_conclusion_consistency(
                cand.thought_trace, parsed_out.review_status
            ):
                stats.rejected_gate1_format_or_loop += 1
                continue

            # --- Gate 2: MinHash + Jaccard near-duplicate dedup & category quota ---
            dedup_surface = f"{cand.category}|{cand.instruction}|{parsed_out.review_status}|{parsed_out.reasoning}"
            sh = char_shingles(dedup_surface, k=3)
            sig = minhash_signature(sh, num_perm=self.num_perm)

            candidate_ids: set[int] = set()
            for key in _lsh_band_keys(sig, self.lsh_bands):
                candidate_ids.update(lsh_buckets.get(key, ()))
            is_dup = any(
                jaccard_similarity(sh, kept_shingles[idx]) >= self.dedup_jaccard_threshold
                for idx in candidate_ids
            )
            if is_dup:
                stats.rejected_gate2_near_duplicate += 1
                continue

            if (
                self.max_per_category is not None
                and category_counts[cand.category] >= self.max_per_category
            ):
                stats.rejected_gate2_quota_overflow += 1
                continue

            # --- Gate 3: Source evidence grounding & cross-judge threshold ---
            if not _verify_evidence_grounding(cand, parsed_out):
                stats.rejected_gate3_ungrounded_or_judge += 1
                continue

            if cand.judge_score is not None and cand.judge_score < self.min_judge_score:
                stats.rejected_gate3_ungrounded_or_judge += 1
                continue

            kept.append(cand)
            sample_idx = len(kept_shingles)
            kept_shingles.append(sh)
            for key in _lsh_band_keys(sig, self.lsh_bands):
                lsh_buckets[key].add(sample_idx)
            category_counts[cand.category] += 1

        stats.retained_total = len(kept)
        stats.category_distribution = dict(category_counts)
        return kept, stats


def split_by_entity_group(
    samples: Sequence[SyntheticCandidate],
    train_ratio: float = 0.75,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, List[SyntheticCandidate]]:
    """
    Gate 4: Group samples strictly by `entity_id` (document/contract ID) before splitting.
    Prevents segments from the same contract leaking across train and test sets.
    """
    if not (0.0 < train_ratio < 1.0) or not (0.0 <= val_ratio < 1.0) or (train_ratio + val_ratio >= 1.0):
        raise ValueError("train_ratio and val_ratio must satisfy 0 < train + val < 1")

    groups: Dict[str, List[SyntheticCandidate]] = defaultdict(list)
    for item in samples:
        groups[item.entity_id].append(item)

    sorted_entities = sorted(
        groups.keys(),
        key=lambda eid: hashlib.sha256(f"{seed}:{eid}".encode("utf-8")).hexdigest(),
    )

    n_entities = len(sorted_entities)
    if n_entities < 3:
        raise ValueError("Need at least 3 distinct entity_ids to guarantee disjoint train/val/test splits")

    n_train = max(1, int(round(n_entities * train_ratio)))
    n_val = max(1, int(round(n_entities * val_ratio)))
    if n_train + n_val >= n_entities:
        n_train = max(1, n_entities - 2)
        n_val = 1

    train_eids = set(sorted_entities[:n_train])
    val_eids = set(sorted_entities[n_train : n_train + n_val])
    test_eids = set(sorted_entities[n_train + n_val :])

    splits: Dict[str, List[SyntheticCandidate]] = {"train": [], "val": [], "test": []}
    for eid in sorted_entities:
        bucket = "train" if eid in train_eids else ("val" if eid in val_eids else "test")
        splits[bucket].extend(groups[eid])
    return splits


def verify_zero_entity_leakage(splits: Dict[str, Sequence[SyntheticCandidate]]) -> bool:
    """Assert pairwise disjoint `entity_id` sets across train, val, and test splits."""
    train_e = {s.entity_id for s in splits.get("train", [])}
    val_e = {s.entity_id for s in splits.get("val", [])}
    test_e = {s.entity_id for s in splits.get("test", [])}
    return not (train_e & val_e) and not (train_e & test_e) and not (val_e & test_e)
