"""Verifiable reward functions (RLVR) for GRPO post-training, compatible with ms-swift plugins."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import ValidationError

from posttrain_eval.schema import StructuredReviewOutput

THINK_JSON_PATTERN = re.compile(
    r"^\s*<think>\s*(?P<think>.+?)\s*</think>\s*(?P<json_body>\{.*\})\s*$",
    re.DOTALL,
)


def extract_json_after_think(text: str) -> Optional[str]:
    """
    Extract JSON payload strictly AFTER `</think>` (or standalone JSON object) to prevent
    reward hacking where the model mentions all candidate labels inside `<think>`.
    """
    match = THINK_JSON_PATTERN.match(text)
    if match:
        return match.group("json_body").strip()
    if "</think>" in text:
        tail = text.split("</think>", 1)[1].strip()
        if tail.startswith("{") and tail.endswith("}"):
            return tail
        return None
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    return None


def _normalize(s: str) -> str:
    return re.sub(r"\s+", "", s.strip().lower())


def tri_state_accuracy_reward(
    completions: Sequence[str],
    solution: Sequence[str],
    **kwargs: Any,
) -> List[float]:
    """
    Anti-hacking accuracy reward: requires a valid `StructuredReviewOutput` payload
    after `</think>` AND exact `review_status == solution`. Malformed partial JSON
    missing required fields earns 0.0 even if it guesses the status string.
    """
    rewards: List[float] = []
    for comp, sol in zip(completions, solution):
        json_str = extract_json_after_think(comp)
        if not json_str:
            rewards.append(0.0)
            continue
        try:
            parsed = StructuredReviewOutput.model_validate(json.loads(json_str))
            rewards.append(1.0 if parsed.review_status == str(sol).strip() else 0.0)
        except (json.JSONDecodeError, ValidationError):
            rewards.append(0.0)
    return rewards


def think_format_reward(completions: Sequence[str], **kwargs: Any) -> List[float]:
    """Reward strict `<think>non-empty reasoning</think>{parseable_json_dict}` structure."""
    rewards: List[float] = []
    for comp in completions:
        match = THINK_JSON_PATTERN.match(comp)
        if not match or comp.count("<think>") != 1 or comp.count("</think>") != 1:
            rewards.append(0.0)
            continue
        try:
            parsed_json = json.loads(match.group("json_body"))
            if not isinstance(parsed_json, dict):
                rewards.append(0.0)
                continue
        except json.JSONDecodeError:
            rewards.append(0.0)
            continue
        think_body = match.group("think").strip()
        rewards.append(0.2 if len(think_body) >= 12 else 0.05)
    return rewards


def schema_and_grounding_reward(
    completions: Sequence[str],
    source_context: Optional[Sequence[str]] = None,
    source_doc_name: Optional[Sequence[Optional[str]]] = None,
    source_page_no: Optional[Sequence[Optional[int]]] = None,
    **kwargs: Any,
) -> List[float]:
    """
    Verifiable structural + citation anti-hallucination reward:
      +0.3 for passing strict Pydantic `StructuredReviewOutput` validation.
      +0.3 if every cited quote exists verbatim in `source_context` AND matches
           `source_doc_name` / `source_page_no` metadata when provided
           (or empty quotes when `review_status == '证据不足拒答'`).
    """
    n = len(completions)
    contexts = list(source_context) if source_context is not None else [""] * n
    doc_names = list(source_doc_name) if source_doc_name is not None else [None] * n
    page_nos = list(source_page_no) if source_page_no is not None else [None] * n
    rewards: List[float] = []

    for comp, ctx, exp_doc, exp_page in zip(completions, contexts, doc_names, page_nos):
        json_str = extract_json_after_think(comp)
        if not json_str:
            rewards.append(0.0)
            continue
        try:
            parsed = StructuredReviewOutput.model_validate(json.loads(json_str))
        except (json.JSONDecodeError, ValidationError):
            rewards.append(0.0)
            continue

        score = 0.3
        if ctx:
            norm_ctx = _normalize(ctx)
            if parsed.review_status == "证据不足拒答":
                if len(parsed.evidence_quotes) == 0:
                    score += 0.3
            elif parsed.evidence_quotes:
                all_valid = True
                for q in parsed.evidence_quotes:
                    if len(_normalize(q.quote)) < 4 or _normalize(q.quote) not in norm_ctx:
                        all_valid = False
                        break
                    if exp_doc and _normalize(exp_doc) not in _normalize(q.doc_name) and _normalize(q.doc_name) not in _normalize(exp_doc):
                        all_valid = False
                        break
                    if exp_page is not None and q.page_no != exp_page:
                        all_valid = False
                        break
                if all_valid:
                    score += 0.3
        rewards.append(round(score, 4))
    return rewards


def compute_grpo_group_advantages(
    group_rewards: Sequence[float],
    eps: float = 1e-6,
) -> Tuple[List[float], bool]:
    """
    Compute group-relative normalized advantages: A_i = (r_i - mean(r)) / (std(r) + eps).
    Returns `(advantages, is_zero_variance)` to diagnose dead rollout groups.
    """
    n = len(group_rewards)
    if n == 0:
        return [], True
    mean_r = sum(group_rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in group_rewards) / n
    std_r = math.sqrt(var_r)
    if std_r < eps:
        return [0.0 for _ in group_rewards], True
    return [round((r - mean_r) / (std_r + eps), 6) for r in group_rewards], False


# Export registry compatible with ms-swift `--external_plugins`
reward_funcs: Dict[str, Any] = {
    "tri_state_acc": tri_state_accuracy_reward,
    "think_format": think_format_reward,
    "schema_grounding": schema_and_grounding_reward,
}

try:
    from swift.plugin import ORM, orms  # type: ignore

    class TriStateAccORM(ORM):
        def __call__(self, completions: List[str], solution: List[str], **kwargs: Any) -> List[float]:
            return tri_state_accuracy_reward(completions, solution, **kwargs)

    class SchemaGroundingORM(ORM):
        def __call__(self, completions: List[str], **kwargs: Any) -> List[float]:
            return schema_and_grounding_reward(completions, **kwargs)

    class ThinkFormatORM(ORM):
        def __call__(self, completions: List[str], **kwargs: Any) -> List[float]:
            return think_format_reward(completions, **kwargs)

    orms["tri_state_acc"] = TriStateAccORM
    orms["schema_grounding"] = SchemaGroundingORM
    orms["think_format"] = ThinkFormatORM
except ImportError:
    pass
