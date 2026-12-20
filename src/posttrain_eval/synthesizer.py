"""Grounded Evol-Instruct synthetic data generator with concurrency & RPM rate-limit control."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Awaitable, Dict, List, Optional

from posttrain_eval.schema import DifficultyLevel, SyntheticCandidate

logger = logging.getLogger(__name__)

EVOLUTION_OPERATORS: Dict[DifficultyLevel, str] = {
    "easy": "单跳直查：围绕单一明确条款构造标准审查核对问题，前提条件完整清晰。",
    "medium": "多条件与例外但书：引入金额阈值边界（以上/以下）及除外条款交叉核验。",
    "hard": "跨条款冲突或证据缺失边界：构造字面高度相似但主体不符的干扰上下文，或缺失核心前置证明的拒答样本。",
}

SYNTHESIS_SYSTEM_PROMPT = """你是一名严谨的垂直领域后训练数据合成专家。
请严格锚定给定的【规则标准】与【原文证据片段】逆向构造高区分度训练样本，严禁脱离给定原文脑补外部条款。
必须返回严格合法的 JSON 对象，包含以下字段：
- instruction: 业务审查指令或问题
- thought_trace: 先逐项比对规则要件与原文证据的分步推理链（不带标签）
- response_obj: 符合 StructuredReviewOutput 契约的 JSON 对象（review_status, risk_level, evidence_quotes, reasoning, rectification_advice）
"""


@dataclass
class SeedAnchor:
    """Domain source anchor ensuring grounded synthesis rather than ungrounded hallucination."""

    entity_id: str
    category: str
    doc_name: str
    page_no: int
    rule_standard: str
    evidence_context: str


class AsyncRPMLimiter:
    """Lightweight sliding-interval limiter preventing 429 Too Many Requests during batch synthesis."""

    def __init__(self, max_rpm: int = 60) -> None:
        self.min_interval = 60.0 / max(1, max_rpm)
        self._lock = asyncio.Lock()
        self._last_ts = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait_sec = self.min_interval - (now - self._last_ts)
            if wait_sec > 0:
                await asyncio.sleep(wait_sec)
            self._last_ts = time.monotonic()


def build_synthesis_user_prompt(
    seed: SeedAnchor,
    difficulty: DifficultyLevel,
    is_boundary_negative: bool,
) -> str:
    boundary_hint = (
        "【缺失证据拒答边界要求】：请构造原文缺失核心审查要素或非目标文档片段的边界场景，"
        "标准结论必须严格为‘证据不足拒答’，risk_level 为‘无现行依据’，且 evidence_quotes 必须为空数组 []，严禁强行凑引文。"
        if is_boundary_negative
        else "【有据审查核验要求】：请依据规则完备度客观判定为‘复核通过’、‘复核需补充’或‘复核不通过’，"
        "所有引用必须逐字出自给定原文片段并标注准确文件名与页码。"
    )
    return (
        f"考点分类：{seed.category}\n"
        f"难度算子（{difficulty}）：{EVOLUTION_OPERATORS[difficulty]}\n"
        f"{boundary_hint}\n"
        f"【规则标准】：{seed.rule_standard}\n"
        f"【原文证据片段（文件：{seed.doc_name}，第 {seed.page_no} 页）】：\n{seed.evidence_context}\n"
    )


async def synthesize_batch(
    seeds: List[SeedAnchor],
    output_jsonl: Path,
    completion_fn: Optional[Callable[[str, str], Awaitable[Dict[str, Any]]]] = None,
    plan: Optional[List[tuple[DifficultyLevel, bool]]] = None,
    max_concurrency: int = 8,
    max_rpm: int = 60,
    max_retries: int = 3,
) -> List[SyntheticCandidate]:
    """
    Generate grounded synthetic candidates with checkpoint resume and exponential backoff.
    If `completion_fn` is None, builds an AsyncOpenAI client from environment variables.
    """
    existing_ids: set[str] = set()
    results: List[SyntheticCandidate] = []
    if output_jsonl.exists():
        for line in output_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing_ids.add(obj["sample_id"])
                results.append(SyntheticCandidate.model_validate(obj))

    if completion_fn is None:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.getenv("LLM_API_KEY", ""),
        )
        model_name = os.getenv("TEACHER_MODEL_NAME", "deepseek-reasoner")

        async def _default_call(sys_prompt: str, usr_prompt: str) -> Dict[str, Any]:
            resp = await client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": usr_prompt},
                ],
                temperature=0.4,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content or "{}"
            return json.loads(content)

        completion_fn = _default_call

    sem = asyncio.Semaphore(max_concurrency)
    limiter = AsyncRPMLimiter(max_rpm=max_rpm)
    write_lock = asyncio.Lock()
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    tasks = []
    active_plan: List[tuple[DifficultyLevel, bool]] = plan or [
        ("easy", False),
        ("medium", False),
        ("hard", False),
        ("hard", True),
    ]

    for idx, seed in enumerate(seeds):
        for diff, is_neg in active_plan:
            sample_id = f"syn_{seed.entity_id}_{diff}_{'neg' if is_neg else 'pos'}_{idx}"
            if sample_id in existing_ids:
                continue
            tasks.append((sample_id, seed, diff, is_neg))

    async def _worker(
        sample_id: str,
        seed: SeedAnchor,
        diff: DifficultyLevel,
        is_neg: bool,
    ) -> Optional[SyntheticCandidate]:
        user_prompt = build_synthesis_user_prompt(seed, diff, is_neg)
        async with sem:
            for attempt in range(max_retries):
                try:
                    await limiter.acquire()
                    payload = await completion_fn(SYNTHESIS_SYSTEM_PROMPT, user_prompt)
                    cand = SyntheticCandidate(
                        sample_id=sample_id,
                        entity_id=seed.entity_id,
                        category=seed.category,
                        difficulty=diff,
                        is_boundary_negative=is_neg,
                        source_doc_name=seed.doc_name,
                        source_page_no=seed.page_no,
                        rule_standard=seed.rule_standard,
                        evidence_context=seed.evidence_context,
                        instruction=str(payload["instruction"]),
                        thought_trace=str(payload.get("thought_trace", "")),
                        response_json=json.dumps(payload["response_obj"], ensure_ascii=False),
                    )
                    async with write_lock:
                        with output_jsonl.open("a", encoding="utf-8") as fh:
                            fh.write(cand.model_dump_json() + "\n")
                    return cand
                except Exception as exc:
                    if attempt == max_retries - 1:
                        err_record = {
                            "sample_id": sample_id,
                            "entity_id": seed.entity_id,
                            "attempts": max_retries,
                            "error_type": type(exc).__name__,
                            "error_msg": str(exc)[:200],
                        }
                        logger.warning(
                            "Synthesis failed for %s after %d attempts (%s: %s)",
                            sample_id,
                            max_retries,
                            type(exc).__name__,
                            str(exc)[:120],
                        )
                        failures_path = output_jsonl.with_suffix(".failures.jsonl")
                        async with write_lock:
                            with failures_path.open("a", encoding="utf-8") as err_fh:
                                err_fh.write(json.dumps(err_record, ensure_ascii=False) + "\n")
                        return None
                    await asyncio.sleep(0.5 * (2**attempt))
        return None

    generated = await asyncio.gather(*(_worker(*t) for t in tasks))
    for item in generated:
        if item is not None:
            results.append(item)
    return results
