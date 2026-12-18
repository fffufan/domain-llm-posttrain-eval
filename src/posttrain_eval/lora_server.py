"""Multi-LoRA dynamic adapter FastAPI inference server (non-blocking worker offload)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Dict, List, Optional, Union

logger = logging.getLogger(__name__)


def create_lora_app() -> "FastAPI":
    """
    Build a FastAPI service supporting hot-switching across named LoRA adapters
    without duplicating base model weights, mutating `base_model` in-place, or
    blocking the asyncio event loop during synchronous GPU `model.generate()`.
    """
    import torch
    from fastapi import FastAPI, HTTPException
    from peft import PeftModel
    from pydantic import BaseModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_model_path = os.getenv("BASE_MODEL_PATH", "Qwen/Qwen3-8B")
    lora_registry_raw = os.getenv("LORA_ADAPTER_MAP", "{}")
    lora_mapping: Dict[str, str] = json.loads(lora_registry_raw)
    default_lora = os.getenv("DEFAULT_LORA_PATH", "")
    if default_lora and "default" not in lora_mapping:
        lora_mapping["default"] = default_lora

    app = FastAPI(title="Dynamic Multi-LoRA Post-Training Eval Server", version="0.2.1")
    adapter_lock = asyncio.Lock()
    loaded_adapters: set[str] = set()
    state: Dict[str, object] = {"model": None, "tokenizer": None}

    class ChatMessage(BaseModel):
        role: str
        content: Union[str, List[Dict[str, Optional[str]]]]

    class GenerateRequest(BaseModel):
        messages: List[ChatMessage]
        adapter_name: Optional[str] = "default"
        max_new_tokens: int = 1024
        temperature: float = 0.1
        top_p: float = 0.9

    @app.on_event("startup")
    async def _startup() -> None:
        logger.info("Loading base model from %s ...", base_model_path)
        tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        if lora_mapping:
            first_name, first_path = next(iter(lora_mapping.items()))
            peft_model = PeftModel.from_pretrained(model, first_path, adapter_name=first_name)
            loaded_adapters.add(first_name)
            for name, path in list(lora_mapping.items())[1:]:
                peft_model.load_adapter(path, adapter_name=name)
                loaded_adapters.add(name)
            peft_model.eval()
            state["model"] = peft_model
        else:
            model.eval()
            state["model"] = model
        state["tokenizer"] = tokenizer

    @app.get("/health")
    async def health() -> Dict[str, object]:
        return {
            "status": "ready" if state["model"] is not None else "initializing",
            "loaded_adapters": sorted(loaded_adapters),
        }

    def _select_and_run_sync(
        model: object,
        tokenizer: object,
        req: GenerateRequest,
    ) -> Dict[str, object]:
        if isinstance(model, PeftModel):
            if req.adapter_name and req.adapter_name != "base":
                model.set_adapter(req.adapter_name)
                return _run_forward(model, tokenizer, req, req.adapter_name)
            with model.disable_adapter():
                return _run_forward(model, tokenizer, req, "base_disabled_adapter")
        return _run_forward(model, tokenizer, req, "base")

    @app.post("/v1/generate")
    async def generate(req: GenerateRequest) -> Dict[str, object]:
        model = state["model"]
        tokenizer = state["tokenizer"]
        if model is None or tokenizer is None:
            raise HTTPException(status_code=503, detail="Model is not initialized")

        if (
            isinstance(model, PeftModel)
            and req.adapter_name
            and req.adapter_name != "base"
            and req.adapter_name not in loaded_adapters
        ):
            raise HTTPException(
                status_code=404,
                detail=f"Unknown LoRA adapter: {req.adapter_name}",
            )

        # Serialize adapter state mutation + offload blocking CUDA forward pass to worker thread
        async with adapter_lock:
            return await asyncio.to_thread(_select_and_run_sync, model, tokenizer, req)

    def _run_forward(model: object, tokenizer: object, req: GenerateRequest, tag: str) -> Dict[str, object]:
        import torch

        msgs = [m.model_dump() for m in req.messages]
        prompt_text = tokenizer.apply_chat_template(  # type: ignore[attr-defined]
            msgs, tokenize=False, add_generation_prompt=True
        )
        device = next(model.parameters()).device  # type: ignore[attr-defined]
        inputs = tokenizer([prompt_text], return_tensors="pt").to(device)  # type: ignore[operator]
        do_sample = req.temperature > 1e-4
        with torch.no_grad():
            out_ids = model.generate(  # type: ignore[attr-defined]
                **inputs,
                max_new_tokens=req.max_new_tokens,
                do_sample=do_sample,
                temperature=req.temperature if do_sample else None,
                top_p=req.top_p if do_sample else None,
            )
        trimmed = [o[len(i) :] for i, o in zip(inputs.input_ids, out_ids)]
        text = tokenizer.batch_decode(trimmed, skip_special_tokens=True)[0]  # type: ignore[attr-defined]
        return {"response": text, "active_adapter": tag}

    return app
