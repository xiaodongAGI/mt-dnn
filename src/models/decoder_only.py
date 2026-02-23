"""Decoder-only backbone wrapper (LLaMA, Qwen, Mistral families)."""

from typing import Optional

import torch
from transformers import AutoModelForCausalLM

from src.models.base import Backbone, ForwardOutput


def _resolve_dtype(dtype_name: str) -> Optional[torch.dtype]:
    name = (dtype_name or "").lower()
    if not name:
        return None
    if name == "float16" or name == "fp16":
        return torch.float16
    if name == "bfloat16" or name == "bf16":
        return torch.bfloat16
    if name == "float32" or name == "fp32":
        return torch.float32
    return None


class DecoderOnlyBackbone(Backbone):
    def __init__(
        self,
        model_name_or_path: str,
        torch_dtype: str = "bfloat16",
        trust_remote_code: bool = True,
        gradient_checkpointing: bool = True,
        attention_implementation: Optional[str] = None,
    ):
        super().__init__()
        model_kwargs = {
            "trust_remote_code": trust_remote_code,
        }

        resolved_dtype = _resolve_dtype(torch_dtype)
        if resolved_dtype is not None:
            model_kwargs["torch_dtype"] = resolved_dtype

        if attention_implementation:
            model_kwargs["attn_implementation"] = attention_implementation

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            **model_kwargs,
        )

        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

    def forward_train(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> ForwardOutput:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )
        return ForwardOutput(loss=outputs.loss, logits=outputs.logits)

    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **generate_kwargs,
    ) -> torch.Tensor:
        return self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generate_kwargs,
        )
