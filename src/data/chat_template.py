"""Chat rendering utilities for decoder-only SFT."""

from typing import Dict, List

from src.data.masking import build_completion_only_labels


class ChatRenderer:
    def __init__(self, tokenizer, ignore_index: int = -100):
        self.tokenizer = tokenizer
        self.ignore_index = ignore_index

    def _fallback_prompt(self, messages: List[Dict[str, str]]) -> str:
        chunks = []
        for msg in messages:
            role = msg.get("role", "user").strip().upper()
            content = msg.get("content", "")
            chunks.append(f"{role}: {content}")
        chunks.append("ASSISTANT:")
        return "\n".join(chunks)

    def _render_prompt_text(self, messages: List[Dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return self._fallback_prompt(messages)

    def _render_full_text(
        self,
        messages: List[Dict[str, str]],
        completion: str,
    ) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            full_messages = list(messages) + [{"role": "assistant", "content": completion}]
            return self.tokenizer.apply_chat_template(
                full_messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        return f"{self._fallback_prompt(messages)} {completion}".strip()

    def render(
        self,
        messages: List[Dict[str, str]],
        completion: str,
        max_length: int,
    ) -> Dict[str, List[int]]:
        prompt_text = self._render_prompt_text(messages)
        full_text = self._render_full_text(messages, completion)

        prompt_ids = self.tokenizer(
            prompt_text,
            add_special_tokens=False,
        )["input_ids"]
        input_ids = self.tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
        )["input_ids"]

        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_id is not None and (len(input_ids) == 0 or input_ids[-1] != eos_id):
            if len(input_ids) < max_length:
                input_ids.append(eos_id)

        prompt_len = min(len(prompt_ids), len(input_ids))
        labels = build_completion_only_labels(
            input_ids=input_ids,
            prompt_length=prompt_len,
            ignore_index=self.ignore_index,
        )
        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "prompt_len": prompt_len,
        }
