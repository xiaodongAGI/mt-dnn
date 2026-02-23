"""JSONL dataset reader for chat-style SFT."""

import json
from typing import Dict, List

from torch.utils.data import Dataset

from src.data.chat_template import ChatRenderer
from src.data.schema import normalize_messages


class SFTJsonlDataset(Dataset):
    def __init__(
        self,
        path: str,
        renderer: ChatRenderer,
        max_length: int,
        chat_field: str = "messages",
        response_field: str = "response",
    ):
        self.path = path
        self.renderer = renderer
        self.max_length = max_length
        self.chat_field = chat_field
        self.response_field = response_field
        self.records = self._load_jsonl(path)

    def _load_jsonl(self, path: str) -> List[Dict]:
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
        if not records:
            raise ValueError(f"No records loaded from {path}")
        return records

    def _extract_messages(self, record: Dict) -> List[Dict[str, str]]:
        if self.chat_field in record:
            return normalize_messages(record[self.chat_field])
        if "prompt" in record:
            return [{"role": "user", "content": str(record["prompt"])}]
        raise ValueError(
            f"Record missing '{self.chat_field}' and fallback 'prompt' fields: {record}"
        )

    def _extract_response(self, record: Dict) -> str:
        if self.response_field in record:
            return str(record[self.response_field])
        if "completion" in record:
            return str(record["completion"])
        raise ValueError(
            f"Record missing '{self.response_field}' and fallback 'completion' fields"
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        record = self.records[idx]
        uid = str(record.get("uid", idx))
        messages = self._extract_messages(record)
        response = self._extract_response(record)
        encoded = self.renderer.render(
            messages=messages,
            completion=response,
            max_length=self.max_length,
        )

        return {
            "uid": uid,
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": encoded["labels"],
        }
