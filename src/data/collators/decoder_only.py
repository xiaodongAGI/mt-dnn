"""Collator for decoder-only SFT batches."""

from typing import Dict, List

import torch


class DecoderOnlyCollator:
    def __init__(
        self,
        pad_token_id: int,
        ignore_index: int = -100,
        pad_to_multiple_of: int = 1,
    ):
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index
        self.pad_to_multiple_of = max(1, int(pad_to_multiple_of))

    def _target_length(self, lengths: List[int]) -> int:
        max_len = max(lengths)
        remainder = max_len % self.pad_to_multiple_of
        if remainder == 0:
            return max_len
        return max_len + (self.pad_to_multiple_of - remainder)

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        lengths = [len(sample["input_ids"]) for sample in batch]
        target_len = self._target_length(lengths)

        input_ids = []
        attention_mask = []
        labels = []
        uids = []

        for sample in batch:
            seq_len = len(sample["input_ids"])
            pad_len = target_len - seq_len

            input_ids.append(sample["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(sample["attention_mask"] + [0] * pad_len)
            labels.append(sample["labels"] + [self.ignore_index] * pad_len)
            uids.append(sample["uid"])

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "uids": uids,
        }
