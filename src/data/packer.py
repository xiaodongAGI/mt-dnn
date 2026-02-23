"""Sequence packing helpers.

This module provides a minimal greedy packer for decoder-only SFT. It is optional
in v1 and can be introduced into the dataloader once sample-level metrics are in place.
"""

from typing import Dict, List


def greedy_pack(
    samples: List[Dict[str, List[int]]],
    max_length: int,
    pad_token_id: int,
    ignore_index: int = -100,
) -> List[Dict[str, List[int]]]:
    packed = []
    current = {
        "input_ids": [],
        "labels": [],
        "attention_mask": [],
    }

    for sample in samples:
        seq_len = len(sample["input_ids"])
        cur_len = len(current["input_ids"])

        if seq_len > max_length:
            truncated = {
                "input_ids": sample["input_ids"][:max_length],
                "labels": sample["labels"][:max_length],
                "attention_mask": sample["attention_mask"][:max_length],
            }
            packed.append(truncated)
            continue

        if cur_len + seq_len > max_length and cur_len > 0:
            pad_len = max_length - cur_len
            if pad_len > 0:
                current["input_ids"].extend([pad_token_id] * pad_len)
                current["labels"].extend([ignore_index] * pad_len)
                current["attention_mask"].extend([0] * pad_len)
            packed.append(current)
            current = {
                "input_ids": [],
                "labels": [],
                "attention_mask": [],
            }

        current["input_ids"].extend(sample["input_ids"])
        current["labels"].extend(sample["labels"])
        current["attention_mask"].extend(sample["attention_mask"])

    if len(current["input_ids"]) > 0:
        pad_len = max_length - len(current["input_ids"])
        if pad_len > 0:
            current["input_ids"].extend([pad_token_id] * pad_len)
            current["labels"].extend([ignore_index] * pad_len)
            current["attention_mask"].extend([0] * pad_len)
        packed.append(current)

    return packed
