"""Mask builders for supervised fine-tuning."""

from typing import List


def build_completion_only_labels(
    input_ids: List[int],
    prompt_length: int,
    ignore_index: int = -100,
) -> List[int]:
    labels = list(input_ids)
    cutoff = max(0, min(prompt_length, len(labels)))
    for i in range(cutoff):
        labels[i] = ignore_index
    return labels
