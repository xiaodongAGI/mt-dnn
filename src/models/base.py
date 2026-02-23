"""Base model interfaces for the v1 training runtime."""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class ForwardOutput:
    loss: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None


class Backbone(nn.Module):
    """Unified backbone interface independent of architecture family."""

    def forward_train(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> ForwardOutput:
        raise NotImplementedError

    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **generate_kwargs,
    ) -> torch.Tensor:
        raise NotImplementedError
