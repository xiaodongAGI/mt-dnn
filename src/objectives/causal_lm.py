"""Causal language modeling objective."""

from src.models.base import ForwardOutput


class CausalLMObjective:
    def __init__(self, ignore_index: int = -100):
        self.ignore_index = ignore_index

    def compute(self, output: ForwardOutput, batch):
        if output.loss is None:
            raise RuntimeError("Model did not return a loss for causal LM objective")
        return output.loss
