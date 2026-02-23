"""Objective routing."""

from src.config.schema import ObjectiveConfig
from src.objectives.causal_lm import CausalLMObjective


def build_objective(objective_cfg: ObjectiveConfig):
    name = objective_cfg.name.lower()
    if name == "causal_lm":
        return CausalLMObjective(ignore_index=objective_cfg.ignore_index)
    raise NotImplementedError(f"Unsupported objective: {objective_cfg.name}")
