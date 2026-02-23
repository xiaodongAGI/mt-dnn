"""Recipe loader utilities."""

from typing import Any, Dict, Tuple

import yaml

from src.config.schema import (
    AdapterConfig,
    DataConfig,
    LegacyConfig,
    ModelConfig,
    ObjectiveConfig,
    OptimConfig,
    RecipeConfig,
    RuntimeConfig,
)


def _as_dict(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Expected a dict section, got: {type(value)}")
    return value


def _parse_betas(raw: Any) -> Tuple[float, float]:
    if raw is None:
        return (0.9, 0.95)
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return (float(raw[0]), float(raw[1]))
    raise ValueError("optim.betas must be a list/tuple with two values")


def load_recipe(path: str) -> RecipeConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError("Recipe must be a YAML mapping")

    model_raw = _as_dict(raw.get("model"))
    data_raw = _as_dict(raw.get("data"))
    objective_raw = _as_dict(raw.get("objective"))
    adapter_raw = _as_dict(raw.get("adapter"))
    optim_raw = _as_dict(raw.get("optim"))
    runtime_raw = _as_dict(raw.get("runtime"))
    legacy_raw = _as_dict(raw.get("legacy"))

    model = ModelConfig(**model_raw)
    data = DataConfig(**data_raw)
    objective = ObjectiveConfig(**objective_raw)
    adapter = AdapterConfig(**adapter_raw)

    if "betas" in optim_raw:
        optim_raw = dict(optim_raw)
        optim_raw["betas"] = _parse_betas(optim_raw["betas"])
    optim = OptimConfig(**optim_raw)

    runtime = RuntimeConfig(**runtime_raw)
    legacy = LegacyConfig(**legacy_raw)

    name = raw.get("name", "unnamed_recipe")
    return RecipeConfig(
        name=name,
        model=model,
        data=data,
        objective=objective,
        adapter=adapter,
        optim=optim,
        runtime=runtime,
        legacy=legacy,
    )
