"""Adapter application utilities."""

from src.config.schema import AdapterConfig


def apply_adapter(model, adapter_cfg: AdapterConfig):
    method = adapter_cfg.method.lower()
    if method == "none":
        return model

    if method != "lora":
        raise NotImplementedError(f"Unsupported adapter method: {adapter_cfg.method}")

    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "PEFT is required for LoRA. Install with: pip install peft"
        ) from exc

    lora_cfg = LoraConfig(
        r=adapter_cfg.r,
        lora_alpha=adapter_cfg.alpha,
        lora_dropout=adapter_cfg.dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=adapter_cfg.target_modules or None,
    )
    model.model = get_peft_model(model.model, lora_cfg)
    model.model.print_trainable_parameters()
    return model
