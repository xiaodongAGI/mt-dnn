"""Backbone registry."""

from src.config.schema import BackboneType, ModelConfig
from src.models.decoder_only import DecoderOnlyBackbone


def build_backbone(model_cfg: ModelConfig):
    btype = model_cfg.backbone_type
    if btype == BackboneType.DECODER_ONLY.value:
        return DecoderOnlyBackbone(
            model_name_or_path=model_cfg.model_name_or_path,
            torch_dtype=model_cfg.torch_dtype,
            trust_remote_code=model_cfg.trust_remote_code,
            gradient_checkpointing=model_cfg.gradient_checkpointing,
            attention_implementation=model_cfg.attention_implementation,
        )

    raise NotImplementedError(
        f"Backbone type '{btype}' is not wired in the v1 scaffold yet"
    )
