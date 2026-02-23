"""Placeholder for encoder-decoder backbones."""

from src.models.base import Backbone


class EncoderDecoderBackbone(Backbone):
    def __init__(self, *args, **kwargs):
        super().__init__()
        raise NotImplementedError(
            "EncoderDecoderBackbone is not implemented in v1 scaffold"
        )
