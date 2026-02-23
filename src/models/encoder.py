"""Placeholder for encoder-style backbones."""

from src.models.base import Backbone


class EncoderBackbone(Backbone):
    def __init__(self, *args, **kwargs):
        super().__init__()
        raise NotImplementedError("EncoderBackbone is not implemented in v1 scaffold")
