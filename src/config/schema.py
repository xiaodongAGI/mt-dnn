"""Typed configuration schema for the v1 SFT runtime."""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple


class BackboneType(str, Enum):
    ENCODER = "encoder"
    ENCODER_DECODER = "encoder_decoder"
    DECODER_ONLY = "decoder_only"


@dataclass
class ModelConfig:
    backbone_type: str = BackboneType.DECODER_ONLY.value
    model_name_or_path: str = "Qwen/Qwen2.5-0.5B-Instruct"
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = True
    gradient_checkpointing: bool = True
    attention_implementation: Optional[str] = None


@dataclass
class DataConfig:
    train_jsonl: str = "data/sft/train.jsonl"
    eval_jsonl: Optional[str] = None
    max_length: int = 4096
    pack_sequences: bool = False
    chat_field: str = "messages"
    response_field: str = "response"


@dataclass
class ObjectiveConfig:
    name: str = "causal_lm"
    ignore_index: int = -100


@dataclass
class AdapterConfig:
    method: str = "none"
    r: int = 64
    alpha: int = 128
    dropout: float = 0.05
    target_modules: List[str] = field(default_factory=list)


@dataclass
class OptimConfig:
    lr: float = 2e-4
    weight_decay: float = 0.0
    betas: Tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    max_grad_norm: float = 1.0


@dataclass
class RuntimeConfig:
    per_device_batch_size: int = 1
    grad_accum_steps: int = 16
    num_epochs: int = 1
    num_workers: int = 2
    log_every: int = 10
    save_every: int = 1000
    output_dir: str = "outputs/sft"
    bf16: bool = True
    seed: int = 42


@dataclass
class LegacyConfig:
    enabled: bool = False
    data_dir: Optional[str] = None
    task_def: Optional[str] = None
    train_datasets: Optional[str] = None
    test_datasets: Optional[str] = None
    init_checkpoint: Optional[str] = None
    output_dir: Optional[str] = None
    batch_size: Optional[int] = None
    epochs: Optional[int] = None
    learning_rate: Optional[float] = None
    optimizer: Optional[str] = None
    encoder_type: Optional[int] = None
    tokenizer: Optional[str] = None
    transformer_cache: Optional[str] = None
    extra_args: List[str] = field(default_factory=list)


@dataclass
class RecipeConfig:
    name: str
    model: ModelConfig
    data: DataConfig
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    legacy: LegacyConfig = field(default_factory=LegacyConfig)
