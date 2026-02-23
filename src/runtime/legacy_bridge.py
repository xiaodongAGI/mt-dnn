"""Bridge for running legacy MT-DNN training through the new recipe system."""

import os
import shlex
import subprocess
import sys
from typing import List

from src.config.schema import LegacyConfig


def _append_arg(cmd: List[str], flag: str, value):
    if value is None:
        return
    cmd.extend([flag, str(value)])


def run_legacy_train(legacy_cfg: LegacyConfig):
    if not legacy_cfg.enabled:
        raise ValueError("legacy.enabled must be true to run legacy bridge")

    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)
    )
    legacy_root = os.path.join(repo_root, "legacy")
    train_py = os.path.join(legacy_root, "train.py")
    if not os.path.exists(train_py):
        raise FileNotFoundError(f"Cannot find legacy entrypoint: {train_py}")

    cmd = [sys.executable, train_py]
    _append_arg(cmd, "--data_dir", legacy_cfg.data_dir)
    _append_arg(cmd, "--task_def", legacy_cfg.task_def)
    _append_arg(cmd, "--train_datasets", legacy_cfg.train_datasets)
    _append_arg(cmd, "--test_datasets", legacy_cfg.test_datasets)
    _append_arg(cmd, "--init_checkpoint", legacy_cfg.init_checkpoint)
    _append_arg(cmd, "--output_dir", legacy_cfg.output_dir)
    _append_arg(cmd, "--batch_size", legacy_cfg.batch_size)
    _append_arg(cmd, "--epochs", legacy_cfg.epochs)
    _append_arg(cmd, "--learning_rate", legacy_cfg.learning_rate)
    _append_arg(cmd, "--optimizer", legacy_cfg.optimizer)
    _append_arg(cmd, "--encoder_type", legacy_cfg.encoder_type)
    _append_arg(cmd, "--tokenizer", legacy_cfg.tokenizer)
    _append_arg(cmd, "--transformer_cache", legacy_cfg.transformer_cache)

    if legacy_cfg.extra_args:
        cmd.extend(legacy_cfg.extra_args)

    print(f"Running legacy MT-DNN command:\n{shlex.join(cmd)}")
    subprocess.run(cmd, cwd=legacy_root, check=True)
