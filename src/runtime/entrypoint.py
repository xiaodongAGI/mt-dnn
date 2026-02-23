"""Entry point for the v1 SFT scaffold.

Example:
    python -m src.runtime.entrypoint --recipe recipes/qwen2_7b_sft.yaml
"""

import argparse
import random

from src.runtime.legacy_bridge import run_legacy_train


def set_seed(seed: int):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Run v1 decoder-only SFT scaffold")
    parser.add_argument("--recipe", type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    from src.config.loader import load_recipe

    recipe = load_recipe(args.recipe)

    if recipe.legacy.enabled:
        run_legacy_train(recipe.legacy)
        return

    set_seed(recipe.runtime.seed)

    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from src.adapters import apply_adapter
    from src.data import ChatRenderer, DecoderOnlyCollator, SFTJsonlDataset
    from src.models import build_backbone
    from src.objectives import build_objective
    from src.runtime.trainer import SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(
        recipe.model.model_name_or_path,
        trust_remote_code=recipe.model.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    renderer = ChatRenderer(
        tokenizer=tokenizer,
        ignore_index=recipe.objective.ignore_index,
    )

    train_dataset = SFTJsonlDataset(
        path=recipe.data.train_jsonl,
        renderer=renderer,
        max_length=recipe.data.max_length,
        chat_field=recipe.data.chat_field,
        response_field=recipe.data.response_field,
    )

    collator = DecoderOnlyCollator(
        pad_token_id=tokenizer.pad_token_id,
        ignore_index=recipe.objective.ignore_index,
        pad_to_multiple_of=8,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=recipe.runtime.per_device_batch_size,
        shuffle=True,
        num_workers=recipe.runtime.num_workers,
        collate_fn=collator,
    )

    if recipe.data.pack_sequences:
        print("pack_sequences=true is declared; runtime currently uses unpacked batches in v1")

    model = build_backbone(recipe.model)
    model = apply_adapter(model, recipe.adapter)
    objective = build_objective(recipe.objective)

    trainer = SFTTrainer(
        model=model,
        objective=objective,
        optim_cfg=recipe.optim,
        runtime_cfg=recipe.runtime,
    )
    trainer.fit(train_loader)


if __name__ == "__main__":
    main()
