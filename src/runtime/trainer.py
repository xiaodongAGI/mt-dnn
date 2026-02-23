"""Minimal trainer for decoder-only SFT."""

import os
from contextlib import nullcontext

import torch

from src.config.schema import OptimConfig, RuntimeConfig


class SFTTrainer:
    def __init__(
        self,
        model,
        objective,
        optim_cfg: OptimConfig,
        runtime_cfg: RuntimeConfig,
    ):
        self.model = model
        self.objective = objective
        self.optim_cfg = optim_cfg
        self.runtime_cfg = runtime_cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.optim_cfg.lr,
            betas=self.optim_cfg.betas,
            eps=self.optim_cfg.eps,
            weight_decay=self.optim_cfg.weight_decay,
        )

        os.makedirs(self.runtime_cfg.output_dir, exist_ok=True)

    def _autocast_context(self):
        use_bf16 = self.runtime_cfg.bf16 and self.device.type == "cuda"
        if use_bf16:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _move_to_device(self, batch):
        return {
            "input_ids": batch["input_ids"].to(self.device),
            "attention_mask": batch["attention_mask"].to(self.device),
            "labels": batch["labels"].to(self.device),
        }

    def _save_checkpoint(self, global_step: int):
        ckpt_dir = os.path.join(self.runtime_cfg.output_dir, f"step_{global_step}")
        os.makedirs(ckpt_dir, exist_ok=True)
        model_obj = self.model.model if hasattr(self.model, "model") else self.model
        model_obj.save_pretrained(ckpt_dir)

    def fit(self, train_loader):
        self.model.train()
        global_step = 0

        for epoch in range(self.runtime_cfg.num_epochs):
            running_loss = 0.0
            for step, raw_batch in enumerate(train_loader):
                batch = self._move_to_device(raw_batch)

                with self._autocast_context():
                    output = self.model.forward_train(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                    )
                    loss = self.objective.compute(output, batch)
                    loss = loss / self.runtime_cfg.grad_accum_steps

                loss.backward()
                running_loss += loss.item()

                if (step + 1) % self.runtime_cfg.grad_accum_steps == 0:
                    if self.optim_cfg.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.optim_cfg.max_grad_norm,
                        )
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    if global_step % self.runtime_cfg.log_every == 0:
                        avg_loss = running_loss / float(self.runtime_cfg.log_every)
                        print(
                            f"epoch={epoch} step={global_step} "
                            f"loss={avg_loss:.4f}"
                        )
                        running_loss = 0.0

                    if (
                        self.runtime_cfg.save_every > 0
                        and global_step % self.runtime_cfg.save_every == 0
                    ):
                        self._save_checkpoint(global_step)

        self._save_checkpoint(global_step)
