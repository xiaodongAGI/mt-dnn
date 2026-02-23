# MT-DNN SFT Redesign v1 (High-Level + Code Skeleton)

## Goals
- Make decoder-only SFT (LLaMA/Qwen) first-class.
- Keep legacy MT-DNN training path intact during migration.
- Separate runtime, model, data, objective, and adaptation concerns.
- Keep all old MT-DNN code under `legacy/` as a compatibility layer.

## New layout
- `legacy`: original MT-DNN codebase (train/prepro/tasks/model stack)
- `src/runtime`: trainer + entrypoint wiring
- `src/models`: backbone abstraction and registry
- `src/data`: schema, chat rendering, masking, dataset, collator, packing util
- `src/objectives`: objective routing (starts with causal LM)
- `src/adapters`: LoRA application
- `src/config`: typed recipe schema + YAML loader
- `recipes`: runnable experiment recipes

## What is executable in v1
- Decoder-only SFT with completion-only masking (`-100` prompt mask)
- Recipe-driven launch for Qwen/LLaMA style checkpoints
- Optional LoRA injection through PEFT

## Current intentional limits
- `pack_sequences: true` is declared in recipes, but runtime still trains unpacked batches.
- Encoder and encoder-decoder routes are scaffolded but not wired.
- Legacy multitask objectives remain in old MT-DNN pipeline (`train.py`).

## Run
```bash
python -m src.runtime.entrypoint --recipe recipes/qwen2_7b_sft.yaml
```

## Legacy MT-DNN compatibility
Use the bridge recipe to run the original pipeline without losing features:

```bash
python -m src.runtime.entrypoint --recipe recipes/multitask_legacy.yaml
```

This dispatches to `legacy/train.py` and preserves existing MT-DNN capabilities
(multi-task heads, losses, SMART/adv options, and task-def behavior).

## Expected JSONL format
Each line should include either:

```json
{"uid":"1","messages":[{"role":"system","content":"..."},{"role":"user","content":"..."}],"response":"assistant answer"}
```

or fallback fields:

```json
{"uid":"1","prompt":"...","completion":"..."}
```

## Migration strategy
1. Run decoder-only SFT from `src/` for new LLM work.
2. Keep `train.py` for existing MT-DNN workloads.
3. Port MT tasks into `src/objectives` and `src/models` incrementally.
