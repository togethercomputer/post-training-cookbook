# Post Training Cookbook

Training recipes for Together Post Training.

## Documentation

See the [Together Post Training documentation](https://docs.together.ai/docs/post-training) for quickstarts, concepts, the SDK reference, and deployment guides.

## Install

```bash
uv sync --locked
```

Set environment variables:

```bash
export TOGETHER_API_KEY=...
export HF_TOKEN=...           # for gated models
export WANDB_API_KEY=...      # optional
```

## Quick start

**New to the service?** Open a notebook:

- `notebooks/grpo_example.ipynb` — GRPO training on GSM8K
- `notebooks/sft_example.ipynb` — Supervised fine-tuning
- `notebooks/multi_lora_example.ipynb` — Multi-LoRA: two adapter sessions sharing one model resource

Add a notebook kernel with `uv sync --locked --group notebooks`, then open the file in an IDE.

**Running experiments?** Use a recipe:

```bash
# GRPO on GSM8K
uv run python recipes/grpo/gsm8k.py

# List each model's supported GPU types, modes, and context lengths
uv run python scripts/supported_models.py

# Provision a shared model resource and leave it running for others to attach to
uv run python scripts/multi_lora/launch.py --model Qwen/Qwen3.6-35B-A3B --replicas 1

# Multi-LoRA hyperparameter sweep (provisions one shared resource, deletes it when done)
uv run python recipes/grpo/deepmath_sweep.py

# GRPO against an existing resource (attach as tenant)
MODEL_RESOURCES_ID=... python recipes/grpo/deepmath_shared.py

# List your model resources (to attach to one) or delete them to free GPUs
uv run python scripts/multi_lora/fetch.py
uv run python scripts/multi_lora/clean_up.py <id>

# GRPO on DeepMath
uv run python recipes/grpo/deepmath.py
uv run python recipes/grpo/deepmath-lv5.py

# GRPO on Game of 24
uv run python recipes/grpo/game24.py

# Multi-turn GRPO on the tool-use toy environment
uv run python recipes/grpo/tool_use_game.py

# SFT on No Robots
uv run python recipes/sft/no_robots.py

# DPO on HelpSteer3 (demo of compute_custom_forward_backward for custom losses)
uv run python recipes/dpo/helpsteer3.py

# Off-policy distillation: Kimi-K3.1-Pro (serverless) teaches Qwen3.8-27B to translate into Lao
uv run --group translation python recipes/distillation/screen_languages.py
uv run --group translation python recipes/distillation/lao_from_kimi_k31_pro.py
uv run --group translation python recipes/distillation/multilingual_from_kimi_k31_pro.py

# Multi-teacher on-policy distillation: three GRPO experts distilled into one student, on one resource
uv run python recipes/mopd/math_ifeval_game24.py

# Hosted-model eval (no training)
uv run python recipes/serverless_eval/gsm8k.py
uv run python recipes/serverless_eval/tool_use_game.py
```

Each recipe is a self-contained Python script with a `GRPOConfig` / `SFTConfig` / `DPOConfig` / `DistillConfig` / `MOPDConfig` — edit the file directly to change hyperparameters.

**Model resources vs. sessions:** a *model resource* is the GPUs plus base weights — you may own it or just borrow it; a *session* is your LoRA adapter trained on top. `deepmath_sweep.py` provisions and owns a resource (deleting it when the sweep ends), `scripts/multi_lora/launch.py` provisions one and leaves it running, and `deepmath_shared.py` attaches as a tenant to one that already exists. Use `scripts/supported_models.py` to discover the GPU types available for each model. List the resources you own with `scripts/multi_lora/fetch.py` and delete them with `scripts/multi_lora/clean_up.py`. A recipe attaches by setting `model_resources_id` (and leaving `model` unset — the resource defines the base model); set `model` instead to provision a fresh resource.

## Adding a new dataset

Single-turn (prompt → response → reward):

1. Add a reward function in `post_training_cookbook/datasets/rewards.py`
2. Add a `DatasetConfig` entry in `post_training_cookbook/datasets/registry.py`
3. Create a recipe in `recipes/grpo/`

Multi-turn (tool use, interactive environments):

1. Implement an `Env` subclass under `post_training_cookbook/envs/` exposing tools and a per-step reward
2. Create a recipe in `recipes/grpo/` that calls `train_multi_turn` with a task list and `env_factory` (see `tool_use_game.py`)

## Distillation

`post_training_cookbook/distillation/` trains a student on a stronger teacher's outputs (off-policy, sequence-level distillation). The teacher only needs a chat-completions endpoint, so it can be any serverless model, including one with a different tokenizer from the student.

The translation recipes use `--group translation` to install SacreBLEU for chrF++ scoring.

1. **Find a gap.** Score teacher and student on the same held-out items: `teacher_outputs` + `score_answered` for the teacher, `evaluate_student` for the student (an untrained LoRA session is the base model). `screen_languages.py` does this for 11 low-resource languages.
2. **Generate teacher data.** `teacher.generate` calls the teacher concurrently, appends every result to a JSONL cache (an interrupted run resumes, a rerun is free), retries failures on the next run, and stops at `TeacherConfig.budget_usd`. List several API keys in `api_key_envs` to add their rate limits together.
3. **Filter and mix.** `data.sft_rows` turns outputs into chat rows, dropping failed, truncated, empty and filter-rejected outputs and counting why. `data.mix` combines sets. Mix in teacher data for what the student already does well: trained on Lao alone, Qwen3.8-27B started answering Thai prompts in Lao.
4. **Train.** `train.train(config, rows)` runs cross-entropy SFT on the assistant turn, on a resource with no generator replica, and saves an inference checkpoint at the last step that registers the adapter. To evaluate the student, deploy that checkpoint with [Dedicated Model Inference](https://docs.together.ai/docs/dedicated-endpoints/configs) and score it there. It renders every row before provisioning, so a bad dataset fails before anything bills, and stops the resource on exit.

`recipes/distillation/translation.py` holds the FLORES-200 pieces the recipes use: prompts, script and echo filters, eval items, chrF++, script rate, and source sentences that never overlap the test split. For another task, write your own module like it, with your requests, filters and `EvalSet.metrics`; the package itself is task-independent. In our run, `lao_from_kimi_k31_pro.py` took Qwen3.8-27B from 5.5 to 44.3 chrF++ on Lao (Kimi-K3.1-Pro: 47.5) while keeping its Thai.

## Multi-teacher on-policy distillation

`post_training_cookbook/mopd/` trains one GRPO expert per domain, then distills them all into one student (multi-teacher on-policy distillation, MOPD). The student answers prompts from every domain, and each answer is scored token by token by the expert for that prompt's domain. Every expert, teacher and the student is a LoRA session on the same model resource, so they share a tokenizer and one set of GPUs; Qwen3.8-27B allows 5 sessions, so up to 4 teachers.

1. **Describe the domains.** A `Domain` is a name (its teacher's routing key), a `DatasetConfig` with the prompt format and reward, and train/test split sizes. Every stage shuffles with the same seed, so test rows never reach training. `default_domains()` returns math (DeepMath-103K), instruction following (RLVR-IFEval, `datasets/ifeval.py`) and Game of 24.
2. **Train the experts.** `experts.expert_configs` turns one `GRPOConfig` into an attached config per domain, and `experts.train_experts` runs them concurrently with `train_single_turn`. Each saves training checkpoints; set `checkpoint_interval` so a failed run can continue.
3. **Distill.** `train.train(config, domains)` opens one frozen teacher session per domain from the experts' training checkpoints (`MOPDConfig.teacher_checkpoints`; `teacher_lora_rank`/`teacher_lora_alpha` must equal the experts' settings), then trains a fresh student: it samples, each teacher scores its domain's answers with `prompt_logprobs`, and one importance-sampling `forward_backward` trains on advantage = teacher logprob − student logprob per token, clipped to ±`advantage_clip` (5 by default, following [Ma et al.](https://arxiv.org/abs/2606.30406); `advantage/clipped_frac` in `metrics.jsonl` shows how often it fires). The loss sums over tokens, so long-answer domains get a larger share of each update; `<domain>/token_frac` in `metrics.jsonl` shows the split. To train several students against the same teachers, hold `teachers.teacher_sessions` and call `train.train_student` once per student.
4. **Evaluate.** `evaluate.evaluate_test_splits` scores each model, loaded from its training checkpoint, on every domain's test split, retrying session creation while stopped sessions still hold their slots.

`math_ifeval_game24.py` runs all four on one resource and stops it on exit. In our run (made before the advantage clip was added) the student came within 1.5 points of each expert on its own domain (math 77.8 vs 79.0, instruction following 92.9 vs 94.4, Game of 24 89.5 vs 90.3), in an estimated 100 minutes of GPU time (about $122 at $72/h). The instruction-following expert learned to game one constraint and the student inherited it, so read your experts' outputs before you distill them.

## Deploy a trained model

Each inference checkpoint registers its weights in the model registry. Serve them on Dedicated Model Inference:

```bash
# Production: one adapter, merged into the base model when each replica starts
tg endpoints deploy <adapter_id> --endpoint my-rl-model --merge --config <config_id> --project <project_id>

# Comparison: attach several adapters to one multi-LoRA deployment, pick one per request
tg endpoints deploy <adapter_id> --endpoint my-sweep --attach-adapter

# FP4-served base models: if `estimate` accepts the adapter, prepare it, then deploy the prepared model
tg training fp4 estimate <adapter_id>          # price and expected hours; creates nothing
tg training fp4 create <adapter_id> --watch    # prints the prepared model ID when it completes
tg endpoints deploy <prepared_model_id> --endpoint my-fp4-model --config <config_id> --project <project_id>
```

`<adapter_id>` is `ckpt.registration.adapter.id`. For configs, the SDK flow, and FP4 preparation, see:

- [Deploy a checkpoint](https://docs.together.ai/docs/post-training/deployment)
- [Multi-LoRA deployment](https://docs.together.ai/docs/post-training/multi-lora-deployment)
- [Prepare for FP4 inference](https://docs.together.ai/docs/post-training/prepare-for-fp4-inference)

## Claude Code skills

This repo bundles a [Claude Code skill](skills/) that teaches the assistant the full post-training fine-tuning workflow (GRPO/SFT/DPO, custom losses, deployment). Install it with:

```bash
./skills/install.sh
```

See [`skills/README.md`](skills/README.md) for details.

## Tests

```bash
uv run --group translation pytest tests/
```
