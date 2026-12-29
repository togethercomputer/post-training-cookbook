"""Curriculum learning for GRPO: train on a difficulty ladder and let the run pick each prompt's level.

Countdown (reach a target number with +, -, *, / and every given number once) gets harder with every
number you add. We want Nemotron 3.5 Lightning to get better at the hard end: 6 numbers, plus 7 numbers
that training never sees. Three GRPO arms train side by side on one model resource (Lightning allows
three LoRA sessions per resource), with identical hyperparameters and rollout budgets:

- ``uniform``: the usual run. Problems with 3 to 6 numbers, shuffled together.
- ``target``: only the problems we care about, 6 numbers.
- ``adaptive``: the same 3 to 6 number problems, but each step the curriculum chooses how many to draw
  from each level. A level's score is the mean absolute advantage of its last groups: high when the
  model solves its problems about half the time, zero when it always or never does. Easy levels the
  model has mastered fade out on their own, and harder ones come in as it improves
  (``post_training_cookbook.curriculum``).

Then every trained model and the base model answer the same 300 fresh problems (60 per level, 4
samples each, the training temperature) and the script prints pass@1 per level with each arm's paired
difference from ``uniform``.

Our run (60 steps, 16 prompts x 8 samples, about 2 hours; held-out pass@1, 60 problems x 4 samples
per level; the experiment also ran a second seed of uniform and adaptive and a Gaussian schedule):

    model        n3     n4     n5     n6     n7 (never trained on)
    base        .821   .679   .496   .296   .142
    uniform    1.000   .879   .762   .537   .329   (second seed: .487 / .300 on n6 / n7)
    target      .996   .858   .713   .475   .267
    adaptive    .992   .850   .729   .454   .275   (second seed: .521 / .321)

Every arm gains 12.5-27 points on every level. Training on the whole ladder beat training on 6 numbers
alone by about 5-6 points on 5, 6 and 7 numbers (paired p of .02-.04 against one uniform seed), but the
two uniform seeds differ by 5 points on n6 themselves, so read that as "at least as good, probably
better". How the ladder is mixed made no difference: adaptive and a fixed easy-to-hard schedule both
landed within noise of uniform. The reason is the target's difficulty: the base model already solves
6-number problems about 30% of the time at temperature 1, so few target-only groups are all-wrong and
the target is learnable on its own. The adaptive curriculum did waste fewer rollouts: over the run, half
its groups had no signal, against about two thirds of uniform's. Estimated time and cost at $88/h
(two generator replicas): training about 2 hours (the arms run concurrently; the slowest finished in
120 minutes) and evaluation about 15 minutes, about $200 in all.

Requires TOGETHER_API_KEY and ``uv sync --group curriculum`` (reasoning-gym). The resource is stopped
when the script exits, even on error.

Run: uv run --group curriculum python recipes/curriculum/countdown.py
"""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from together.post_training import LoraConfig

from post_training_cookbook.codecs import get_codec
from post_training_cookbook.curriculum.config import CurriculumConfig
from post_training_cookbook.curriculum.evaluate import evaluate_checkpoints, paired_difference
from post_training_cookbook.datasets.reasoning_gym import generate_rows, reasoning_gym_dataset
from post_training_cookbook.datasets.registry import DATASETS
from post_training_cookbook.grpo.config import GRPOConfig
from post_training_cookbook.grpo.train import train_single_turn
from post_training_cookbook.multi_lora import model_resource
from post_training_cookbook.run_artifacts import latest_checkpoint_ref

load_dotenv(override=True)

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B"
RUN_PREFIX = "curriculum-countdown"
RUN_STAMP = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
RUNS_ROOT = Path("runs") / f"{RUN_PREFIX}-{RUN_STAMP}"
WANDB_PROJECT = os.environ.get("WANDB_PROJECT")
WANDB_GROUP = f"{RUN_PREFIX}-{RUN_STAMP}"
LORA_RANK, LORA_ALPHA = 32, 64

# The difficulty ladder, easiest first: reasoning-gym config overrides per level.
LEVELS = {f"n{n}": {"min_numbers": n, "max_numbers": n} for n in (3, 4, 5, 6)}
HELD_OUT = {"n7": {"min_numbers": 7, "max_numbers": 7}}  # never trained on; tests generalization


def countdown(train_levels=None):
    return reasoning_gym_dataset(
        "countdown",
        LEVELS,
        held_out_levels=HELD_OUT,
        train_levels=train_levels,
        train_per_level=2000,
        test_per_level=40,
        thinking=True,
    )


DATASETS["countdown-ladder"] = countdown()
DATASETS["countdown-n6"] = countdown(train_levels=["n6"])

# `model` stays unset: every arm attaches to the shared resource, which defines the base model.
base = GRPOConfig(
    dataset="countdown-ladder",
    # Lightning reasons in a <think> block by default. With thinking off it answers Countdown on
    # impulse and solves almost nothing, so keep it on.
    enable_thinking=True,
    num_examples=100_000,
    num_val_examples=1_000,
    batch_size=16,
    group_size=8,
    num_steps=60,
    learning_rate=5e-5,
    lora_rank=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    temperature=1.0,
    val_temperature=1.0,
    max_model_length=8704,
    max_prompt_length=512,
    max_sample_tokens=8192,
    # Binary reward (solved or not), so a group's advantage variance means exactly "solved sometimes".
    overlong_penalty_factor=0.0,
    validation_interval=10,
    training_checkpoint_interval=10,
    timeout=1800.0,
    wandb_project=WANDB_PROJECT,
    wandb_group=WANDB_GROUP,
)

ARMS = {
    "uniform": {"curriculum": CurriculumConfig(policy="uniform")},
    "target": {"dataset": "countdown-n6"},
    "adaptive": {"curriculum": CurriculumConfig(policy="adaptive", lr=0.5, temperature=0.3, floor=0.05)},
}


def arm_config(name: str, model_resources_id: str) -> GRPOConfig:
    return replace(
        base,
        model_resources_id=model_resources_id,
        run_dir=str(RUNS_ROOT / name),
        wandb_run_name=f"{RUN_PREFIX}-{name}",
        **ARMS[name],
    )


if __name__ == "__main__":
    # Two generator replicas: three sessions sample answers of up to 8,192 tokens every step.
    # On exit the resource is stopped with force=True.
    with model_resource(model=MODEL, num_generator_replicas=2) as resources:
        rid = resources.model_resources_id

        # 1. Train the three arms concurrently, one LoRA session each.
        with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
            futures = {name: pool.submit(train_single_turn, arm_config(name, rid)) for name in ARMS}
        failed = {name: f.exception() for name, f in futures.items() if f.exception() is not None}
        if failed:
            raise SystemExit(f"arms failed: {failed}")
        checkpoints = {name: latest_checkpoint_ref(RUNS_ROOT / name, kind="training") for name in ARMS}

        # 2. Every model on the same fresh problems, 60 per level, 4 samples each.
        rows = []
        for k, (level, overrides) in enumerate({**LEVELS, **HELD_OUT}.items()):
            rows += generate_rows("countdown", level, overrides, size=60, seed=9_000_000 + 1000 * k)
        results = evaluate_checkpoints(
            resources,
            {"base": None, **checkpoints},
            rows,
            DATASETS["countdown-ladder"],
            get_codec(MODEL, enable_thinking=True),
            lora_config=LoraConfig(rank=LORA_RANK, alpha=LORA_ALPHA),
            max_sample_tokens=base.max_sample_tokens,
            max_prompt_length=base.max_prompt_length,
            max_model_length=base.max_model_length,
            samples_per_item=4,
            out_dir=RUNS_ROOT / "eval",
        )

    levels = list({**LEVELS, **HELD_OUT})
    print(f"\n{'model':<10}" + "".join(f"{lv:>8}" for lv in levels))
    for name, res in results.items():
        print(f"{name:<10}" + "".join(f"{res.pass_at_1[lv]:8.3f}" for lv in levels))
    print("\nPaired difference from uniform, mean [95% CI]:")
    for name in ("target", "adaptive"):
        cells = []
        for lv in levels:
            mean, low, high, _ = paired_difference(results[name].item_pass[lv], results["uniform"].item_pass[lv])
            cells.append(f"{lv} {mean:+.3f} [{low:+.3f}, {high:+.3f}]")
        print(f"{name:<10}" + "  ".join(cells))
