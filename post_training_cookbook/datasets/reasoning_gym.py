"""Procedurally generated reasoning tasks with a difficulty knob, from `reasoning-gym`.

`reasoning-gym <https://github.com/open-thought/reasoning-gym>`_ generates unlimited, verifiable
instances of about a hundred tasks (Countdown, Zebra puzzles, Knights and Knaves, ...), each with
config parameters that set its difficulty. :func:`reasoning_gym_dataset` turns a *ladder* of those
configs into a cookbook :class:`DatasetConfig` whose rows carry their level, so a curriculum can use the
levels as buckets and validation reports accuracy per level.

Install the optional dependency with ``uv sync --group curriculum``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from datasets import Dataset, DatasetDict

from post_training_cookbook.datasets.registry import DatasetConfig

__all__ = ["ANSWER_INSTRUCTION", "answer_reward", "generate_rows", "reasoning_gym_dataset"]

ANSWER_INSTRUCTION = (
    "\n\nThink step by step, then give your final answer inside <answer></answer> tags. "
    "Put only the final answer inside the tags."
)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def _final_text(completion: str, *, thinking: bool) -> str:
    # With thinking on, the visible answer follows </think>; a thought cut off before it has no answer.
    if "</think>" in completion:
        return completion.rsplit("</think>", 1)[1]
    return "" if thinking else completion


def answer_reward(task: str, *, thinking: bool):
    """Binary reward: 1.0 when the last ``<answer>`` tag outside the reasoning passes the task's verifier.

    reasoning-gym verifiers give partial credit on some tasks (a well-formed but wrong Countdown
    expression scores 0.05). Only a full score counts here, so the reward is 1 or 0 and a group's
    advantages measure only whether the problem was solved.
    """
    import reasoning_gym

    score_answer = reasoning_gym.get_score_answer_fn(task)

    def reward(completion: str, entry: dict[str, Any]) -> float:
        found = _ANSWER_RE.findall(_final_text(completion, thinking=thinking))
        if not found:
            return 0.0
        try:
            return 1.0 if float(score_answer(found[-1].strip(), entry)) >= 1.0 else 0.0
        except Exception:  # noqa: BLE001 - a verifier that chokes on a malformed answer marks it wrong
            return 0.0

    return reward


def generate_rows(task: str, level: str, overrides: Mapping[str, Any], *, size: int, seed: int) -> list[dict]:
    """``size`` instances of ``task`` at one difficulty level, as JSON-serializable rows."""
    import reasoning_gym

    ds = reasoning_gym.create_dataset(task, size=size, seed=seed, **overrides)
    rows = []
    for i in range(size):
        entry = ds[i]
        rows.append(
            {
                "task": task,
                "level": level,
                "question": entry["question"],
                "answer": str(entry["answer"]),
                "metadata": json.dumps(entry["metadata"], default=str),
            }
        )
    return rows


def _entry(row: Mapping[str, Any]) -> dict[str, Any]:
    return {"question": row["question"], "answer": row["answer"], "metadata": json.loads(row["metadata"])}


def reasoning_gym_dataset(
    task: str,
    levels: Mapping[str, Mapping[str, Any]],
    *,
    train_per_level: int,
    test_per_level: int,
    held_out_levels: Mapping[str, Mapping[str, Any]] | None = None,
    train_levels: Sequence[str] | None = None,
    thinking: bool = True,
    seed: int = 0,
) -> DatasetConfig:
    """A :class:`DatasetConfig` over a difficulty ladder of one reasoning-gym task.

    Args:
        task: reasoning-gym task name, e.g. ``"countdown"``.
        levels: Level name -> generator config overrides, easiest first. Their order is the
            curriculum's bucket order.
        train_per_level: Training rows generated per training level.
        test_per_level: Held-out rows per level (every level, including ``held_out_levels``), from a
            different seed than training so no instance repeats.
        held_out_levels: Harder levels that only appear in the test split, to measure
            generalization past the training range.
        train_levels: The levels training draws from, a subset of ``levels`` (default: all).
            Restricting it trains on the target levels only while evaluation still covers the ladder.
        thinking: Whether the model reasons in a ``<think>`` block first (see :func:`answer_reward`).
        seed: Base seed for generation.
    """
    held_out_levels = dict(held_out_levels or {})
    overlap = set(levels) & set(held_out_levels)
    if overlap:
        raise ValueError(f"levels and held_out_levels overlap: {sorted(overlap)}")
    train_levels = list(train_levels) if train_levels is not None else list(levels)
    unknown = [lv for lv in train_levels if lv not in levels]
    if unknown:
        raise ValueError(f"train_levels not in levels: {unknown}")
    order = tuple(lv for lv in levels if lv in train_levels)

    def load() -> DatasetDict:
        train, test = [], []
        for k, (level, overrides) in enumerate(levels.items()):
            if level in train_levels:
                train += generate_rows(task, level, overrides, size=train_per_level, seed=seed + 1000 * k)
        for k, (level, overrides) in enumerate({**levels, **held_out_levels}.items()):
            test += generate_rows(task, level, overrides, size=test_per_level, seed=seed + 1000 * k + 500_000)
        # Small instance spaces can repeat across seeds; a test question seen in training is dropped.
        seen = {row["question"] for row in train}
        test = [row for row in test if row["question"] not in seen]
        return DatasetDict(train=Dataset.from_list(train), test=Dataset.from_list(test))

    reward = answer_reward(task, thinking=thinking)
    return DatasetConfig(
        hf_name=f"reasoning-gym/{task}",
        hf_config=None,
        hf_split="train",
        format_question=lambda row: row["question"] + ANSWER_INSTRUCTION,
        extract_target=_entry,
        compute_reward=reward,
        load_fn=load,
        bucket_fn=lambda row: row["level"],
        buckets=order,
    )
