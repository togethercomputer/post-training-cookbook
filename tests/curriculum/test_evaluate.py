"""Tests for per-bucket checkpoint evaluation and the paired bootstrap."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from together.post_training import LoraConfig

from post_training_cookbook.curriculum.evaluate import evaluate_checkpoints, paired_difference
from post_training_cookbook.datasets.registry import DatasetConfig


class _Codec:
    def encode_messages(self, messages, *, tools=None, add_generation_prompt=False) -> list[int]:
        return [int(messages[-1]["content"])]

    def decode(self, tokens: list[int]) -> str:
        return "right" if tokens and tokens[0] == 1 else "wrong"


class _Session:
    def __init__(self, skill: int, log: list) -> None:
        self.skill = skill
        self.log = log
        self.generator = SimpleNamespace(sample_batch=self.sample_batch)

    def sample_batch(self, prompts, num_samples=None, sampling_params=None, timeout=None):
        out = []
        for prompt in prompts:
            row = prompt["chunks"][0]["encoded_text"]["tokens"][0]
            # Row ids below the model's skill are always solved, the rest never.
            tok = 1 if row < self.skill else 0
            out.append(
                SimpleNamespace(
                    sequences=[SimpleNamespace(tokens=[tok], stop_reason="STOP_REASON_STOP")] * num_samples
                )
            )
        return out

    def stop(self) -> None:
        self.log.append(("stop", self.skill))


class _Resources:
    def __init__(self) -> None:
        self.log: list = []

    def create_session(self, *, display_name, lora_config, resume_from_checkpoint_id=None, load_optimizer=None):
        self.log.append(("create", display_name, resume_from_checkpoint_id, load_optimizer))
        skill = {"ckpt-a": 3, "ckpt-b": 1, None: 0}[resume_from_checkpoint_id]
        return _Session(skill, self.log)


def _ds_cfg() -> DatasetConfig:
    return DatasetConfig(
        hf_name="local",
        hf_config=None,
        hf_split="train",
        format_question=lambda r: str(r["id"]),
        extract_target=lambda r: "right",
        compute_reward=lambda c, t: 1.0 if c == t else 0.0,
        bucket_fn=lambda r: r["level"],
        buckets=("easy", "hard"),
    )


def test_pass_at_1_per_bucket_and_sessions_are_stopped(tmp_path):
    rows = [
        {"id": 0, "level": "easy"},
        {"id": 1, "level": "easy"},
        {"id": 2, "level": "hard"},
        {"id": 3, "level": "hard"},
    ]
    resources = _Resources()
    out = evaluate_checkpoints(
        resources,
        {"a": "ckpt-a", "b": "ckpt-b", "base": None},
        rows,
        _ds_cfg(),
        _Codec(),
        lora_config=LoraConfig(rank=8, alpha=16),
        max_sample_tokens=8,
        max_prompt_length=8,
        max_model_length=16,
        samples_per_item=2,
        chunk_size=3,
        out_dir=tmp_path,
    )
    assert list(out) == ["a", "b", "base"]
    assert out["a"].pass_at_1 == {"easy": 1.0, "hard": 0.5}
    assert out["b"].pass_at_1 == {"easy": 0.5, "hard": 0.0}
    assert out["base"].pass_at_1 == {"easy": 0.0, "hard": 0.0}
    assert out["a"].item_pass["hard"] == [1.0, 0.0]
    creates = [e for e in resources.log if e[0] == "create"]
    assert ("create", "eval-a", "ckpt-a", False) in creates
    assert ("create", "eval-base", None, None) in creates
    assert sum(1 for e in resources.log if e[0] == "stop") == 3
    assert json.loads((tmp_path / "a.json").read_text())["pass_at_1"]["easy"] == 1.0


def test_requires_buckets():
    cfg = _ds_cfg()
    cfg.bucket_fn = None
    with pytest.raises(ValueError, match="bucket_fn"):
        evaluate_checkpoints(
            _Resources(),
            {},
            [],
            cfg,
            _Codec(),
            lora_config=LoraConfig(rank=8, alpha=16),
            max_sample_tokens=8,
            max_prompt_length=8,
            max_model_length=16,
        )


def test_paired_difference():
    mean, low, high, p = paired_difference([1.0] * 50 + [0.0] * 50, [0.0] * 100)
    assert mean == pytest.approx(0.5)
    assert low > 0.3 and high < 0.7 and p < 0.001
    mean, low, high, p = paired_difference([1.0, 0.0] * 50, [0.0, 1.0] * 50)
    assert mean == 0.0 and low < 0 < high and p > 0.5
    with pytest.raises(ValueError):
        paired_difference([], [])
