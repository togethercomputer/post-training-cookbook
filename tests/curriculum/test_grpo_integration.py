"""The curriculum hooks in single-turn GRPO: drawing, feedback, step log, validation and resume."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from datasets import Dataset, DatasetDict

from post_training_cookbook.curriculum.config import CurriculumConfig
from post_training_cookbook.curriculum.sampler import AdaptiveSampler, Buckets, UniformSampler
from post_training_cookbook.datasets.registry import DatasetConfig, PromptExample, load_grpo_dataset
from post_training_cookbook.grpo import single_turn as st
from post_training_cookbook.grpo import train
from post_training_cookbook.grpo.config import GRPOConfig
from post_training_cookbook.grpo.data_progress import DataProgress
from post_training_cookbook.grpo.resume import ResumePoint
from post_training_cookbook.grpo.samples import compute_group_advantages
from post_training_cookbook.grpo.single_turn import ScoredCompletion, make_single_turn_collector
from post_training_cookbook.run_artifacts import Run

from ..grpo._fakes import RecordingSession

_LEVELS = ("easy", "mid", "hard")


def _rows(n_per_level: int = 4) -> list[dict]:
    return [{"q": f"{lv}-{i}", "level": lv} for lv in _LEVELS for i in range(n_per_level)]


def _ds_cfg(**overrides) -> DatasetConfig:
    base = {
        "hf_name": "local",
        "hf_config": None,
        "hf_split": "train",
        "format_question": lambda r: r["q"],
        "extract_target": lambda r: r["level"],
        "compute_reward": lambda c, t: 0.0,
        "bucket_fn": lambda r: r["level"],
        "buckets": _LEVELS,
    }
    base.update(overrides)
    return DatasetConfig(**base)


class _Codec:
    def encode_messages(self, messages, *, tools=None, add_generation_prompt=False) -> list[int]:
        return [1, 2, 3]

    def decode(self, tokens: list[int]) -> str:
        return "decoded"


def _config(**overrides) -> GRPOConfig:
    base = {
        "model": "test",
        "batch_size": 4,
        "group_size": 2,
        "max_model_length": 512,
        "max_sample_tokens": 128,
        "max_prompt_length": 64,
        "num_examples": 100,
        "num_val_examples": 0,
    }
    base.update(overrides)
    return GRPOConfig(**base)


def _scored(reward: float) -> ScoredCompletion:
    return ScoredCompletion(
        tokens=[10, 11],
        logprobs=[-0.1, -0.1],
        reward=reward,
        raw_reward=reward,
        metric=reward,
        penalty=0.0,
        is_truncated=False,
        response_budget=64,
        sampled_length=2,
        trainable_length=2,
        was_clipped=False,
        stop_reason="STOP_REASON_STOP",
    )


def _fake_scoring(rewards_by_level: dict[str, list[float]]):
    """Score each prompt by its level: easy all right, mid mixed, hard all wrong."""

    def fake(prompt_examples, session, *, codec, ds_cfg, config):
        out = []
        for pe in prompt_examples:
            group = [_scored(r) for r in rewards_by_level[pe.question.split("-")[0]]]
            out.append(st._PromptOutcome(pe, group, compute_group_advantages([sc.reward for sc in group])))
        return out

    return fake


_REWARDS = {"easy": [1.0, 1.0], "mid": [1.0, 0.0], "hard": [0.0, 0.0]}


def _collector(tmp_path, sampler, config=None):
    config = config or _config()
    dataset = Dataset.from_list(_rows())
    run = Run(dir=tmp_path, wandb=None, rollouts_enabled=False)
    progress = DataProgress(kind="single_turn", size=len(dataset), batch_size=config.batch_size)
    return make_single_turn_collector(
        config, _ds_cfg(), dataset, _Codec(), run, data_progress=progress, curriculum=sampler
    )


def _buckets() -> Buckets:
    return Buckets.from_labels([r["level"] for r in _rows()], _LEVELS)


class TestCollector:
    def test_draws_from_the_sampler_and_reports_every_group(self, tmp_path, monkeypatch):
        monkeypatch.setattr(st, "_sample_and_score_prompts", _fake_scoring(_REWARDS))
        sampler = AdaptiveSampler(_buckets(), batch_size=4, lr=1.0, floor=0.0, temperature=0.2, seed=1)
        collect = _collector(tmp_path, sampler)

        for step in range(6):
            collect(step, SimpleNamespace(session_id="test0000"))

        metrics = sampler.metrics()
        # Zero-variance groups (easy, hard) are reported too, so their scores are measured as 0.
        assert metrics["curriculum/score/mid"] == pytest.approx(0.5)
        assert metrics.get("curriculum/score/easy", 0.0) == 0.0
        assert metrics.get("curriculum/score/hard", 0.0) == 0.0
        assert sampler.probabilities().argmax() == 1
        assert sampler.step == 5

    def test_step_log_carries_curriculum_metrics(self, tmp_path, monkeypatch):
        monkeypatch.setattr(st, "_sample_and_score_prompts", _fake_scoring(_REWARDS))
        sampler = UniformSampler(_buckets(), batch_size=4, weighting="buckets")
        collect = _collector(tmp_path, sampler)
        samples, step_log = collect(0, SimpleNamespace(session_id="test0000"))
        assert step_log["curriculum/prob/easy"] == pytest.approx(1 / 3)
        assert "curriculum/mean_bucket" in step_log

    def test_empty_step_still_reports_to_the_sampler(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            st, "_sample_and_score_prompts", _fake_scoring({"easy": [1, 1], "mid": [0, 0], "hard": [0, 0]})
        )
        sampler = AdaptiveSampler(_buckets(), batch_size=4, lr=1.0)
        collect = _collector(tmp_path, sampler)
        samples, step_log = collect(0, SimpleNamespace(session_id="test0000"))
        assert samples == []
        assert "curriculum/prob/easy" in step_log
        assert sum(step_log[f"curriculum/drawn/{lv}"] for lv in _LEVELS) == 4

    def test_dynamic_sampling_observes_every_attempt(self, tmp_path, monkeypatch):
        monkeypatch.setattr(st, "_sample_and_score_prompts", _fake_scoring(_REWARDS))
        sampler = UniformSampler(_buckets(), batch_size=4, weighting="buckets", seed=0)
        observed = []
        sampler.observe = lambda rows, rewards: observed.append(len(rows))
        collect = _collector(tmp_path, sampler, _config(max_sampling_attempts=3))
        _, step_log = collect(0, SimpleNamespace(session_id="test0000"))
        # One report per step, covering every batch drawn, trimmed ones included.
        assert observed == [4 * step_log["dynamic_sampling/attempts"]]


class TestValidation:
    def test_accuracy_per_bucket(self, tmp_path):
        rows = [{"q": "a", "level": "easy"}, {"q": "b", "level": "easy"}, {"q": "c", "level": "ood"}]
        ds_cfg = _ds_cfg(compute_reward=lambda c, t: 1.0 if t == "easy" else 0.0)
        logged = {}
        run = Run(dir=tmp_path, wandb=None, rollouts_enabled=False)
        st.run_validation(
            0,
            val_dataset=Dataset.from_list(rows),
            session=RecordingSession(),
            codec=_Codec(),
            ds_cfg=ds_cfg,
            config=_config(),
            run=run,
        )
        lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
        for line in lines:
            logged.update(json.loads(line))
        assert logged["val/accuracy/easy"] == 1.0
        assert logged["val/accuracy/ood"] == 0.0
        assert logged["val/accuracy"] == pytest.approx(2 / 3)


class TestTrainHelpers:
    def test_build_requires_buckets(self):
        config = _config(curriculum=CurriculumConfig())
        with pytest.raises(ValueError, match="bucket_fn and buckets"):
            train._build_curriculum(config, _ds_cfg(bucket_fn=None), Dataset.from_list(_rows()), 10)

    def test_build_uses_the_configured_policy(self):
        config = _config(curriculum=CurriculumConfig(policy="schedule", schedule="step", floor=0.0))
        sampler = train._build_curriculum(config, _ds_cfg(), Dataset.from_list(_rows()), 30)
        sampler.set_step(29)
        np.testing.assert_allclose(sampler.probabilities(), [0, 0, 1])

    def test_resume_restores_the_sampler(self):
        rows = Dataset.from_list(_rows())
        config = _config(curriculum=CurriculumConfig(policy="adaptive"))
        a = train._build_curriculum(config, _ds_cfg(), rows, 10)
        a.observe([4], [[1.0, 0.0]])
        a.set_step(3)
        state = {"curriculum": a.snapshot(), "fingerprint": train.fingerprint_data(rows)}
        b = train._build_curriculum(config, _ds_cfg(), rows, 10)
        step = train._start_curriculum(config, ResumePoint(step=4, data_state=state), b, rows=rows)
        assert step == 4
        assert b.metrics() == a.metrics()
        assert b.draw_batch() == a.draw_batch()

    def test_resume_rejects_a_checkpoint_without_curriculum(self):
        rows = Dataset.from_list(_rows())
        config = _config(curriculum=CurriculumConfig())
        sampler = train._build_curriculum(config, _ds_cfg(), rows, 10)
        with pytest.raises(ValueError, match="without a curriculum"):
            train._start_curriculum(config, ResumePoint(step=2, data_state={"next_index": 8}), sampler, rows=rows)

    def test_resume_rejects_changed_rows(self):
        rows = Dataset.from_list(_rows())
        config = _config(curriculum=CurriculumConfig())
        sampler = train._build_curriculum(config, _ds_cfg(), rows, 10)
        state = {"curriculum": sampler.snapshot(), "fingerprint": "different"}
        with pytest.raises(ValueError, match="rows differ"):
            train._start_curriculum(config, ResumePoint(step=2, data_state=state), sampler, rows=rows)


class TestConfig:
    def test_yaml_mapping_becomes_a_curriculum_config(self):
        config = _config(curriculum={"policy": "schedule", "sigma": 0.75})
        assert config.curriculum == CurriculumConfig(policy="schedule", sigma=0.75)

    def test_multi_turn_rejects_curriculum(self):
        with pytest.raises(ValueError, match="single-turn"):
            _config(curriculum=CurriculumConfig(), max_turns=2)

    def test_unknown_policy(self):
        with pytest.raises(ValueError, match="policy"):
            CurriculumConfig(policy="greedy")


class TestLoadFn:
    def test_single_dataset_is_split_like_a_hub_split(self):
        cfg = _ds_cfg(load_fn=lambda: Dataset.from_list(_rows()))
        train_ds, val_ds = load_grpo_dataset(cfg, num_train=8, num_val=4)
        assert len(train_ds) == 8 and len(val_ds) == 4
        assert {r["q"] for r in train_ds}.isdisjoint({r["q"] for r in val_ds})

    def test_dataset_dict_keeps_its_own_test_split(self):
        held_out = [{"q": f"ood-{i}", "level": "ood"} for i in range(3)]
        cfg = _ds_cfg(load_fn=lambda: DatasetDict(train=Dataset.from_list(_rows()), test=Dataset.from_list(held_out)))
        train_ds, val_ds = load_grpo_dataset(cfg, num_train=100, num_val=100)
        assert len(train_ds) == 12
        assert {r["level"] for r in val_ds} == {"ood"}


def test_prompt_example_question_is_the_row_text():
    # Guards the fake scorer above, which reads the level back from the question text.
    assert _ds_cfg().format_question(_rows()[0]) == "easy-0"
    assert isinstance(PromptExample("q", "t", [1]), PromptExample)
    assert replace(_config(), batch_size=2).batch_size == 2
