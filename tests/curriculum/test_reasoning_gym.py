"""Tests for the reasoning-gym dataset adapter."""

from __future__ import annotations

from collections import Counter

import pytest

from post_training_cookbook.datasets.registry import load_grpo_dataset

rg = pytest.importorskip("reasoning_gym")

from post_training_cookbook.datasets.reasoning_gym import (  # noqa: E402
    ANSWER_INSTRUCTION,
    answer_reward,
    reasoning_gym_dataset,
)

_LEVELS = {"n3": {"min_numbers": 3, "max_numbers": 3}, "n4": {"min_numbers": 4, "max_numbers": 4}}


class TestReasoningGymDataset:
    def test_levels_become_buckets_and_held_out_levels_only_reach_the_test_split(self):
        cfg = reasoning_gym_dataset(
            "countdown",
            _LEVELS,
            held_out_levels={"n5": {"min_numbers": 5, "max_numbers": 5}},
            train_per_level=6,
            test_per_level=3,
        )
        assert cfg.buckets == ("n3", "n4")
        train, test = load_grpo_dataset(cfg, num_train=100, num_val=100)
        assert Counter(train["level"]) == {"n3": 6, "n4": 6}
        assert set(test["level"]) <= {"n3", "n4", "n5"} and "n5" in set(test["level"])
        assert set(train["question"]).isdisjoint(test["question"])
        assert {cfg.bucket_fn(r) for r in train} == {"n3", "n4"}

    def test_train_levels_restricts_training_only(self):
        cfg = reasoning_gym_dataset("countdown", _LEVELS, train_levels=["n4"], train_per_level=4, test_per_level=2)
        train, test = load_grpo_dataset(cfg, num_train=100, num_val=100)
        assert set(train["level"]) == {"n4"}
        assert set(test["level"]) == {"n3", "n4"}
        assert cfg.buckets == ("n4",)

    def test_rejects_unknown_or_overlapping_levels(self):
        with pytest.raises(ValueError, match="overlap"):
            reasoning_gym_dataset(
                "countdown", _LEVELS, held_out_levels={"n3": {}}, train_per_level=1, test_per_level=1
            )
        with pytest.raises(ValueError, match="train_levels"):
            reasoning_gym_dataset("countdown", _LEVELS, train_levels=["n9"], train_per_level=1, test_per_level=1)

    def test_reward_is_strict_and_reads_after_the_thought(self):
        cfg = reasoning_gym_dataset("countdown", _LEVELS, train_per_level=2, test_per_level=1)
        train, _ = load_grpo_dataset(cfg, num_train=10, num_val=0)
        row = train[0]
        target = cfg.extract_target(row)
        right = f"<answer>{row['answer']}</answer>"
        assert cfg.compute_reward("reasoning</think>" + right, target) == 1.0
        # Thinking on: an answer without a closed thought is a truncated completion.
        assert cfg.compute_reward(right, target) == 0.0
        # A well-formed wrong expression gets reasoning-gym's partial credit; the reward is binary.
        assert cfg.compute_reward("x</think><answer>1 + 1</answer>", target) == 0.0
        assert cfg.compute_reward("x</think>no tags", target) == 0.0

    def test_thinking_off_scores_the_whole_completion(self):
        cfg = reasoning_gym_dataset("countdown", _LEVELS, train_per_level=2, test_per_level=1, thinking=False)
        train, _ = load_grpo_dataset(cfg, num_train=10, num_val=0)
        row = train[0]
        assert cfg.compute_reward(f"<answer>{row['answer']}</answer>", cfg.extract_target(row)) == 1.0

    def test_question_ends_with_the_answer_instruction(self):
        cfg = reasoning_gym_dataset("countdown", _LEVELS, train_per_level=1, test_per_level=1)
        train, _ = load_grpo_dataset(cfg, num_train=10, num_val=0)
        assert cfg.format_question(train[0]) == train[0]["question"] + ANSWER_INSTRUCTION

    def test_answer_reward_survives_a_crashing_verifier(self, monkeypatch):
        monkeypatch.setattr(rg, "get_score_answer_fn", lambda task: lambda a, e: 1 / 0)
        reward = answer_reward("countdown", thinking=False)
        assert reward("<answer>1</answer>", {}) == 0.0
