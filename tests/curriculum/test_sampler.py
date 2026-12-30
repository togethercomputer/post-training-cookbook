"""Tests for the curriculum samplers: bucket bookkeeping, schedules, adaptive scores, resume."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pytest

from post_training_cookbook.curriculum.sampler import (
    AdaptiveSampler,
    Buckets,
    ScheduleSampler,
    UniformSampler,
)


def _buckets(sizes=(10, 20, 30)) -> Buckets:
    names, rows, start = [], [], 0
    for k, n in enumerate(sizes):
        names.append(f"b{k}")
        rows.append(tuple(range(start, start + n)))
        start += n
    return Buckets(tuple(names), tuple(rows))


class TestBuckets:
    def test_from_labels_orders_easy_to_hard(self):
        b = Buckets.from_labels(["hard", "easy", "hard", "mid"], order=["easy", "mid", "hard"])
        assert b.names == ("easy", "mid", "hard")
        assert b.rows == ((1,), (3,), (0, 2))

    def test_unknown_label_raises(self):
        with pytest.raises(ValueError, match="not in the bucket order"):
            Buckets.from_labels(["easy", "odd"], order=["easy"])

    def test_empty_bucket_raises(self):
        with pytest.raises(ValueError, match="empty buckets"):
            Buckets.from_labels(["easy"], order=["easy", "hard"])


class TestDrawing:
    def test_each_bucket_is_exhausted_before_any_row_repeats(self):
        b = Buckets(("only",), (tuple(range(7)),))
        s = UniformSampler(b, batch_size=7, seed=3)
        first, second = s.draw_batch(), s.draw_batch()
        assert sorted(first) == list(range(7))
        assert sorted(second) == list(range(7))

    def test_rows_weighting_matches_bucket_sizes(self):
        s = UniformSampler(_buckets(), batch_size=6, seed=0)
        np.testing.assert_allclose(s.probabilities(), [10 / 60, 20 / 60, 30 / 60])

    def test_bucket_weighting_is_equal(self):
        s = UniformSampler(_buckets(), batch_size=6, seed=0, weighting="buckets")
        np.testing.assert_allclose(s.probabilities(), [1 / 3] * 3)

    def test_same_seed_same_draws(self):
        a = UniformSampler(_buckets(), batch_size=8, seed=11)
        b = UniformSampler(_buckets(), batch_size=8, seed=11)
        assert [a.draw_batch() for _ in range(5)] == [b.draw_batch() for _ in range(5)]


class TestSchedule:
    @pytest.mark.parametrize("schedule", ["gaussian", "cosine", "step"])
    def test_moves_from_easy_to_hard(self, schedule):
        s = ScheduleSampler(_buckets(), batch_size=4, total_steps=100, schedule=schedule, floor=0.0)
        s.set_step(0)
        start = s.probabilities()
        s.set_step(100)
        end = s.probabilities()
        assert start.argmax() == 0
        assert end.argmax() == 2
        np.testing.assert_allclose(start.sum(), 1.0)
        np.testing.assert_allclose(end.sum(), 1.0)

    def test_floor_keeps_every_bucket(self):
        s = ScheduleSampler(_buckets(), batch_size=4, total_steps=10, schedule="step", floor=0.1)
        s.set_step(0)
        assert s.probabilities().min() == pytest.approx(0.1)

    def test_steps_past_the_end_stay_on_the_final_distribution(self):
        s = ScheduleSampler(_buckets(), batch_size=4, total_steps=10)
        s.set_step(10)
        last = s.probabilities()
        s.set_step(50)
        np.testing.assert_allclose(s.probabilities(), last)

    def test_floor_too_large_raises(self):
        with pytest.raises(ValueError, match="floor"):
            ScheduleSampler(_buckets(), batch_size=4, total_steps=10, floor=0.5)


class TestAdaptive:
    def test_uniform_before_any_observation(self):
        s = AdaptiveSampler(_buckets(), batch_size=4)
        np.testing.assert_allclose(s.probabilities(), [1 / 3] * 3)

    def test_prefers_the_bucket_with_mixed_groups(self):
        b = _buckets()
        s = AdaptiveSampler(b, batch_size=4, temperature=0.2, floor=0.0, lr=1.0)
        # b0 all right, b1 half right, b2 all wrong.
        s.observe([0, 10, 30], [[1, 1, 1, 1], [1, 0, 1, 0], [0, 0, 0, 0]])
        probs = s.probabilities()
        assert probs.argmax() == 1
        assert probs[0] == pytest.approx(probs[2])

    def test_score_is_mean_absolute_advantage(self):
        s = AdaptiveSampler(_buckets(), batch_size=4, lr=1.0)
        s.observe([10, 11], [[1, 0, 0, 0], [1, 1, 0, 0]])
        # Group 1: p=0.25 -> mean |A| = 2*0.25*0.75 = 0.375. Group 2: p=0.5 -> 0.5.
        assert s.metrics()["curriculum/score/b1"] == pytest.approx((0.375 + 0.5) / 2)

    def test_unsampled_buckets_keep_their_score(self):
        s = AdaptiveSampler(_buckets(), batch_size=4, lr=0.5)
        s.observe([0, 10], [[1, 0], [1, 0]])
        before = s.metrics()["curriculum/score/b0"]
        s.observe([10], [[1, 1]])
        assert s.metrics()["curriculum/score/b0"] == before

    def test_moving_average(self):
        s = AdaptiveSampler(_buckets(), batch_size=4, lr=0.25)
        s.observe([0], [[1, 0]])  # 0.5
        s.observe([0], [[1, 1]])  # 0.0
        assert s.metrics()["curriculum/score/b0"] == pytest.approx(0.75 * 0.5)

    def test_unmeasured_bucket_is_not_starved(self):
        s = AdaptiveSampler(_buckets(), batch_size=4, floor=0.0)
        s.observe([0], [[1, 0]])
        probs = s.probabilities()
        # b1 and b2 borrow b0's score until measured.
        np.testing.assert_allclose(probs, [1 / 3] * 3)

    def test_all_zero_scores_fall_back_to_uniform(self):
        s = AdaptiveSampler(_buckets(), batch_size=4)
        s.observe([0, 10, 30], [[1, 1], [0, 0], [0, 0]])
        np.testing.assert_allclose(s.probabilities(), [1 / 3] * 3)

    def test_follows_the_frontier_on_a_simulated_learner(self):
        """A learner whose skill grows with practice: the sampler's mean bucket should rise."""
        b = Buckets(tuple(f"b{k}" for k in range(5)), tuple(tuple(range(k * 50, k * 50 + 50)) for k in range(5)))
        s = AdaptiveSampler(b, batch_size=32, temperature=0.3, floor=0.02, seed=0)
        rng = np.random.default_rng(0)
        skill = 0.0
        bucket_of = b.bucket_of()
        early, late = [], []
        for step in range(200):
            s.set_step(step)
            rows = s.draw_batch()
            groups = []
            for row in rows:
                k = bucket_of[row]
                p = 1 / (1 + np.exp(-(skill - k) * 3))
                groups.append(rng.binomial(1, p, size=8).tolist())
                skill += 0.002 * float(np.std(groups[-1]) > 0)
            s.observe(rows, groups)
            (early if step < 20 else late if step >= 180 else []).append(s.metrics()["curriculum/mean_bucket"])
        assert np.mean(late) > np.mean(early) + 1.0


class TestSnapshot:
    @pytest.mark.parametrize(
        "make",
        [
            lambda b: UniformSampler(b, batch_size=5, seed=2),
            lambda b: ScheduleSampler(b, batch_size=5, total_steps=20, seed=2),
            lambda b: AdaptiveSampler(b, batch_size=5, seed=2),
        ],
    )
    def test_restore_continues_identically(self, make):
        a = make(_buckets())
        for step in range(3):
            a.set_step(step)
            rows = a.draw_batch()
            a.observe(rows, [[1, 0] if r % 2 else [1, 1] for r in rows])
        state = json.loads(json.dumps(a.snapshot()))
        b = make(_buckets())
        b.restore(state)
        for step in range(3, 6):
            a.set_step(step)
            b.set_step(step)
            ra, rb = a.draw_batch(), b.draw_batch()
            assert ra == rb
            a.observe(ra, [[1, 0]] * len(ra))
            b.observe(rb, [[1, 0]] * len(rb))
        assert a.metrics() == b.metrics()

    def test_restore_rejects_a_different_sampler(self):
        a = UniformSampler(_buckets(), batch_size=5)
        b = AdaptiveSampler(_buckets(), batch_size=5)
        with pytest.raises(ValueError, match="kind"):
            b.restore(a.snapshot())

    def test_restore_rejects_different_buckets(self):
        a = UniformSampler(_buckets((10, 20, 30)), batch_size=5)
        b = UniformSampler(_buckets((10, 20, 31)), batch_size=5)
        with pytest.raises(ValueError, match="buckets"):
            b.restore(a.snapshot())


def test_drawn_counts_follow_probabilities():
    s = ScheduleSampler(_buckets(), batch_size=1000, total_steps=10, schedule="step", floor=0.0)
    s.set_step(0)
    counts = Counter(s.buckets.bucket_of()[r] for r in s.draw_batch())
    assert counts == {0: 1000}
