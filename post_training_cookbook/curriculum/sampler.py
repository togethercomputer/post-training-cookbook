"""Curriculum samplers: choose which difficulty bucket each training prompt comes from.

A curriculum splits the training rows into *buckets* ordered from easy to hard (a dataset's own
difficulty label, or the base model's measured pass rate, see :mod:`post_training_cookbook.curriculum.difficulty`)
and decides, step by step, how many prompts to draw from each. Three policies:

- :class:`UniformSampler` draws rows without regard to difficulty. ``weighting="rows"`` is the
  standard GRPO shuffle (each bucket in proportion to its size); ``"buckets"`` gives every bucket the
  same share. This is the baseline every curriculum should beat.
- :class:`ScheduleSampler` moves a fixed, time-based distribution from the easy buckets to the hard
  ones (E2H Reasoner, Parashar et al., ICLR 2026, arXiv 2506.06632). ``"gaussian"`` centres a
  Gaussian on bucket ``(t/T)**beta * (K-1)``; ``"cosine"`` blends linear easy-first and hard-first
  weights with a cosine; ``"step"`` trains bucket ``k`` only during the ``k``-th slice of the run
  (the classic curriculum, which the paper shows forgets and overfits).
- :class:`AdaptiveSampler` learns the distribution online from the rollouts the run already makes
  (Self-Evolving Curriculum, Chen et al., arXiv 2505.14970). A bucket's reward is the mean absolute
  advantage of its groups, which is largest for prompts solved about half the time and zero for groups
  that are all right or all wrong. A per-bucket exponential moving average of that reward is turned
  into probabilities with a softmax.

Every sampler is deterministic given its seed, and :meth:`CurriculumSampler.snapshot` /
:meth:`CurriculumSampler.restore` carry its whole state (draw cursors, RNG, learned scores), so a run
resumed from a training checkpoint continues the same curriculum.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

__all__ = [
    "AdaptiveSampler",
    "Buckets",
    "CurriculumSampler",
    "ScheduleSampler",
    "UniformSampler",
]

_STATE_VERSION = 1


@dataclass(frozen=True)
class Buckets:
    """Training rows grouped by difficulty, easiest bucket first.

    ``rows[k]`` holds the dataset row indices of bucket ``names[k]``.
    """

    names: tuple[str, ...]
    rows: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        """Reject mismatched, duplicate or empty buckets."""
        if len(self.names) != len(self.rows):
            raise ValueError("names and rows must have the same length")
        if not self.names:
            raise ValueError("a curriculum needs at least one bucket")
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"bucket names must be unique: {self.names}")
        empty = [name for name, rows in zip(self.names, self.rows, strict=True) if not rows]
        if empty:
            raise ValueError(f"empty buckets: {empty}")

    @classmethod
    def from_labels(cls, labels: Sequence[str], order: Sequence[str]) -> Buckets:
        """Group row ``i`` under ``labels[i]``; ``order`` lists the bucket names from easy to hard.

        Raises:
            ValueError: If a label is not in ``order`` or a bucket in ``order`` gets no rows.
        """
        index = {name: k for k, name in enumerate(order)}
        unknown = sorted({label for label in labels if label not in index})
        if unknown:
            raise ValueError(f"labels not in the bucket order: {unknown}")
        rows: list[list[int]] = [[] for _ in order]
        for i, label in enumerate(labels):
            rows[index[label]].append(i)
        return cls(tuple(order), tuple(tuple(r) for r in rows))

    @property
    def sizes(self) -> np.ndarray:
        return np.array([len(r) for r in self.rows], dtype=float)

    def bucket_of(self) -> dict[int, int]:
        """Map each row index to its bucket number."""
        return {row: k for k, rows in enumerate(self.rows) for row in rows}


class CurriculumSampler(ABC):
    """Draws batches of row indices, one bucket choice per prompt.

    Within a bucket, rows are visited in a seeded random order without replacement, and the order is
    reshuffled each time the bucket is used up, so every row of a bucket is seen once before any is
    repeated. The training loop calls :meth:`set_step` before drawing and :meth:`observe` with each
    step's scored groups.
    """

    kind: str = "base"

    def __init__(self, buckets: Buckets, *, batch_size: int, seed: int = 0) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.buckets = buckets
        self.batch_size = batch_size
        self.seed = seed
        self.step = 0
        self._rng = np.random.default_rng(seed)
        self._orders = [self._rng.permutation(len(rows)).tolist() for rows in buckets.rows]
        self._cursors = [0] * len(buckets.names)
        self._passes = [0] * len(buckets.names)
        self._bucket_of = buckets.bucket_of()
        self._drawn = np.zeros(len(buckets.names), dtype=int)

    @abstractmethod
    def probabilities(self) -> np.ndarray:
        """The distribution over buckets for the current step (sums to 1)."""

    def set_step(self, step: int) -> None:
        """Tell the sampler which zero-indexed training step the next draws belong to."""
        self.step = step

    def draw_batch(self) -> list[int]:
        """Return ``batch_size`` row indices, choosing a bucket for each from :meth:`probabilities`."""
        probs = self.probabilities()
        choices = self._rng.choice(len(probs), size=self.batch_size, p=probs)
        return [self._next_row(int(k)) for k in choices]

    def observe(self, rows: Sequence[int], rewards: Sequence[Sequence[float]]) -> None:
        """Record the rewards of each drawn row's group. Static samplers ignore them."""

    def _next_row(self, k: int) -> int:
        if self._cursors[k] >= len(self._orders[k]):
            self._orders[k] = self._rng.permutation(len(self.buckets.rows[k])).tolist()
            self._cursors[k] = 0
            self._passes[k] += 1
        row = self.buckets.rows[k][self._orders[k][self._cursors[k]]]
        self._cursors[k] += 1
        self._drawn[k] += 1
        return row

    def metrics(self) -> dict[str, float]:
        """Per-bucket diagnostics for the step log: probability and how many prompts were drawn."""
        probs = self.probabilities()
        out: dict[str, float] = {}
        for k, name in enumerate(self.buckets.names):
            out[f"curriculum/prob/{name}"] = float(probs[k])
            out[f"curriculum/drawn/{name}"] = float(self._drawn[k])
        out["curriculum/mean_bucket"] = float(np.dot(probs, np.arange(len(probs))))
        return out

    def snapshot(self) -> dict[str, Any]:
        """JSON-serializable state for a training-checkpoint record."""
        return {
            "version": _STATE_VERSION,
            "kind": self.kind,
            "buckets": {name: len(rows) for name, rows in zip(self.buckets.names, self.buckets.rows, strict=True)},
            "batch_size": self.batch_size,
            "seed": self.seed,
            "step": self.step,
            "rng": self._rng.bit_generator.state,
            "orders": self._orders,
            "cursors": self._cursors,
            "passes": self._passes,
            "drawn": self._drawn.tolist(),
            "extra": self._extra_state(),
        }

    def restore(self, state: dict[str, Any]) -> None:
        """Resume from a :meth:`snapshot` taken by a sampler of the same kind, buckets and batch size."""
        expected = self.snapshot()
        for key in ("version", "kind", "buckets", "batch_size", "seed"):
            if state.get(key) != expected[key]:
                raise ValueError(
                    f"curriculum state {key}={state.get(key)!r} does not match this run's {expected[key]!r}; "
                    "the buckets, sampler and batch size must stay the same to continue a run"
                )
        self.step = state["step"]
        self._rng.bit_generator.state = state["rng"]
        self._orders = [list(o) for o in state["orders"]]
        self._cursors = list(state["cursors"])
        self._passes = list(state["passes"])
        self._drawn = np.array(state["drawn"], dtype=int)
        self._restore_extra(state["extra"])

    def _extra_state(self) -> dict[str, Any]:
        return {}

    def _restore_extra(self, extra: dict[str, Any]) -> None:
        del extra


class UniformSampler(CurriculumSampler):
    """No curriculum: ``"rows"`` samples buckets in proportion to their size, ``"buckets"`` equally."""

    kind = "uniform"

    def __init__(
        self,
        buckets: Buckets,
        *,
        batch_size: int,
        seed: int = 0,
        weighting: Literal["rows", "buckets"] = "rows",
    ) -> None:
        if weighting not in ("rows", "buckets"):
            raise ValueError(f"weighting must be 'rows' or 'buckets', got {weighting!r}")
        super().__init__(buckets, batch_size=batch_size, seed=seed)
        self.weighting = weighting

    def probabilities(self) -> np.ndarray:
        weights = self.buckets.sizes if self.weighting == "rows" else np.ones(len(self.buckets.names))
        return weights / weights.sum()


class ScheduleSampler(CurriculumSampler):
    """A fixed easy-to-hard schedule over ``total_steps`` (E2H Reasoner).

    Args:
        schedule: ``"gaussian"``, ``"cosine"`` or ``"step"``.
        total_steps: Steps the schedule spans; later steps stay on its final distribution.
        sigma: Gaussian width in buckets. Smaller is closer to ``"step"``.
        beta: Gaussian speed. The centre sits at bucket ``(t/T)**beta * (K-1)``, so ``beta < 1``
            leaves the easy buckets sooner and spends longer on the hard ones.
        floor: Probability every bucket keeps at every step, so earlier buckets are revisited
            (against forgetting) and later ones are seen early. ``K * floor`` must not exceed 1.
    """

    kind = "schedule"

    def __init__(
        self,
        buckets: Buckets,
        *,
        batch_size: int,
        total_steps: int,
        schedule: Literal["gaussian", "cosine", "step"] = "gaussian",
        sigma: float = 0.5,
        beta: float = 0.5,
        floor: float = 0.05,
        seed: int = 0,
    ) -> None:
        if schedule not in ("gaussian", "cosine", "step"):
            raise ValueError(f"schedule must be 'gaussian', 'cosine' or 'step', got {schedule!r}")
        if total_steps < 1:
            raise ValueError("total_steps must be >= 1")
        if sigma <= 0 or beta <= 0:
            raise ValueError("sigma and beta must be > 0")
        if floor < 0 or floor * len(buckets.names) > 1:
            raise ValueError("floor must be >= 0 and floor * num_buckets must not exceed 1")
        super().__init__(buckets, batch_size=batch_size, seed=seed)
        self.total_steps = total_steps
        self.schedule = schedule
        self.sigma = sigma
        self.beta = beta
        self.floor = floor

    def probabilities(self) -> np.ndarray:
        k = len(self.buckets.names)
        progress = min(self.step / self.total_steps, 1.0)
        idx = np.arange(k, dtype=float)
        if self.schedule == "gaussian":
            centre = progress**self.beta * (k - 1)
            base = np.exp(-((idx - centre) ** 2) / (2 * self.sigma**2))
        elif self.schedule == "cosine":
            alpha = 0.5 * (1 + math.cos(math.pi * progress))
            base = alpha * (k - idx) + (1 - alpha) * (idx + 1)
        else:
            base = np.zeros(k)
            base[min(int(progress * k), k - 1)] = 1.0
        base = base / base.sum()
        return self.floor + (1 - k * self.floor) * base


class AdaptiveSampler(CurriculumSampler):
    """Learn the bucket distribution from absolute advantages (Self-Evolving Curriculum).

    After each step, a sampled bucket's reward is the mean over its groups of the mean absolute
    group-relative advantage ``|r - mean(r)|``; a group with identical rewards (all right or all
    wrong) scores 0. Each sampled bucket's score moves toward its reward,
    ``score <- (1 - lr) * score + lr * reward``. Buckets not sampled in a step keep their score.
    Probabilities are a softmax of the scores divided by the largest score (so ``temperature`` does
    not depend on the reward scale), mixed with a uniform floor:
    ``p = floor + (1 - K * floor) * softmax(score / max(score) / temperature)``.

    For binary rewards the expected group score at pass rate ``p`` is ``(1 - 1/g) * 2 p (1 - p)`` for
    groups of ``g``, largest at ``p = 0.5``, so the sampler concentrates on buckets the policy
    currently solves about half the time and follows them as the policy improves.

    Args:
        lr: Weight of the newest reward in a bucket's moving average.
        temperature: Softmax temperature on the max-normalized scores. Lower is greedier.
        floor: Probability every bucket keeps, so a bucket whose score is stale is re-measured.
        initial_score: Score before a bucket is first sampled. The default (``None``) uses each
            bucket's first observed reward, so no bucket is favoured before it has been measured.
    """

    kind = "adaptive"

    def __init__(
        self,
        buckets: Buckets,
        *,
        batch_size: int,
        lr: float = 0.5,
        temperature: float = 0.3,
        floor: float = 0.05,
        initial_score: float | None = None,
        seed: int = 0,
    ) -> None:
        if not 0 < lr <= 1:
            raise ValueError("lr must be in (0, 1]")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        if floor < 0 or floor * len(buckets.names) > 1:
            raise ValueError("floor must be >= 0 and floor * num_buckets must not exceed 1")
        super().__init__(buckets, batch_size=batch_size, seed=seed)
        self.lr = lr
        self.temperature = temperature
        self.floor = floor
        self.initial_score = initial_score
        k = len(buckets.names)
        self._scores = np.full(k, np.nan if initial_score is None else float(initial_score))
        self._pass_rate = np.full(k, np.nan)

    def probabilities(self) -> np.ndarray:
        k = len(self.buckets.names)
        scores = self._scores
        if np.all(np.isnan(scores)):
            return np.full(k, 1.0 / k)
        # Unmeasured buckets borrow the best measured score, so each gets tried early.
        filled = np.where(np.isnan(scores), np.nanmax(scores), scores)
        top = filled.max()
        if top <= 0:
            return np.full(k, 1.0 / k)
        logits = filled / top / self.temperature
        soft = np.exp(logits - logits.max())
        soft = soft / soft.sum()
        return self.floor + (1 - k * self.floor) * soft

    def observe(self, rows: Sequence[int], rewards: Sequence[Sequence[float]]) -> None:
        per_bucket: dict[int, list[float]] = {}
        passes: dict[int, list[float]] = {}
        for row, group in zip(rows, rewards, strict=True):
            if not group:
                continue
            k = self._bucket_of[row]
            arr = np.asarray(group, dtype=float)
            per_bucket.setdefault(k, []).append(float(np.mean(np.abs(arr - arr.mean()))))
            passes.setdefault(k, []).append(float(arr.mean()))
        for k, values in per_bucket.items():
            reward = float(np.mean(values))
            old = self._scores[k]
            self._scores[k] = reward if np.isnan(old) else (1 - self.lr) * old + self.lr * reward
            rate = float(np.mean(passes[k]))
            old_rate = self._pass_rate[k]
            self._pass_rate[k] = rate if np.isnan(old_rate) else (1 - self.lr) * old_rate + self.lr * rate

    def metrics(self) -> dict[str, float]:
        out = super().metrics()
        for k, name in enumerate(self.buckets.names):
            if not np.isnan(self._scores[k]):
                out[f"curriculum/score/{name}"] = float(self._scores[k])
                out[f"curriculum/reward_mean/{name}"] = float(self._pass_rate[k])
        return out

    def _extra_state(self) -> dict[str, Any]:
        return {
            "scores": [None if np.isnan(s) else float(s) for s in self._scores],
            "pass_rate": [None if np.isnan(s) else float(s) for s in self._pass_rate],
        }

    def _restore_extra(self, extra: dict[str, Any]) -> None:
        self._scores = np.array([np.nan if s is None else s for s in extra["scores"]], dtype=float)
        self._pass_rate = np.array([np.nan if s is None else s for s in extra["pass_rate"]], dtype=float)
