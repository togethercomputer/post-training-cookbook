"""``CurriculumConfig``: which curriculum a GRPO run uses, set as ``GRPOConfig.curriculum``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from post_training_cookbook.curriculum.sampler import (
    AdaptiveSampler,
    Buckets,
    CurriculumSampler,
    ScheduleSampler,
    UniformSampler,
)

Policy = Literal["uniform", "schedule", "adaptive"]


@dataclass(frozen=True)
class CurriculumConfig:
    """How a GRPO run picks the difficulty bucket of each prompt.

    The dataset's ``bucket_fn`` and ``buckets`` define the buckets; this config picks the policy.
    Knobs belong to one policy each and are ignored by the others.

    - ``"uniform"``: no curriculum. ``weighting="rows"`` matches an ordinary shuffled run;
      ``"buckets"`` gives each bucket an equal share.
    - ``"schedule"``: fixed easy-to-hard schedule (``schedule``, ``sigma``, ``beta``, ``floor``).
      It spans the whole run unless ``schedule_steps`` is set.
    - ``"adaptive"``: learned from absolute advantages (``lr``, ``temperature``, ``floor``).

    See :mod:`post_training_cookbook.curriculum.sampler` for what each knob does.
    """

    policy: Policy = "adaptive"
    seed: int = 0
    floor: float = 0.05
    # uniform
    weighting: Literal["rows", "buckets"] = "rows"
    # schedule
    schedule: Literal["gaussian", "cosine", "step"] = "gaussian"
    sigma: float = 0.5
    beta: float = 0.5
    schedule_steps: int | None = None
    # adaptive
    lr: float = 0.5
    temperature: float = 0.3

    def __post_init__(self) -> None:
        """Reject an unknown policy."""
        if self.policy not in ("uniform", "schedule", "adaptive"):
            raise ValueError(f"policy must be 'uniform', 'schedule' or 'adaptive', got {self.policy!r}")

    def build(self, buckets: Buckets, *, batch_size: int, total_steps: int) -> CurriculumSampler:
        """Create the sampler for a run of ``total_steps`` steps of ``batch_size`` prompts."""
        if self.policy == "uniform":
            return UniformSampler(buckets, batch_size=batch_size, seed=self.seed, weighting=self.weighting)
        if self.policy == "schedule":
            return ScheduleSampler(
                buckets,
                batch_size=batch_size,
                total_steps=self.schedule_steps or total_steps,
                schedule=self.schedule,
                sigma=self.sigma,
                beta=self.beta,
                floor=self.floor,
                seed=self.seed,
            )
        return AdaptiveSampler(
            buckets,
            batch_size=batch_size,
            lr=self.lr,
            temperature=self.temperature,
            floor=self.floor,
            seed=self.seed,
        )
