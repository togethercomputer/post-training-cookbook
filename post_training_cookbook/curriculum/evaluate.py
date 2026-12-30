"""Score trained checkpoints per difficulty bucket on the same held-out items, for a paired comparison.

Curriculum effects are a few points per level, about the size of the noise in a small validation set.
:func:`evaluate_checkpoints` makes the comparison fair and measurable: every model answers the *same*
rows, each several times at the training temperature, so arm A and arm B can be compared item by item
and a difference can be tested by resampling items (:func:`paired_difference`).

Each model is loaded into a fresh session on an existing resource (weights only), sampled, and stopped,
at most ``concurrency`` at a time, so the resource needs that many free session slots.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from together.post_training import LoraConfig, ModelResourcesClient, SamplingParams

from post_training_cookbook.codecs.base import MessageCodec
from post_training_cookbook.datasets.registry import DatasetConfig, build_prompt_example
from post_training_cookbook.multi_lora import create_session_when_free
from post_training_cookbook.samples import make_prompt

__all__ = ["BucketEval", "evaluate_checkpoints", "paired_difference"]


@dataclass
class BucketEval:
    """One model's results: pass@1 per bucket, and each item's pass rate over its samples (in row order)."""

    model: str
    checkpoint_id: str | None
    pass_at_1: dict[str, float]
    item_pass: dict[str, list[float]] = field(repr=False)
    mean_tokens: dict[str, float] = field(repr=False)
    truncated: dict[str, float] = field(repr=False)


def evaluate_checkpoints(
    resources: ModelResourcesClient,
    models: Mapping[str, str | None],
    rows: Sequence[Mapping[str, Any]],
    ds_cfg: DatasetConfig,
    codec: MessageCodec,
    *,
    lora_config: LoraConfig,
    max_sample_tokens: int,
    max_prompt_length: int,
    max_model_length: int,
    samples_per_item: int = 4,
    temperature: float = 1.0,
    concurrency: int = 3,
    chunk_size: int = 64,
    out_dir: Path | None = None,
    timeout: float = 3600.0,
) -> dict[str, BucketEval]:
    """Sample every row ``samples_per_item`` times with each model and report pass@1 per bucket.

    Args:
        resources: The model resource to open evaluation sessions on.
        models: Label -> training checkpoint ID, or ``None`` for the untrained base model.
        rows: Held-out rows; the bucket of each comes from ``ds_cfg.bucket_fn``.
        ds_cfg: Prompt format, metric (``compute_metric`` or else ``compute_reward``) and buckets.
        codec: The base model's codec, with the thinking setting used in training.
        lora_config: Must match the checkpoints' LoRA rank and alpha.
        max_sample_tokens: Token budget per answer, as in training.
        max_prompt_length: Longest prompt to accept, as in training.
        max_model_length: Prompt plus answer limit, as in training.
        samples_per_item: Answers per row; pass@1 averages them.
        temperature: Sampling temperature, as in training.
        concurrency: Models evaluated at once; each holds one session slot.
        chunk_size: Rows per sampling request.
        out_dir: When set, each model's results are written to ``<out_dir>/<label>.json`` as they finish.
        timeout: Per sampling request, in seconds.
    """
    if ds_cfg.bucket_fn is None:
        raise ValueError("evaluate_checkpoints needs ds_cfg.bucket_fn to group rows by bucket")
    metric = ds_cfg.compute_metric or ds_cfg.compute_reward
    examples = [
        build_prompt_example(
            row, ds_cfg, codec, max_prompt_length=max_prompt_length, max_model_length=max_model_length
        )
        for row in rows
    ]
    buckets = [ds_cfg.bucket_fn(row) for row in rows]
    order = list(dict.fromkeys(buckets))
    params = SamplingParams(max_tokens=max_sample_tokens, temperature=temperature)

    def evaluate(label: str) -> BucketEval:
        checkpoint = models[label]
        kwargs = {"resume_from_checkpoint_id": checkpoint, "load_optimizer": False} if checkpoint else {}
        session = create_session_when_free(resources, display_name=f"eval-{label}", lora_config=lora_config, **kwargs)
        scores: list[list[float]] = []
        lengths: list[list[int]] = []
        truncated: list[list[bool]] = []
        try:
            for start in range(0, len(examples), chunk_size):
                chunk = examples[start : start + chunk_size]
                results = session.generator.sample_batch(
                    [make_prompt(e.prompt_tokens) for e in chunk],
                    num_samples=samples_per_item,
                    sampling_params=params,
                    timeout=timeout,
                )
                for example, result in zip(chunk, results, strict=True):
                    tokens = [[int(t) for t in seq.tokens or []] for seq in result.sequences]
                    scores.append([float(metric(codec.decode(t), example.target)) for t in tokens])
                    lengths.append([len(t) for t in tokens])
                    truncated.append([seq.stop_reason == "STOP_REASON_LENGTH" for seq in result.sequences])
                print(f"  [eval {label}] {len(scores)}/{len(examples)} rows", flush=True)
        finally:
            session.stop()
        result = BucketEval(
            model=label, checkpoint_id=checkpoint, pass_at_1={}, item_pass={}, mean_tokens={}, truncated={}
        )
        for bucket in order:
            idx = [i for i, b in enumerate(buckets) if b == bucket]
            result.item_pass[bucket] = [float(np.mean(scores[i])) for i in idx]
            result.pass_at_1[bucket] = float(np.mean(result.item_pass[bucket]))
            result.mean_tokens[bucket] = float(np.mean([n for i in idx for n in lengths[i]]))
            result.truncated[bucket] = float(np.mean([t for i in idx for t in truncated[i]]))
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{label}.json").write_text(json.dumps(result.__dict__, indent=2))
        print(f"[eval {label}] " + "  ".join(f"{b}={result.pass_at_1[b]:.3f}" for b in order), flush=True)
        return result

    results: dict[str, BucketEval] = {}
    errors: dict[str, BaseException] = {}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(evaluate, label): label for label in models}
        for future in as_completed(futures):
            label = futures[future]
            try:
                results[label] = future.result()
            except Exception as exc:  # noqa: BLE001 - finish the other models, then report
                errors[label] = exc
    if errors:
        raise RuntimeError(f"evaluation failed for {sorted(errors)}: {errors}")
    return {label: results[label] for label in models}


def paired_difference(
    a: Sequence[float], b: Sequence[float], *, iterations: int = 10_000, seed: int = 0
) -> tuple[float, float, float, float]:
    """Mean of ``a - b`` over items, its 95% bootstrap interval, and a two-sided bootstrap p-value.

    ``a`` and ``b`` are per-item pass rates of two models on the same items, in the same order.
    """
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if diff.size == 0:
        raise ValueError("no items to compare")
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, diff.size, size=(iterations, diff.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    p_value = min(1.0, 2 * min(float((means <= 0).mean()), float((means >= 0).mean())))
    return float(diff.mean()), float(low), float(high), p_value
