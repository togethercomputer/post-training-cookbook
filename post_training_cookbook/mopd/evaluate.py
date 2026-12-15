"""Score a session on each domain's held-out rows with greedy decoding.

The fusion loop uses this for held-out monitoring, and the evaluation recipe uses it to fill the
model-by-domain table: base model, each expert and the MOPD student, all
scored on the same rows with the same prompts and the same metric.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from together.post_training import LoraConfig, ModelResourcesClient, SamplingParams, SessionClient

from post_training_cookbook.codecs.base import MessageCodec
from post_training_cookbook.datasets.registry import PromptExample
from post_training_cookbook.mopd.domains import Domain, load_splits, render_prompts
from post_training_cookbook.multi_lora import create_session_when_free
from post_training_cookbook.samples import make_prompt

__all__ = ["DomainEval", "evaluate_session", "evaluate_test_splits"]

_SAMPLE_CHUNK = 256


@dataclass
class DomainEval:
    """Greedy-decoding results of one session on one domain."""

    domain: str
    n: int
    accuracy: float
    mean_reward: float
    mean_response_tokens: float
    truncated_rate: float
    skipped_prompts: int
    records: list[dict[str, Any]]

    def summary(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if key != "records"}


def evaluate_session(
    session: SessionClient,
    codec: MessageCodec,
    domain: Domain,
    examples: Sequence[PromptExample],
    *,
    max_sample_tokens: int,
    skipped_prompts: int = 0,
    timeout: float | None = None,
) -> DomainEval:
    """Greedy-decode one completion per example on ``session``'s generator and score it.

    Accuracy uses the domain's ``compute_metric`` when it has one (Game of 24's strict check), else
    its ``compute_reward``; ``mean_reward`` always uses ``compute_reward``.
    """
    cfg = domain.dataset
    metric_fn = cfg.compute_metric or cfg.compute_reward
    kwargs = {"timeout": timeout} if timeout is not None else {}
    records: list[dict[str, Any]] = []
    for start in range(0, len(examples), _SAMPLE_CHUNK):
        chunk = examples[start : start + _SAMPLE_CHUNK]
        results = session.generator.sample_batch(
            [make_prompt(example.prompt_tokens) for example in chunk],
            num_samples=1,
            sampling_params=SamplingParams(max_tokens=max_sample_tokens, temperature=0.0),
            **kwargs,
        )
        for index, (example, result) in enumerate(zip(chunk, results, strict=True), start=start):
            sequence = result.sequences[0]
            tokens = [int(token) for token in sequence.tokens]
            response = codec.decode(tokens)
            records.append(
                {
                    "index": index,
                    "question": example.question,
                    "target": example.target,
                    "response": response,
                    "metric": float(metric_fn(response, example.target)),
                    "reward": float(cfg.compute_reward(response, example.target)),
                    "response_tokens": len(tokens),
                    "stop_reason": sequence.stop_reason,
                }
            )
    n = len(records)
    return DomainEval(
        domain=domain.name,
        n=n,
        accuracy=float(np.mean([r["metric"] for r in records])) if n else 0.0,
        mean_reward=float(np.mean([r["reward"] for r in records])) if n else 0.0,
        mean_response_tokens=float(np.mean([r["response_tokens"] for r in records])) if n else 0.0,
        truncated_rate=float(np.mean([r["stop_reason"] == "STOP_REASON_LENGTH" for r in records])) if n else 0.0,
        skipped_prompts=skipped_prompts,
        records=records,
    )


def evaluate_test_splits(
    resources: ModelResourcesClient,
    models: dict[str, str | None],
    domains: Sequence[Domain],
    codec: MessageCodec,
    *,
    lora_config: LoraConfig | None,
    out_dir: Path,
    max_prompt_length: int,
    max_model_length: int,
    max_sample_tokens: int,
    max_concurrent: int = 4,
    timeout: float | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Score several models on every domain's full test split, one session per model, on one resource.

    ``models`` maps a label to a *training* checkpoint ID, or to ``None`` for the base model (a
    fresh adapter). Up to ``max_concurrent`` sessions evaluate at once; keep it within the
    resource's session cap (a session refused as "at capacity" is retried for up to 20 min).
    Writes ``<out_dir>/<label>/<domain>.jsonl`` (plus ``.summary.json``) and ``<out_dir>/summary.json``,
    and returns ``{label: {domain: summary}}``.
    """
    rendered: dict[str, tuple[list[PromptExample], int]] = {}
    for domain in domains:
        _, test = load_splits(domain)
        rendered[domain.name] = render_prompts(
            domain, test, codec, max_prompt_length=max_prompt_length, max_model_length=max_model_length
        )

    def run_one(label: str, checkpoint_id: str | None) -> dict[str, dict[str, Any]]:
        session = create_session_when_free(
            resources,
            display_name=f"eval-{label}",
            resume_from_checkpoint_id=checkpoint_id,
            load_optimizer=False if checkpoint_id else None,
            lora_config=lora_config,
        )
        try:
            summaries: dict[str, dict[str, Any]] = {}
            for domain in domains:
                examples, skipped = rendered[domain.name]
                result = evaluate_session(
                    session,
                    codec,
                    domain,
                    examples,
                    max_sample_tokens=max_sample_tokens,
                    skipped_prompts=skipped,
                    timeout=timeout,
                )
                path = out_dir / label / f"{domain.name}.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("w", encoding="utf-8") as f:
                    for record in result.records:
                        f.write(json.dumps(record, default=str) + "\n")
                summary = result.summary()
                path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
                summaries[domain.name] = summary
                print(f"[eval] {label} {domain.name}: accuracy={result.accuracy:.3f} (n={result.n})", flush=True)
            return summaries
        finally:
            session.stop()

    with ThreadPoolExecutor(max_workers=max(1, min(max_concurrent, len(models)))) as pool:
        futures = {label: pool.submit(run_one, label, checkpoint_id) for label, checkpoint_id in models.items()}
        summaries = {label: future.result() for label, future in futures.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
    return summaries
