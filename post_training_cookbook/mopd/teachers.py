"""Teachers: frozen expert sessions that score the student's tokens.

A teacher is an ordinary LoRA session on the student's own model resource, started from the
expert's *training* checkpoint (on a resource with a trainer, a LoRA session can only start from
a training checkpoint). It never trains. Its only job is to return the log-probability it assigns
to each token of a student completion, teacher-forced on the student's exact tokens.

:func:`score_with_generator` reads those log-probabilities from the teacher's generator with
``prompt_logprobs=True``, the same inference engine that produced the student's sampling
log-probabilities, so the per-token difference measures the two policies rather than any numeric
gap between the trainer and the generator.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from together.post_training import LoraConfig, ModelResourcesClient, SamplingParams, SessionClient

from post_training_cookbook.multi_lora import create_session_when_free
from post_training_cookbook.samples import make_prompt

__all__ = ["score_domains", "score_with_generator", "teacher_sessions"]


def _stop(session: SessionClient) -> None:
    try:
        session.stop()
    except Exception as exc:  # noqa: BLE001 — teardown is best-effort; stopping the resource covers it
        print(f"[mopd] WARN stopping session {session.session_id}: {type(exc).__name__}: {exc}", flush=True)


@contextmanager
def teacher_sessions(
    resources: ModelResourcesClient,
    checkpoints: Mapping[str, str],
    *,
    lora_config: LoraConfig | None = None,
) -> Iterator[dict[str, SessionClient]]:
    """Open one frozen teacher session per domain (concurrently) and stop them all on exit.

    ``lora_config`` must match the one the experts trained with: a session doesn't inherit its LoRA
    rank and alpha from the checkpoint. ``load_optimizer=False`` skips the expert's optimizer state,
    which a teacher never uses. Several students can share the same teachers: hold this context once
    and call :func:`~post_training_cookbook.mopd.train.train_student` for each student.
    """
    teachers: dict[str, SessionClient] = {}
    try:
        with ThreadPoolExecutor(max_workers=max(len(checkpoints), 1)) as pool:
            futures = {
                name: pool.submit(
                    create_session_when_free,
                    resources,
                    display_name=f"teacher-{name}",
                    resume_from_checkpoint_id=checkpoint,
                    load_optimizer=False,
                    lora_config=lora_config,
                )
                for name, checkpoint in checkpoints.items()
            }
            errors = []
            for name, future in futures.items():
                try:
                    teachers[name] = future.result()
                except Exception as exc:  # noqa: BLE001 — stop the teachers that did open, then re-raise
                    errors.append(exc)
            if errors:
                raise errors[0]
        print("[mopd] teachers " + ", ".join(f"{n}={s.session_id}" for n, s in teachers.items()), flush=True)
        yield teachers
    finally:
        for session in teachers.values():
            _stop(session)


def score_with_generator(
    teacher: SessionClient,
    prompts: Sequence[Sequence[int]],
    completions: Sequence[Sequence[int]],
    *,
    timeout: float | None = None,
) -> list[list[float]]:
    """The teacher's log-probability of every completion token, from its generator.

    Sends each ``prompt + completion`` as one prompt with ``prompt_logprobs=True`` and
    ``max_tokens=1``. Entry ``i`` of ``prompt_logprobs`` is the log-probability of input token ``i``
    given the tokens before it, so the completion's scores are the entries from ``len(prompt)`` on.
    """
    inputs = []
    for index, (prompt, completion) in enumerate(zip(prompts, completions, strict=True)):
        if not prompt or not completion:
            raise ValueError(f"pair {index}: prompt and completion must both be non-empty")
        inputs.append(make_prompt(list(prompt) + list(completion)))
    kwargs = {"timeout": timeout} if timeout is not None else {}
    results = teacher.generator.sample_batch(
        inputs,
        num_samples=1,
        sampling_params=SamplingParams(max_tokens=1),
        prompt_logprobs=True,
        **kwargs,
    )
    scores: list[list[float]] = []
    for index, (prompt, completion, result) in enumerate(zip(prompts, completions, results, strict=True)):
        logprobs = result.prompt_logprobs
        expected = len(prompt) + len(completion)
        if logprobs is None or len(logprobs) != expected:
            got = None if logprobs is None else len(logprobs)
            raise RuntimeError(f"teacher returned {got} prompt logprobs for pair {index}, expected {expected}")
        scores.append([float(value) for value in logprobs[len(prompt) :]])
    return scores


def score_domains(
    teachers: Mapping[str, SessionClient],
    groups: Mapping[str, tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]]],
    *,
    timeout: float | None = None,
) -> dict[str, list[list[float]]]:
    """Score every domain's completions with its own teacher, all teachers at once."""
    with ThreadPoolExecutor(max_workers=max(len(groups), 1)) as pool:
        futures = {
            name: pool.submit(score_with_generator, teachers[name], prompts, completions, timeout=timeout)
            for name, (prompts, completions) in groups.items()
        }
        return {name: future.result() for name, future in futures.items()}
