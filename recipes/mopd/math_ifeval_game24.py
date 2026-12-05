"""Multi-teacher on-policy distillation (MOPD) comparing two student learning rates on one model resource.

A single GRPO run on several domains lets them compete for the same updates. MOPD trains one
expert per domain instead, then distills them into student models: each student answers prompts
from every domain, and each answer is scored token by token by the expert for that prompt's domain.
Every expert, teacher and student is a LoRA session on the same Qwen3.8-27B resource (3 frozen
teachers + 2 concurrent students = 5 sessions, matching Qwen3.8-27B's session cap).

1. Experts: one GRPO expert each for math (DeepMath-103K), instruction following (AllenAI
   RLVR-IFEval) and Game of 24, trained concurrently. Each saves a training checkpoint every 10
   steps and at the end.
2. Fusion: one frozen teacher session per domain, shared by two concurrent student sessions at
   different learning rates (`STUDENT_LEARNING_RATES`). Each step a student samples 4 answers to
   16 prompts per domain, the routed teacher scores every token with ``prompt_logprobs``, and the
   student trains on the per-token reverse KL with the importance-sampling loss, each token's
   advantage clipped to ±5.
3. Evaluation: base model, every expert, and every student on each domain's held-out test split
   (500 / 464 / 362 prompts), greedy.

Requires TOGETHER_API_KEY. The resource is stopped when the script exits, even on error.

Run: uv run python recipes/mopd/math_ifeval_game24.py
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from together.post_training import LoraConfig

from post_training_cookbook.codecs import get_codec
from post_training_cookbook.grpo.config import GRPOConfig
from post_training_cookbook.mopd.config import MOPDConfig
from post_training_cookbook.mopd.domains import default_domains
from post_training_cookbook.mopd.evaluate import evaluate_test_splits
from post_training_cookbook.mopd.experts import expert_configs, train_experts
from post_training_cookbook.mopd.train import teacher_sessions, train_student
from post_training_cookbook.multi_lora import model_resource

load_dotenv(override=True)

MODEL = "Qwen/Qwen3.8-27B"
RUN_PREFIX = "mopd"
RUN_STAMP = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
RUNS_ROOT = Path("runs") / f"{RUN_PREFIX}-{RUN_STAMP}"
WANDB_PROJECT = os.environ.get("WANDB_PROJECT")
WANDB_GROUP = f"{RUN_PREFIX}-{RUN_STAMP}"
# Teachers are started from the experts' checkpoints, and a session doesn't inherit its LoRA
# settings from a checkpoint, so experts and teachers must share these.
LORA_RANK, LORA_ALPHA = 32, 64
MAX_MODEL_LENGTH, MAX_PROMPT_LENGTH, MAX_SAMPLE_TOKENS = 4096, 1024, 2048
# Two student LRs trained concurrently against the same 3 frozen teachers (5 sessions total).
STUDENT_LEARNING_RATES = (5e-5, 2e-4)

# math (DeepMath-103K), ifeval (RLVR-IFEval) and game24, zero-shot, with disjoint train/test splits.
DOMAINS = default_domains()

expert = GRPOConfig(
    model=MODEL,
    num_steps=50,
    batch_size=16,
    group_size=8,
    learning_rate=5e-5,
    temperature=1.0,
    # Re-draw prompts whose 8 answers all scored the same: 70% of the base model's IFEval groups did.
    max_sampling_attempts=2,
    max_model_length=MAX_MODEL_LENGTH,
    max_prompt_length=MAX_PROMPT_LENGTH,
    max_sample_tokens=MAX_SAMPLE_TOKENS,
    # Thinking off in every stage keeps answers short; experts, student and evaluation must match.
    enable_thinking=False,
    lora_rank=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    num_val_examples=100,
    validation_interval=10,
    # A stuck operation raises after 20 min instead of waiting the 2 h default.
    timeout=1200.0,
    wandb_project=WANDB_PROJECT,
    wandb_group=WANDB_GROUP,
)


def student_config(
    model_resources_id: str,
    teacher_checkpoints: dict[str, str],
    *,
    learning_rate: float,
    label: str,
) -> MOPDConfig:
    return MOPDConfig(
        model_resources_id=model_resources_id,
        teacher_checkpoints=teacher_checkpoints,
        lora_rank=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        teacher_lora_rank=LORA_RANK,
        teacher_lora_alpha=LORA_ALPHA,
        num_steps=50,
        prompts_per_domain=16,
        samples_per_prompt=4,
        learning_rate=learning_rate,
        max_model_length=MAX_MODEL_LENGTH,
        max_prompt_length=MAX_PROMPT_LENGTH,
        max_sample_tokens=MAX_SAMPLE_TOKENS,
        enable_thinking=False,
        eval_interval=10,
        timeout=1200.0,
        run_dir=str(RUNS_ROOT / f"{RUN_PREFIX}-{label}"),
        wandb_project=WANDB_PROJECT,
        wandb_group=WANDB_GROUP,
        wandb_run_name=f"{RUN_PREFIX}-{label}",
    )


if __name__ == "__main__":
    # One generator replica is enough: the sessions' training steps queue on the shared trainer,
    # and that, not sampling, sets the pace. On exit the resource is stopped with force=True.
    with model_resource(model=MODEL, num_generator_replicas=1) as resources:
        rid = resources.model_resources_id

        # 1. One expert per domain, one session each, concurrently.
        configs = expert_configs(
            DOMAINS, expert, model_resources_id=rid, run_prefix=RUN_PREFIX, checkpoint_interval=10, runs_root=RUNS_ROOT
        )
        experts = train_experts(configs, runs_root=RUNS_ROOT)
        failed = {name: run.error for name, run in experts.items() if run.error or not run.training_checkpoint_id}
        if failed:
            raise SystemExit(f"expert runs failed: {failed}")
        teachers = {domain.name: experts[domain.name].training_checkpoint_id for domain in DOMAINS}

        # 2. Fusion: open the 3 frozen teachers once, then distill both students concurrently.
        student_cfgs = {
            (label := f"student-lr{lr:.0e}"): student_config(rid, teachers, learning_rate=lr, label=label)
            for lr in STUDENT_LEARNING_RATES
        }
        with teacher_sessions(resources, next(iter(student_cfgs.values()))) as teacher_map:
            with ThreadPoolExecutor(max_workers=len(student_cfgs)) as pool:
                futures = {
                    label: pool.submit(train_student, cfg, DOMAINS, resources, teacher_map)
                    for label, cfg in student_cfgs.items()
                }
                students = {}
                student_errors = {}
                for label, future in futures.items():
                    if (exc := future.exception()) is not None:
                        student_errors[label] = f"{type(exc).__name__}: {exc}"
                    else:
                        students[label] = future.result()
        if student_errors:
            print(f"[mopd] student runs failed: {student_errors}", flush=True)
        if not students:
            raise SystemExit(f"all student runs failed: {student_errors}")

        # 3. Every model on every domain's test split.
        eval_dir = RUNS_ROOT / f"{RUN_PREFIX}-eval"
        models = {
            "base": None,
            **teachers,
            **{label: result.training_checkpoint_id for label, result in students.items()},
        }
        summaries = evaluate_test_splits(
            resources,
            models,
            DOMAINS,
            get_codec(MODEL, enable_thinking=False),
            lora_config=LoraConfig(rank=LORA_RANK, alpha=LORA_ALPHA),
            out_dir=eval_dir,
            max_prompt_length=MAX_PROMPT_LENGTH,
            max_model_length=MAX_MODEL_LENGTH,
            max_sample_tokens=MAX_SAMPLE_TOKENS,
        )

    (eval_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
    col = max(10, *(len(label) for label in summaries)) + 2
    print(f"\n{'model':<{col}}" + "".join(f"{d.name:>10}" for d in DOMAINS))
    for label, by_domain in summaries.items():
        print(f"{label:<{col}}" + "".join(f"{by_domain[d.name]['accuracy']:>10.3f}" for d in DOMAINS))
    for label, result in students.items():
        print(f"{label}: artifacts={result.run_dir}; inference checkpoint={result.inference_checkpoint_id}")
