#!/usr/bin/env python3
"""
GRPO training for the Countdown game on Aurora and Sunspot (Intel XPU).

Trains a causal LM to solve Countdown-style arithmetic puzzles using Group
Relative Policy Optimization (GRPO). Given a target integer and a set of
numbers, the model learns to produce an arithmetic expression equal to the
target.

A single TinyZero-style reward function scores each completion:
  0.0  — no <answer> tags found
  0.1  — valid format but wrong answer or wrong numbers
  1.0  — correct answer using exactly the provided numbers

Supports FSDP2 (default), DDP (--no_fsdp, for smaller models), and optional
vLLM colocate generation (--use_vllm).
"""

import os
import json
import random
import argparse
import importlib.util

try:
    from mpi4py import MPI
except ImportError:
    pass

import torch
import datasets
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer

from countdown_rewards import countdown_reward

# Operators the generated puzzles may use. Division is only ever applied
# where it is exact, so every target stays a whole number.
DEFAULT_OPS = "+-*/"


def parse_args():
    p = argparse.ArgumentParser(description="Countdown GRPO on Aurora (Intel XPU)")
    p.add_argument("--model_id", required=True)
    p.add_argument("--output_dir", default="./output/GRPO")
    p.add_argument("--dataset", type=str, default=None,
                   help="Path to countdown JSONL file (if omitted, generates synthetic data)")
    p.add_argument("--num_samples", type=int, default=5000,
                   help="Number of synthetic samples when no dataset is provided")
    p.add_argument("--min_numbers", type=int, default=3,
                   help="Fewest numbers in a generated puzzle.")
    p.add_argument("--max_numbers", type=int, default=5,
                   help="Most numbers in a generated puzzle. More numbers means "
                        "more ways to combine them and a longer search.")
    p.add_argument("--ops", type=str, default=DEFAULT_OPS,
                   help="Operators the puzzle may use, as one string. Division "
                        "is only ever applied where it is exact, so targets "
                        "stay integers. Use '+-*' for the easier variant.")
    p.add_argument("--data_seed", type=int, default=42,
                   help="Seed for synthetic puzzle generation. Must match across "
                        "ranks: every rank builds the dataset itself and the "
                        "sampler assumes they are identical.")
    p.add_argument("--eval_data_seed", type=int, default=None,
                   help="Seed for the held-out puzzles, drawn from a stream "
                        "independent of the training one so num_samples and "
                        "num_eval_samples can be set without disturbing each "
                        "other. Defaults to data_seed + 1.")
    p.add_argument("--num_eval_samples", type=int, default=96,
                   help="Held-out puzzles for periodic validation; 0 disables it. "
                        "Must satisfy the TRL constraint that "
                        "per_device_eval_batch_size * world_size is divisible by "
                        "num_generations.")
    p.add_argument("--eval_steps", type=int, default=5,
                   help="Run validation every N optimizer steps.")
    p.add_argument("--per_device_eval_batch_size", type=int, default=0,
                   help="Rows (completions, not prompts) each rank handles per "
                        "validation batch; 0 means use --batch_size. One batch "
                        "holds this * world / num_generations_eval "
                        "prompts, and num_eval_samples should be at least that "
                        "or some ranks idle. Lower this, not num_eval_samples, "
                        "when scaling to many nodes.")
    p.add_argument("--num_generations_eval", type=int, default=1,
                   help="Completions per held-out prompt. Validation cost is "
                        "num_eval_samples * this, so it is the knob that makes "
                        "eval cheaper (per_device_eval_batch_size only changes "
                        "how the same work is chunked). Completions within a "
                        "prompt are correlated, so prompts, not completions, "
                        "set the error on the mean.")

    # GRPO hyperparams
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--max_completion_length", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.0,
                   help="KL coefficient (0 = no reference model, saves memory)")
    p.add_argument("--loss_type", type=str, default="grpo",
                   choices=["grpo", "dapo", "dr_grpo", "bnpo"])
    p.add_argument("--num_iterations", type=int, default=2)
    p.add_argument("--epsilon", type=float, default=0.2)
    p.add_argument("--scale_rewards", type=str, default="group",
                   choices=["group", "batch", "none"])
    p.add_argument("--reward_weights", type=float, nargs="+", default=None,
                   help="Weights for [format, usage, value] reward functions")

    # Training schedule
    p.add_argument("--max_steps", type=int, default=400)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--warmup_steps", type=int, default=50)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--lr_scheduler", type=str, default="linear")
    # Gradient-norm clipping, not the PPO ratio clipping that --epsilon controls.
    # Exposed because `_clip_grad_norm` runs after `training_step` returns, so its
    # cost falls outside `step_time` and into the unattributed residual; setting
    # this to 0 is the cheapest test of how much of that residual it owns.
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    # Distribution strategy
    p.add_argument("--no_fsdp", action="store_true",
                   help="Use DDP instead of FSDP. Recommended for 1.7B on Aurora.")
    p.add_argument("--fsdp_transformer_layer_cls", type=str, default="LlamaDecoderLayer")

    # Generation backend
    p.add_argument("--use_vllm", action="store_true",
                   help="Generate rollouts with vLLM colocated on the training tiles "
                        "instead of model.generate(). Roughly 2x faster per step.")
    p.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.3)
    p.add_argument("--vllm_tensor_parallel_size", type=int, default=1)
    p.add_argument("--vllm_max_model_length", type=int, default=None)

    # Checkpointing / logging
    p.add_argument("--save_steps", type=int, default=100)
    p.add_argument("--save_limit", type=int, default=5)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--log_completions", action="store_true")
    p.add_argument("--num_workers", type=int, default=0)

    return p.parse_args()


def _make_prompt(target: int, numbers: list[int], ops: str) -> list[dict]:
    shown = ", ".join(ops)
    exact = (" Division must come out exact, with no remainder."
             if "/" in ops else "")
    content = (
        f"Using the numbers {numbers}, create an equation that equals {target}. "
        f"You can use basic arithmetic operations ({shown}) and each number can "
        f"only be used once.{exact} "
        "Show your work in <think> </think> tags. And return the final answer in "
        "<answer> </answer> tags, for example <answer> (1 + 2) * 3 </answer>."
    )
    return [{"role": "user", "content": content}]


def _combine(a_val, a_expr, b_val, b_expr, op):
    """Apply op, or return None if it would leave integer arithmetic."""
    if op == "+":
        return a_val + b_val, f"({a_expr} + {b_expr})"
    if op == "-":
        return a_val - b_val, f"({a_expr} - {b_expr})"
    if op == "*":
        return a_val * b_val, f"({a_expr} * {b_expr})"
    if op == "/":
        # Countdown requires exact division: a fractional intermediate makes the
        # target non-integer and the puzzle unsolvable as posed.
        if b_val == 0 or a_val % b_val != 0:
            return None
        return a_val // b_val, f"({a_expr} / {b_expr})"
    raise ValueError(f"Unsupported op: {op}")


def _build_instance(rng, min_n=3, max_n=5, ops=DEFAULT_OPS, min_val=1, max_val=50,
                    min_target=1, max_target=999, max_attempts=1000):
    oplist = list(ops)
    for _ in range(max_attempts):
        n = rng.randint(min_n, max_n)
        numbers = [rng.randint(min_val, max_val) for _ in range(n)]
        working = [(v, str(v)) for v in numbers]
        ok = True
        while len(working) > 1:
            i, j = sorted(rng.sample(range(len(working)), 2), reverse=True)
            left, right = working.pop(i), working.pop(j)
            a, b = (left, right) if rng.random() < 0.5 else (right, left)
            # Try operators in random order and keep the first that stays
            # integral; picking blindly would reject most draws once "/" is in
            # the set, because exact division is rare.
            combined = None
            for op in rng.sample(oplist, len(oplist)):
                combined = _combine(a[0], a[1], b[0], b[1], op)
                if combined is not None:
                    break
            if combined is None:
                ok = False
                break
            working.append(combined)
        if not ok:
            continue
        target, solution = working[0]
        if min_target <= target <= max_target:
            return {
                "prompt": _make_prompt(target, numbers, ops),
                "target": target,
                "numbers": numbers,
                "solution": solution,
            }
    raise RuntimeError(f"Failed after {max_attempts} attempts")


def load_synthetic_dataset(num_samples: int, seed: int, min_n=3, max_n=5,
                           ops=DEFAULT_OPS):
    """Build `num_samples` puzzles from a private stream seeded by `seed`.

    The stream is local to this call, so the result depends on (seed, length)
    and nothing else -- two datasets built here cannot perturb each other, and
    a shorter one is a prefix of a longer one at the same seed.
    """
    rng = random.Random(seed)
    rows = [_build_instance(rng, min_n=min_n, max_n=max_n, ops=ops)
            for _ in range(num_samples)]
    return datasets.Dataset.from_list(rows)


def _puzzle_keys(ds):
    """Identity of a puzzle: its target and its multiset of numbers."""
    return {(r["target"], tuple(sorted(r["numbers"]))) for r in ds}


def load_jsonl_dataset(path: str):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not all(k in obj for k in ("target", "numbers")):
                continue
            prompt = obj.get("prompt")
            if isinstance(prompt, str):
                prompt = [{"role": "user", "content": prompt}]
            elif not prompt:
                prompt = _make_prompt(obj["target"], obj["numbers"])
            rows.append({
                "prompt": prompt,
                "target": int(obj["target"]),
                "numbers": [int(x) for x in obj["numbers"]],
            })
    return datasets.Dataset.from_list(rows)


def untie_embeddings(model, rank: int) -> bool:
    """Give `lm_head` its own copy of the embedding matrix.

    accelerate >= 1.14 shards `embed_tokens` in a tail FSDP unit but leaves
    `lm_head` to the root unit. When the two share one tensor, that tensor is
    owned by two FSDP groups and FSDP2 refuses to run:

        ValueError: Parameter 'model.embed_tokens.weight' is shared with a
        parameter already managed by another FSDP group.

    The carve-out is unconditional, so no `fsdp_config` setting avoids it.
    Untying is lossless for checkpoints that store both tensors identically
    (Qwen3 does), but it does make the two matrices train independently.
    """
    inp = model.get_input_embeddings()
    out = model.get_output_embeddings()
    if inp is None or out is None or out.weight is not inp.weight:
        return False

    out.weight = torch.nn.Parameter(inp.weight.detach().clone())
    model.config.tie_word_embeddings = False
    # accelerate calls model.tie_weights() during FSDP setup; without this it
    # would undo the clone.
    model._tied_weights_keys = {}

    if rank == 0:
        print(f"[Untie] lm_head now independent of embed_tokens "
              f"({tuple(out.weight.shape)}, {out.weight.dtype})", flush=True)
    return True


def load_model(model_id: str, rank: int, dtype=torch.bfloat16):
    # Every rank loads the full checkpoint onto CPU. Loading only on rank 0 and
    # leaving the others on meta saves host memory, but accelerate's FSDP2 path
    # moves buffers to device before materializing them and dies on
    # "Cannot copy out of meta tensor". At the model sizes here 12 ranks of
    # bf16 weights fit in node memory comfortably.
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, attn_implementation="sdpa",
        low_cpu_mem_usage=True, device_map="cpu",
    )
    model.config.use_cache = False
    untie_embeddings(model, rank)
    if rank == 0:
        n = sum(p.numel() for p in model.parameters()) / 1e9
        print(f"[Rank 0] Loaded {n:.1f}B params", flush=True)
    return model


def make_fsdp_kwargs(transformer_layer_cls: str = "LlamaDecoderLayer") -> dict:
    return {
        "fsdp": "full_shard auto_wrap",
        "fsdp_config": {
            "fsdp_version": 2,
            "transformer_layer_cls_to_wrap": transformer_layer_cls,
            "activation_checkpointing": True,
        },
    }


def main():
    args = parse_args()

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_main = (rank == 0)

    # ── Dataset ──────────────────────────────────────────────────────────────
    eval_dataset = None
    if args.dataset is not None:
        dataset = load_jsonl_dataset(args.dataset)
        if is_main:
            print(f"[Dataset] JSONL {len(dataset):,} samples from {args.dataset} "
                  f"(no validation split — supply your own)", flush=True)
    else:
        # Every rank builds the dataset independently and the distributed
        # sampler then partitions it by index, so the ranks must agree on what
        # index i is. Unseeded, each rank seeds `random` from OS entropy and
        # builds a different set of puzzles. Seeding also makes a run
        # reproducible, which is what lets two generation backends be compared.
        # Two independent seeded streams, one per split. Each set is a function
        # of its own (seed, length) alone, so the training and held-out sizes
        # can be chosen separately: changing one does not re-draw the other.
        # A single stream split by index cannot do this -- there, enlarging the
        # held-out set shifts every training draw behind it.
        # Every rank runs this identically, which is what lets the distributed
        # sampler assume all ranks agree on what index i is.
        eval_seed = (args.data_seed + 1 if args.eval_data_seed is None
                     else args.eval_data_seed)
        dataset = load_synthetic_dataset(
            args.num_samples, seed=args.data_seed,
            min_n=args.min_numbers, max_n=args.max_numbers, ops=args.ops)
        if args.num_eval_samples > 0:
            eval_dataset = load_synthetic_dataset(
                args.num_eval_samples, seed=eval_seed,
                min_n=args.min_numbers, max_n=args.max_numbers, ops=args.ops)
        if is_main:
            # Independent streams can coin the same puzzle twice, and so could
            # the single stream this replaced -- distinct draws were never
            # distinct puzzles. Report the leak rather than imply there is none.
            leak = (len(_puzzle_keys(eval_dataset) & _puzzle_keys(dataset))
                    if eval_dataset is not None else 0)
            print(f"[Dataset] Synthetic {len(dataset):,} train "
                  f"(seed {args.data_seed}) + "
                  f"{len(eval_dataset) if eval_dataset is not None else 0} "
                  f"held-out (seed {eval_seed}), "
                  f"{args.min_numbers}-{args.max_numbers} numbers, "
                  f"ops '{args.ops}'; {leak} held-out puzzle(s) also occur in "
                  f"train", flush=True)

    # ── Tokenizer ────────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Model ────────────────────────────────────────────────────────────────
    model = load_model(args.model_id, rank)

    # ── Training config ──────────────────────────────────────────────────────
    os.environ.setdefault("WANDB_MODE", "offline")

    train_kw = dict(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type=args.lr_scheduler,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        bf16=True,
        do_eval=eval_dataset is not None,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        # "steps" alone does not mean "only every save_steps": the Trainer also
        # saves once when training ends, so a save_steps larger than the run
        # still wrote a 66 GB checkpoint (Aurora job 8906919). An interval that
        # no step can reach means no checkpoint was wanted, so say so outright.
        save_strategy=("no" if args.save_steps <= 0
                       or args.save_steps > args.max_steps else "steps"),
        save_steps=max(args.save_steps, 1),
        save_total_limit=args.save_limit,
        dataloader_num_workers=args.num_workers,
        report_to=os.environ.get("REPORT_TO", "none"),
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        loss_type=args.loss_type,
        num_iterations=args.num_iterations,
        epsilon=args.epsilon,
        scale_rewards=args.scale_rewards,
        log_completions=args.log_completions,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    if args.reward_weights is not None:
        train_kw["reward_weights"] = args.reward_weights

    eval_bs = args.per_device_eval_batch_size or args.batch_size
    if eval_dataset is not None:
        # Rollout reward is not a proxy for validation reward — it can fall
        # while validation rises — so the held-out score is the number to
        # judge a run by. eval_on_start gives the untrained baseline, without
        # which a rise is not interpretable.
        train_kw.update(
            eval_strategy="steps",
            eval_steps=args.eval_steps,
            per_device_eval_batch_size=eval_bs,
            num_generations_eval=args.num_generations_eval,
            eval_on_start=True,
        )
        world = int(os.environ.get("WORLD_SIZE", 1))
        if (eval_bs * world) % args.num_generations_eval != 0:
            raise ValueError(
                f"global eval batch ({eval_bs} x {world}) must be "
                f"divisible by num_generations_eval "
                f"({args.num_generations_eval}); adjust --batch_size or "
                f"--num_generations_eval")

    if args.use_vllm:
        train_kw.update(
            use_vllm=True,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            vllm_tensor_parallel_size=args.vllm_tensor_parallel_size,
            vllm_max_model_length=args.vllm_max_model_length,
        )

    if not args.no_fsdp:
        train_kw["gradient_checkpointing"] = False
        train_kw.pop("gradient_checkpointing_kwargs", None)
        train_kw.update(make_fsdp_kwargs(
            transformer_layer_cls=args.fsdp_transformer_layer_cls,
        ))

    training_args = GRPOConfig(**train_kw)

    if is_main:
        mode = "DDP" if args.no_fsdp else "FSDP2"
        gen = "vllm-colocate" if args.use_vllm else "hf-generate"
        print(f"[Config] {mode}  gen={gen}  lr={args.lr}  batch={args.batch_size}  "
              f"grad_accum={args.grad_accum}  max_steps={args.max_steps}", flush=True)

    # ── Trainer ──────────────────────────────────────────────────────────────
    reward_fns = [countdown_reward]

    trainer = GRPOTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        reward_funcs=reward_fns,
        args=training_args,
        processing_class=tokenizer,
    )
    if hasattr(trainer.model, "config"):
        trainer.model.config.use_cache = False

    # Optional: diagnostics/phase_timers.py is not part of the minimal training
    # tree. When present it is inert unless GRPO_PHASE_TIMERS=1 (the flag lives
    # in that module), so attach it only if it exists. It times gradient
    # clipping, the optimizer and the rest of the inner loop, none of which
    # `step_time` covers -- the whole of the unattributed residual.
    try:
        _phase_timers_spec = importlib.util.find_spec("diagnostics.phase_timers")
    except ModuleNotFoundError:
        _phase_timers_spec = None
    if _phase_timers_spec is not None:
        from diagnostics.phase_timers import attach as attach_phase_timers
        attach_phase_timers(trainer)

    # vLLM prints no banner here, so without this there is no way to tell from
    # a log whether rollouts came from the engine or from model.generate().
    if args.use_vllm and is_main:
        import vllm
        attrs = [a for a in ("vllm_generation", "llm", "vllm_client")
                 if getattr(trainer, a, None) is not None]
        print(f"[vLLM] version={vllm.__version__} mode=colocate "
              f"trainer_attrs={attrs or 'NONE — generation is NOT using vLLM'}",
              flush=True)

    # ── Resume ───────────────────────────────────────────────────────────────
    checkpoint = (
        get_last_checkpoint(args.output_dir)
        if os.path.isdir(args.output_dir) else None
    )
    if checkpoint and is_main:
        print(f"[Resume] {checkpoint}", flush=True)

    if is_main:
        print("Starting GRPO training...", flush=True)
    trainer.train(resume_from_checkpoint=checkpoint)
    if is_main:
        print("Training complete.", flush=True)


if __name__ == "__main__":
    main()
