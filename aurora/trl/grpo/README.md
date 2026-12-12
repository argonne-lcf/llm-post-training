# GRPO with TRL on Aurora

Group Relative Policy Optimization on Countdown puzzles with Qwen3-4B, using
TRL on Aurora. The workflow lives in this directory; the shared environment
scripts live in `../scripts/`.

Run the commands below from `aurora/trl/` (the framework directory), so the
`scripts/` and `grpo/` paths resolve.

## Files

| File | Purpose |
|---|---|
| `../scripts/create_env.sh` | One-time: build the venv on top of the system stack |
| `../scripts/setup_env.sh` | Per-shell: load modules, activate the venv, set defaults |
| `../scripts/hf_env.sh` | Where models live and which model to train |
| `../scripts/download_assets.sh` | Fetch the model into `$DATA_MODEL_PATH` |
| `../scripts/configure_ccl.sh` | oneCCL / libfabric tuning, sourced by `run_grpo.sh` |
| `run_grpo.sh` | Launcher: `mpiexec`, one rank per XPU tile |
| `submit_grpo.sh` | `qsub` wrapper |
| `train_grpo.py` | The training script |
| `countdown_rewards.py` | Reward function |

## 1. Build the environment (once)

Run on a login node, which is where the outbound network is.

```bash
cd <checkout>/aurora/trl
bash scripts/create_env.sh
```

## 2. Fetch the model

`download_assets.sh` needs outbound network, so run it on a login node. Set
these for every later command too, in every shell and inside an interactive
job:

```bash
export HF_MODEL_REPO=Qwen/Qwen3-4B
export HF_HOME=/lus/<fs>/projects/<project>/$USER/huggingface/cache
export DATA_MODEL_PATH=/lus/<fs>/projects/<project>/$USER/huggingface
source scripts/setup_env.sh
bash scripts/download_assets.sh
```

## 3. Train

Batch:

```bash
PBS_ACCOUNT=<allocation> NNODES=2 HF_MODEL_REPO=Qwen/Qwen3-4B \
  BATCH_SIZE=8 MAX_STEPS=20 USE_VLLM=1 \
  NUM_EVAL_SAMPLES=48 PER_DEVICE_EVAL_BATCH_SIZE=1 \
  bash grpo/submit_grpo.sh
```

Interactive, which is easier to debug:

```bash
qsub -I -l select=2 -l walltime=01:00:00 -l filesystems=home:flare \
     -A <allocation> -q debug

# Then, in the interactive shell — the exports from step 2 do not follow you
# through qsub, and without them the run looks in ~/.cache/huggingface and
# finds no model:
export HF_MODEL_REPO=Qwen/Qwen3-4B
export HF_HOME=/lus/<fs>/projects/<project>/$USER/huggingface/cache
export DATA_MODEL_PATH=/lus/<fs>/projects/<project>/$USER/huggingface
cd <checkout>/aurora/trl
USE_VLLM=1 BATCH_SIZE=8 MAX_STEPS=20 NUM_EVAL_SAMPLES=48 \
  PER_DEVICE_EVAL_BATCH_SIZE=1 bash grpo/run_grpo.sh
```

`debug` allows at most 2 nodes and one running job per user. For larger
runs use `debug-scaling` (`PBS_QUEUE=debug-scaling` for the batch wrapper).

## 4. Watch it

```bash
qstat -u $USER
tail -f $(ls -t runlogs/run_grpo_*.log | head -1)
```

Each run log opens with a header recording the commit, whether the working
tree was dirty, package versions, every configuration value and the
CCL/libfabric environment — so a log is self-describing. `eval_reward` should
climb and `grad_norm` should stay finite.

