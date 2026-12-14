# GRPO with torchtitan on Aurora

Full-parameter GRPO on Qwen3-0.6B alphabet sort with the torch 2.15 / upstream
stack, on two 12-GPU nodes. The workflow lives in this directory; the shared
environment scripts live in `../scripts/`.

Run the commands below from `aurora/torchtitan/` (the framework directory),
so the `scripts/` and `grpo/` paths resolve.

## Files

| File | Purpose |
|---|---|
| `../scripts/create_env.sh` | One-time: conda env, torch 2.15 XPU wheels, vLLM, Monarch, TorchStore, torchtitan |
| `../scripts/setup_env.sh` | Per-shell: oneAPI 2026.1, activate the env, set site paths |
| `../scripts/download_assets.sh` | Fetch Qwen3-0.6B and the alphabet-sort dataset |
| `../scripts/env_2026.1.sh` | oneAPI toolchain and thread caps |
| `../scripts/fabric_env.sh` | Cray libfabric / oneCCL / Slingshot environment |
| `../scripts/python_job_wrapper.sh` | Give Monarch a bare-hostname `PBS_NODEFILE` and warm torch |
| `run_grpo.sh` | Run training in the current allocation |
| `submit_grpo.sh` | `qsub` wrapper around `run_grpo.sh` |
| `interactive_launch.py` | Attach the allocation to `PBSLauncher` |
| `recipes/rl_grpo_qwen3_0_6b_flex_pbs.py` | 2-node recipe and launcher config |

## 1. Build the environment (once)

Run on a login node, which is where the outbound network is.

```bash
cd <checkout>/aurora/torchtitan
nohup bash scripts/create_env.sh > create_env.log 2>&1 &
tail -f create_env.log        # done at "===== Environment ready."
```

If you build the environment with the command above, the defaults are
self-contained in this directory. To reuse an environment or assets that
already exist elsewhere, set the following in every shell and inside an
interactive job (`qsub` does not forward them):

| Variable | Meaning |
|---|---|
| `DATA_SANDBOX` | Root containing the conda env and `venv_repos/`; defaults to this directory. |
| `ENV_NAME` | Conda env name under `$DATA_SANDBOX`; defaults to `conda_titanRL_torch215`. |
| `DATA_MODEL_PATH` | Root containing `Qwen/Qwen3-0.6B` and the dataset cache; defaults to `$DATA_SANDBOX/huggingface`. |
| `HF_HOME` | Hugging Face cache; defaults to `$DATA_MODEL_PATH/cache`. |
| `HF_ASSETS_PATH` | Exact model directory; defaults to `$DATA_MODEL_PATH/$HF_MODEL_REPO`. |

`REPOS_DIR` (default `$DATA_SANDBOX/venv_repos`), `CONDA_ENV` (full env
path), `HF_MODEL_REPO` (default `Qwen/Qwen3-0.6B`) and
`HF_DATASETS_CACHE` (default `$HF_HOME/datasets`) can also be overridden.
For example:

```bash
export DATA_SANDBOX=/path/to/data_sandbox
export ENV_NAME=conda_titanRL_torch215
export DATA_MODEL_PATH=/path/to/huggingface
export HF_HOME=$DATA_MODEL_PATH/cache
export HF_ASSETS_PATH=$DATA_MODEL_PATH/Qwen/Qwen3-0.6B
```

Then run `source scripts/setup_env.sh` in each shell.

## 2. Fetch the model and dataset

Run on a login node, which is where the outbound network is. Set the
variables above for every later command too, in every shell and inside an
interactive job:

```bash
source scripts/setup_env.sh
bash scripts/download_assets.sh
```

The runs are offline, so `HF_HOME` and `HF_DATASETS_CACHE` (derived from
`DATA_MODEL_PATH`) must point at the downloaded data.

## 3. Train

For the AuroraGPT allocation on Aurora, set these once per shell (the
interactive command below uses the two-node `debug` queue):

```bash
export PBS_ACCOUNT=AuroraGPT
export PBS_QUEUE=debug
export PBS_FILESYSTEMS=home:flare
```

`fabric_env.sh` defaults `FI_PROVIDER` to `cxi` after `setup_env.sh` runs
`module reset`, rather than inheriting the image's `cxi,tcp;ofi_rxm` value.
That value makes oneCCL 2022.1.2 fall back to TCP and segfault on compute
nodes. Set `TITAN_XPU_FI_PROVIDER` only if a different provider is required.

Batch — `grpo/submit_grpo.sh` qsubs `grpo/run_grpo.sh`, which runs inside the
allocation:

```bash
bash grpo/submit_grpo.sh
```

Interactive — allocate two nodes and run the same entry point:

```bash
qsub -I -l select=2 -l walltime=01:00:00 -q "${PBS_QUEUE}" -A "${PBS_ACCOUNT}" \
     -l filesystems="${PBS_FILESYSTEMS}"
cd <checkout>/aurora/torchtitan
bash grpo/run_grpo.sh
```

Both paths run the same `monarch._src.job._pbs_batch` launcher and the same
recipe.

| Variable | Default | Meaning |
|---|---|---|
| `NUM_STEPS` | `10` | Training steps |
| `VAL_SAMPLES` | `20` | Prompts per validation |
| `GPUS_PER_NODE` | `12` | Tiles per node |
| `TP` | `2` | Trainer tensor-parallel degree |
| `GEN_TP` | `1` | Generator tensor-parallel degree |
| `TORCHTITAN_RL_DUMP_FOLDER` | `$OUTPUT_DIR/grpo_2n_<timestamp>` | Logs, rollouts, launcher state |
| `OUTPUT_DIR` | `outputs` | Base directory for run outputs |
| `LOG_DIR` | `runlogs` | Batch stdout/stderr directory |
| `NNODES` | `2` | Nodes to request (the recipe requires 2) |
| `PBS_ACCOUNT` | *(required)* | Allocation to charge |
| `PBS_QUEUE` | *(required)* | Queue to submit to |
| `PBS_FILESYSTEMS` | *(required)* | PBS filesystem list |
| `WALLTIME` | `01:00:00` | Batch walltime |
| `EXTRA_ARGS` | empty | Extra `torchtitan.rl.train` arguments |

## 4. Check the run

A healthy run logs `Train | Step: 1` through `Train | Step: 10` and a
`Mesh split` line showing one 12-GPU trainer node and 12 generators. The
console's validation line reports timing, not reward. Read the reward from
`rollout_samples.jsonl`:

```bash
RUN_DIR=outputs/grpo_2n_<timestamp> python - <<'PY'
import json, os
p = os.path.join(os.environ["RUN_DIR"], "rollout_samples.jsonl")
rows = [json.loads(line) for line in open(p) if line.strip()]
rewards = [float(r["reward"]) for r in rows if r.get("is_validation")]
n = 20  # validation.steps
print("validation rollouts:", len(rewards))
print("step 0:", sum(rewards[:n]) / min(n, len(rewards)))
print("final: ", sum(rewards[-n:]) / min(n, len(rewards)))
PY
```