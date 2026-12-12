#!/bin/bash -l
# GRPO launcher: one MPI rank per XPU tile (12 per node).
# Runs inside a PBS allocation, either interactive or via submit_grpo.sh.
#
#   bash run_grpo.sh
#   MAX_STEPS=20 USE_VLLM=1 bash run_grpo.sh

if [ -n "${BASH_SOURCE[0]}" ]; then
    SCRIPT_PATH="${BASH_SOURCE[0]}"
elif [ -n "$ZSH_VERSION" ]; then
    SCRIPT_PATH="${(%):-%x}"
else
    SCRIPT_PATH="$0"
fi
export WF_DIR="$(cd -- "$(dirname -- "$SCRIPT_PATH")" && pwd)"
export TRL_DIR="$(dirname -- "$WF_DIR")"

source "${TRL_DIR}/scripts/setup_env.sh"
source "${TRL_DIR}/scripts/hf_env.sh"
source "${TRL_DIR}/scripts/configure_ccl.sh"

export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export ZE_AFFINITY_MASK="${ZE_AFFINITY_MASK:-0,1,2,3,4,5,6,7,8,9,10,11}"

# ── Node/rank setup ──────────────────────────────────────────────────────────
mapfile -t NODES < "$PBS_NODEFILE"
export NNODES=${#NODES[@]}
export NRANKS_PER_NODE="${NRANKS_PER_NODE:-12}"
export MASTER_NODE="${NODES[0]}"
if [[ "$MASTER_NODE" == *.hsn.cm.*.alcf.anl.gov ]]; then
    export MASTER_ADDR="$MASTER_NODE"
else
    export MASTER_ADDR="${MASTER_NODE}.hsn.cm.${SYSTEM}.alcf.anl.gov"
fi
export MASTER_PORT=$((20000 + RANDOM % 20000))
export GLOO_USE_IPV6=0

echo "MASTER=$MASTER_ADDR:$MASTER_PORT  NNODES=$NNODES  PPN=$NRANKS_PER_NODE"

# ── Node health preflight ────────────────────────────────────────────────────
# Nodes occasionally come up with the project filesystem unmounted. At 64 nodes
# that surfaces hundreds of steps in as a confusing training error, so check the
# model directory is readable everywhere before starting.
export MODEL_DIR="${MODEL_DIR:-${DATA_MODEL_PATH}/${HF_MODEL_REPO}}"
if [ ! -f "${MODEL_DIR}/config.json" ]; then
    echo "ERROR: no model at ${MODEL_DIR} — run scripts/download_assets.sh" >&2
    exit 1
fi
if ! mpiexec --hostfile "$PBS_NODEFILE" -n "$NNODES" --ppn 1 \
        /bin/bash -c "test -r '${MODEL_DIR}/config.json' || { echo \"UNHEALTHY: \$(hostname)\"; exit 1; }"; then
    echo "ERROR: some nodes cannot read ${MODEL_DIR}; resubmit" >&2
    exit 1
fi

mkdir -p "${TRL_DIR}/runlogs"
# One identifier for the run log and the output directory, so a log can be
# traced to the checkpoints it produced. The random suffix is what makes it
# collision-proof: two jobs of the same shape starting in the same second
# would otherwise share a path, and PBS_JOBID is absent interactively.
# od, not `tr -dc`: tr reads /dev/urandom under the shell's locale and aborts
# with "Illegal byte sequence" outside C, yielding an *empty* suffix and
# silently reinstating the collisions this is here to prevent.
export RUN_ID="$(date +%Y%m%d_%H%M%S)_${NNODES}n_${PBS_JOBID%%.*}_$(od -An -tx1 -N3 /dev/urandom | tr -d ' \n')"
export RUNLOG="${TRL_DIR}/runlogs/run_grpo_${RUN_ID}.log"

# ── Run configuration (override via env) ─────────────────────────────────────
# Per-run, because train_grpo.py resumes from get_last_checkpoint(OUTDIR)
# whenever that directory exists: runs sharing one directory silently restart
# from each other's weights, which is not a measurement of anything. Aurora job
# 8906752 resumed from a 2-node run's half-written checkpoint and died on its
# missing trainer_state.json. A fresh directory per run cannot find a stale
# checkpoint, so resuming is now an explicit act: pass OUTDIR yourself.
export OUTDIR="${OUTDIR:-${TRL_DIR}/output/$(basename "${HF_MODEL_REPO}")-countdown-grpo/${RUN_ID}}"
export SCRIPT="${WF_DIR}/train_grpo.py"
export NUM_SAMPLES="${NUM_SAMPLES:-50000}"
# Task difficulty. These define the problem, so the header records them:
# a reward number means nothing without knowing which task produced it.
export MIN_NUMBERS="${MIN_NUMBERS:-3}"
export MAX_NUMBERS="${MAX_NUMBERS:-5}"
export OPS="${OPS:-+-*/}"
export MAX_STEPS="${MAX_STEPS:-40}"
# Checkpoint interval. The default writes one at the end; set it above
# MAX_STEPS to write none. Worth doing for scaling work: the save is ~66 GB
# for Qwen3-4B (fp32 optimizer 33 + FSDP shards 17 + model 17) and lands
# inside train_runtime, so it inflates the very residual such runs measure.
export SAVE_STEPS="${SAVE_STEPS:-$MAX_STEPS}"
export BATCH_SIZE="${BATCH_SIZE:-4}"
export NUM_EVAL_SAMPLES="${NUM_EVAL_SAMPLES:-96}"
export EVAL_STEPS="${EVAL_STEPS:-5}"
export NUM_GENERATIONS_EVAL="${NUM_GENERATIONS_EVAL:-1}"
export PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-0}"   # 0 = same as BATCH_SIZE
export LR="${LR:-5e-6}"
# Qwen3/Qwen2/Llama name their decoder block differently and FSDP wraps by class
# name, so this has to track the model.
export FSDP_LAYER_CLS="${FSDP_LAYER_CLS:-Qwen3DecoderLayer}"
export VLLM_ARGS="${USE_VLLM:+--use_vllm}"
export EXTRA_ARGS="${EXTRA_ARGS:-}"

# Logging every completion is not free at scale. TRL renders a rich table,
# builds a DataFrame, writes a parquet to Lustre and ships a wandb.Table on
# every logged step, and the row count is BATCH_SIZE x world -- 192 rows at
# 4 nodes, 3072 at 64. Measured at 16 nodes it is 3.78 s of a 4.3 s/step
# residual. Left on by default because it is the fastest way to see a
# collapsed policy; LOG_COMPLETIONS=0 turns it off.
export LOG_COMPLETIONS="${LOG_COMPLETIONS:-1}"
case "$LOG_COMPLETIONS" in
    0|no|false) COMPLETIONS_ARG="" ;;
    *)          COMPLETIONS_ARG="--log_completions" ;;
esac
export COMPLETIONS_ARG

# Triton JIT cache. Node-local and per-job, for two reasons. The default
# (~/.triton) is one directory on Lustre shared by every rank of every run, and
# at 192 ranks compiling a new model's kernels for the first time that produced
#   InductorError: Failed to run autotuning code block: "Unknown key: 'zebin'"
# during engine startup (job 12480339, Qwen3-4B on 16 nodes). Per-job avoids
# inheriting entries written by a different toolchain; node-local keeps the
# writers on one filesystem while still letting a node's 12 ranks share compiles.
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_${USER}_${PBS_JOBID%%.*}}"

# Inductor's TritonBundler packs compiled kernels into the FX graph cache, but
# it looks for a CUDA `cubin` while Triton-XPU emits Intel `zebin`, so on this
# stack it never finds what it just built:
#   RuntimeError: ('Cubin file saved by TritonBundler not found at %s',
#                  '.../triton_red_fused_1.zebin')
# torch catches it and recompiles, so it is not fatal -- but at 192 ranks it
# produced 750+ log lines in the first minute and the caching it is attempting
# cannot work anyway. Turn the attempt off.
export TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE="${TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE:-0}"


# ── Run header ───────────────────────────────────────────────────────────────
# Printed through the same tee as the run itself: echoing before the pipeline
# sends it to the PBS .o file instead, where it is of no use when reading a
# run log later. A result is only reproducible if the log says what produced it.
print_header () {
    echo "===== RUN ====================================================="
    echo "date            : $(date -Is)"
    echo "launch host     : $(hostname)"
    echo "PBS job         : ${PBS_JOBID:-<interactive>}"
    echo "run id          : ${RUN_ID}"
    echo "nodes / ppn     : ${NNODES} x ${NRANKS_PER_NODE} = $((NNODES * NRANKS_PER_NODE)) ranks"
    echo "nodelist        : $(tr '\n' ' ' < "$PBS_NODEFILE")"
    echo "master          : ${MASTER_ADDR}:${MASTER_PORT}"
    echo "run log         : ${RUNLOG}"

    echo "===== CODE ===================================================="
    echo "repo            : ${TRL_DIR}"
    echo "commit          : $(git -C "${TRL_DIR}" rev-parse --short HEAD 2>/dev/null || echo '<not a git checkout>')"
    echo "branch          : $(git -C "${TRL_DIR}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo -)"
    local dirty
    dirty="$(git -C "${TRL_DIR}" status --porcelain 2>/dev/null | head -20)"
    if [ -n "$dirty" ]; then
        echo "working tree    : DIRTY -- not reproducible from the commit alone"
        echo "$dirty" | sed 's/^/                  /'
    else
        echo "working tree    : clean"
    fi
    echo "venv            : ${VIRTUAL_ENV:-<none>}"
    python - <<'EOPY' 2>/dev/null || true
import importlib.metadata as md
for pkg in ("torch","transformers","accelerate","trl","peft","vllm","datasets","wandb"):
    try:    print(f"{pkg:<16}: {md.version(pkg)}")
    except Exception: print(f"{pkg:<16}: -")
EOPY

    echo "===== CONFIG =================================================="
    for v in HF_MODEL_REPO MODEL_DIR OUTDIR NUM_SAMPLES MIN_NUMBERS MAX_NUMBERS OPS \
             NUM_EVAL_SAMPLES EVAL_STEPS \
             NUM_GENERATIONS_EVAL PER_DEVICE_EVAL_BATCH_SIZE MAX_STEPS SAVE_STEPS BATCH_SIZE LR FSDP_LAYER_CLS \
             USE_VLLM VLLM_ARGS EXTRA_ARGS REPORT_TO WANDB_MODE \
             TRITON_CACHE_DIR TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE; do
        printf '%-16s: %s\n' "$v" "${!v-<unset>}"
    done

    echo "===== ENVIRONMENT ============================================="
    env | grep -E '^(CCL_|FI_|ZE_|ONEAPI_|PALS_|MPI_|MPIR_|HF_|TORCH_|TRITON_|VLLM_|GLOO_)' \
        | grep -v TOKEN | sort | sed 's/^/                  /'
    echo "==============================================================="
}
print_header 2>&1 | tee -a "$RUNLOG"

mpiexec --hostfile "$PBS_NODEFILE" -n "$((NNODES * NRANKS_PER_NODE))" --ppn "$NRANKS_PER_NODE" \
  --genvall \
  /bin/bash -c '
    source /etc/profile && source ~/.bashrc
    source "${TRL_DIR}/scripts/setup_env.sh"
    # Idempotent: every value is ${VAR:-default}, so whatever --genvall carried
    # in from the launching shell wins.
    source "${TRL_DIR}/scripts/hf_env.sh"

    # module load resets some of these, so re-apply after the env is up.
    source "${TRL_DIR}/scripts/configure_ccl.sh"

    # train_grpo.py lives in WF_DIR; the shared diagnostics package lives in
    # TRL_DIR. The script's own directory is on sys.path already, so only
    # TRL_DIR needs adding for `from diagnostics.phase_timers import ...`.
    export PYTHONPATH="${TRL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

    # Map MPI/PALS rank variables onto the ones torch.distributed reads.
    export RANK="${PMI_RANK:-${PMIX_RANK:-${PALS_RANKID:-0}}}"
    export LOCAL_RANK="${PALS_LOCAL_RANKID:-0}"
    export WORLD_SIZE="${PMI_SIZE:-$((NNODES * NRANKS_PER_NODE))}"
    export LOCAL_WORLD_SIZE="${NRANKS_PER_NODE}"

    # CCL_PROCESS_LAUNCHER=none means oneCCL will not derive these itself.
    for v in CCL_LOCAL_RANK PALS_LOCAL_RANKID; do
      [ -n "${!v-}" ] && export CCL_LOCAL_RANK="${!v}" && break
    done
    for v in CCL_LOCAL_SIZE PALS_LOCAL_SIZE; do
      [ -n "${!v-}" ] && export CCL_LOCAL_SIZE="${!v}" && break
    done

    mkdir -p "$TRITON_CACHE_DIR" 2>/dev/null
    [ "$RANK" -eq 0 ] && mkdir -p "$OUTDIR"

    python "$SCRIPT" \
        --model_id    "$MODEL_DIR" \
        --output_dir  "$OUTDIR" \
        --num_samples "$NUM_SAMPLES" \
        --min_numbers "$MIN_NUMBERS" \
        --max_numbers "$MAX_NUMBERS" \
        --ops "$OPS" \
        --num_eval_samples "$NUM_EVAL_SAMPLES" \
        --eval_steps "$EVAL_STEPS" \
        --num_generations_eval "$NUM_GENERATIONS_EVAL" \
        --per_device_eval_batch_size "$PER_DEVICE_EVAL_BATCH_SIZE" \
        --batch_size  "$BATCH_SIZE" \
        --grad_accum  1 \
        --lr          "$LR" \
        --warmup_steps 10 \
        --max_steps   "$MAX_STEPS" \
        --num_generations 4 \
        --max_completion_length 512 \
        --temperature 1.0 \
        --beta        0.0 \
        --loss_type   grpo \
        --fsdp_transformer_layer_cls "$FSDP_LAYER_CLS" \
        --logging_steps 1 \
        --save_steps  "$SAVE_STEPS" \
        --save_limit  1 \
        --num_workers 0 \
        $COMPLETIONS_ARG \
        $VLLM_ARGS \
        $EXTRA_ARGS
  ' 2>&1 | tee -a "$RUNLOG"
# Without this the script's status is that of the final echo, so PBS records
# Exit_status=0 for a run whose ranks all died.
MPI_RC=${PIPESTATUS[0]}

echo "Run log:    $RUNLOG"
echo "Output dir: ${OUTDIR}"
echo "mpiexec exit: ${MPI_RC}"
exit "${MPI_RC}"
