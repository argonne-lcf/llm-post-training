#!/bin/bash
# Run the 2-node full-parameter GRPO example (Qwen3-0.6B alphabet sort) in the
# current PBS allocation, either interactive (qsub -I) or submitted by
# submit_grpo.sh.
#
#   qsub -I -l select=2 -l walltime=01:00:00 -q <queue> -A <allocation> \
#        -l filesystems=<filesystem>
#   bash run_grpo.sh
#
# | variable      | default | meaning                                   |
# |---------------|---------|-------------------------------------------|
# | NUM_STEPS     | 10      | training steps                            |
# | VAL_SAMPLES   | 20      | prompts per validation (step 0 and final) |
# | GPUS_PER_NODE | 12      | tiles per node                            |
# | TP            | 2       | trainer tensor-parallel degree            |
# | GEN_TP        | 1       | generator tensor-parallel degree          |
# | MODEL_FLAVOR  | 0.6B    | Qwen3 flavor (0.6B, 1.7B, 4B)             |
# | CHECKPOINT_INTERVAL | 1000 | steps between checkpoints (1000 = none) |
# | TORCHTITAN_RL_DUMP_FOLDER | outputs/grpo_2n_<timestamp> |
# | EXTRA_ARGS    | empty   | extra torchtitan.rl.train arguments       |
#
# No `set -u`: setup_env.sh calls Lmod's `module`, which reads unset variables.
set -o pipefail

# PBS spools a submitted script, so BASH_SOURCE alone does not resolve back to
# the repo under qsub. submit_grpo.sh forwards TT_DIR and WF_DIR for that reason.
if [ -n "${TT_DIR:-}" ] && [ -r "${TT_DIR}/scripts/setup_env.sh" ]; then
    : "${WF_DIR:=${TT_DIR}/grpo}"
else
    WF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" && pwd)"
    TT_DIR="$(dirname -- "$WF_DIR")"
fi
source "${TT_DIR}/scripts/setup_env.sh" || {
    echo "ERROR: cannot source ${TT_DIR}/scripts/setup_env.sh" >&2; exit 2; }
source "${TT_DIR}/scripts/fabric_env.sh" || exit 2

# The recipe is imported by module name, so its directory has to be on
# sys.path. interactive_launch.py is run by path and needs no such entry;
# setup_env.sh already put TT_DIR on PYTHONPATH.
export PYTHONPATH="${WF_DIR}/recipes${PYTHONPATH:+:${PYTHONPATH}}"

export NUM_STEPS="${NUM_STEPS:-10}"
export VAL_SAMPLES="${VAL_SAMPLES:-20}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-12}"
export TP="${TP:-2}"
export GEN_TP="${GEN_TP:-1}"
export MODEL_FLAVOR="${MODEL_FLAVOR:-0.6B}"
export CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-1000}"
export OUTPUT_DIR="${OUTPUT_DIR:-${TT_DIR}/outputs}"
export TORCHTITAN_RL_DUMP_FOLDER="${TORCHTITAN_RL_DUMP_FOLDER:-${OUTPUT_DIR}/grpo_2n_$(date +%Y%m%d_%H%M%S)}"
case "${TORCHTITAN_RL_DUMP_FOLDER}" in
    /*) ;;
    *) TORCHTITAN_RL_DUMP_FOLDER="${PWD}/${TORCHTITAN_RL_DUMP_FOLDER}" ;;
esac
export TORCHTITAN_RL_DUMP_FOLDER
mkdir -p "${TORCHTITAN_RL_DUMP_FOLDER}"

# Cray PALS mpiexec. The conda env ships Intel MPI's mpiexec, which rejects
# PALS options, so this must point at the Cray launcher. setup_env.sh already
# probes both layouts; repeat the reference probe here for a caller that
# supplied neither MPIEXEC nor PALS_BIN.
if [ -z "${MPIEXEC:-}" ]; then
    for _pals in /opt/cray/pals/bin/mpiexec /opt/cray/pals/1.8/bin/mpiexec; do
        if [ -x "$_pals" ]; then
            MPIEXEC="$_pals"
            break
        fi
    done
    unset _pals
fi
if [ -z "${MPIEXEC:-}" ]; then
    echo "ERROR: no Cray PALS mpiexec found; set MPIEXEC or PALS_BIN" >&2
    exit 2
fi
export MPIEXEC
export PATH="$(dirname "${MPIEXEC}"):${PATH}"

EXTRA_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) sed -n '2,24p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *)         EXTRA_ARGS+=("$1"); shift ;;
    esac
done

[ -n "${PBS_NODEFILE:-}" ] && [ -f "${PBS_NODEFILE}" ] || {
    echo "ERROR: PBS_NODEFILE is not set; run inside an allocation" >&2
    echo "       or submit with: bash submit_grpo.sh" >&2
    exit 2;
}

STATE_DIR="${TORCHTITAN_RL_DUMP_FOLDER}/launcher/interactive"
mkdir -p "${STATE_DIR}"

# Bare hostnames for the warm-up's mpiexec --hosts. Monarch itself gets the
# same sanitized nodefile from scripts/python_job_wrapper.sh, which is used in
# both batch and interactive runs. Keep node order (awk, not sort -u), so the
# trainer stays on the first node.
mapfile -t NODES < <(sed 's/[-.]hsn.*//' "${PBS_NODEFILE}" | awk 'NF && !seen[$0]++')
[ "${#NODES[@]}" -ge 2 ] || {
    echo "ERROR: need 2 nodes, have ${#NODES[@]}: ${NODES[*]}" >&2
    exit 2;
}
HOSTS="$(IFS=,; echo "${NODES[*]:0:2}")"

echo "=== torchtitan: steps=${NUM_STEPS} val=${VAL_SAMPLES}"
echo "=== hosts: ${HOSTS}"
echo "=== dump:  ${TORCHTITAN_RL_DUMP_FOLDER}"

python "${WF_DIR}/interactive_launch.py" \
    --module rl_grpo_qwen3_0_6b_flex_pbs \
    --config rl_grpo_qwen3_0_6b_flex_pbs \
    --state-dir "${STATE_DIR}" || exit 1
# shellcheck disable=SC1091
source "${STATE_DIR}/launch_env.sh"

# Warm torch on both nodes so Monarch's hardcoded 10s setup-actor status
# timeout does not fire on a cold import.
"${MPIEXEC}" -n 2 --ppn 1 --hosts "${HOSTS}" --cpu-bind none --envall \
    "$(command -v python)" -c "import torch" >/dev/null 2>&1 || true

LOG="${TORCHTITAN_RL_DUMP_FOLDER}/train.log"
CLIENT_ARGS="--module rl_grpo_qwen3_0_6b_flex_pbs --config rl_grpo_qwen3_0_6b_flex_pbs"
[ "${#EXTRA_ARGS[@]}" -gt 0 ] && CLIENT_ARGS="${CLIENT_ARGS} ${EXTRA_ARGS[*]}"
# The wrapper sanitizes PBS_NODEFILE before _pbs_batch reads it, warms torch,
# and execs the real interpreter. The client command uses it too, so the
# controller sees the same sanitized nodefile in batch and interactive runs.
CLIENT_CMD="${TT_DIR}/scripts/python_job_wrapper.sh -m torchtitan.rl.train ${CLIENT_ARGS}"
"${TT_DIR}/scripts/python_job_wrapper.sh" -m monarch._src.job._pbs_batch \
    --mpiexec "${MPIEXEC}" \
    --mpiexec-arg=--cpu-bind=none \
    "${CLIENT_CMD}" 2>&1 | tee "${LOG}"
exit "${PIPESTATUS[0]}"