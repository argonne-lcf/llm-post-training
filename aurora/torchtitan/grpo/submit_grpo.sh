#!/bin/bash
# qsub wrapper around run_grpo.sh.
#
#   PBS_ACCOUNT=<allocation> PBS_QUEUE=<queue> PBS_FILESYSTEMS=<filesystem> \
#       bash submit_grpo.sh
#
# run_grpo.sh is the training entry point and runs inside the allocation;
# this script only qsubs it. Training overrides (NUM_STEPS, VAL_SAMPLES,
# GPUS_PER_NODE, TP, GEN_TP, MODEL_FLAVOR, CHECKPOINT_INTERVAL,
# TORCHTITAN_RL_DUMP_FOLDER, EXTRA_ARGS) are forwarded to the job.
set -eo pipefail

WF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" && pwd)"
TT_DIR="$(dirname -- "$WF_DIR")"
source "${TT_DIR}/scripts/setup_env.sh"

: "${PBS_ACCOUNT:?set PBS_ACCOUNT to the allocation to charge}"
: "${PBS_QUEUE:?set PBS_QUEUE to the queue to submit to}"
: "${PBS_FILESYSTEMS:?set PBS_FILESYSTEMS to the PBS filesystem list}"
# Do not force MPIEXEC=mpiexec here: setup_env.sh/run_grpo.sh probe the Cray
# PALS locations (Sunspot and Aurora use different ones), and a caller's
# MPIEXEC/PALS_BIN is forwarded below when set.
NNODES="${NNODES:-2}"
[ "${NNODES}" = 2 ] || { echo "ERROR: this recipe requires NNODES=2" >&2; exit 2; }
WALLTIME="${WALLTIME:-01:00:00}"
LOG_DIR="${LOG_DIR:-${TT_DIR}/runlogs}"
OUTPUT_DIR="${OUTPUT_DIR:-${TT_DIR}/outputs}"

export TORCHTITAN_RL_DUMP_FOLDER="${TORCHTITAN_RL_DUMP_FOLDER:-${OUTPUT_DIR}/grpo_2n_$(date +%Y%m%d_%H%M%S)}"
case "${TORCHTITAN_RL_DUMP_FOLDER}" in
    /*) ;;
    *) TORCHTITAN_RL_DUMP_FOLDER="${PWD}/${TORCHTITAN_RL_DUMP_FOLDER}" ;;
esac
export TORCHTITAN_RL_DUMP_FOLDER
mkdir -p "${LOG_DIR}" "${TORCHTITAN_RL_DUMP_FOLDER}"

# Forward by value, not by name: `qsub -v VAR` takes whatever the submitting
# shell holds, so an unset variable must not be passed as an empty override.
# TT_DIR/WF_DIR are required because PBS spools run_grpo.sh into a directory
# where BASH_SOURCE no longer points back into the repo. BASE_DIR is kept for
# setup_env.sh and the recipe, which use it as the torchtitan root.
VARS="BASE_DIR=${TT_DIR},TT_DIR=${TT_DIR},WF_DIR=${WF_DIR},TORCHTITAN_RL_DUMP_FOLDER=${TORCHTITAN_RL_DUMP_FOLDER}"
# Every variable below is consumed by setup_env.sh, env_2026.1.sh,
# fabric_env.sh, run_grpo.sh, python_job_wrapper.sh, or the recipe. Keep the
# list in sync with those consumers; an unset variable is not forwarded.
for v in SYSTEM ENV_NAME DATA_SANDBOX REPOS_DIR TORCHTITAN_DIR CONDA_ENV \
         CONDA_PREFIX_BASE CONDA_MODULE CONDA_MODULE_FALLBACK \
         ONEAPI_ENV_SCRIPT ONEAPI_MODULE GCC_MODULE ONEAPI_VERSION \
         DATA_MODEL_PATH HF_MODEL_REPO HF_ASSETS_PATH HF_DATA_REPO HF_HOME \
         HF_DATASETS_CACHE HF_TOKEN \
         HYPERACTOR_MESH_ATTACH_CONFIG_TIMEOUT TORCHINDUCTOR_CACHE_DIR \
         MPIEXEC PALS_BIN LIBFABRIC_ROOT TITAN_XPU_FI_PROVIDER \
         FI_PROVIDER FI_PROVIDER_PATH GLOO_SOCKET_IFNAME \
         CCL_OFI_LIBRARY_PATH CCL_ATL_TRANSPORT CCL_ATL_OFI_PROVIDER \
         FI_CXI_DEFAULT_CQ_SIZE FI_CXI_OFLOW_BUF_SIZE FI_CXI_CQ_FILL_PERCENT \
         CCL_ALLREDUCE_SCALEOUT CCL_BCAST \
         CCL_SYCL_SCALEOUT_HOST_BUF_SIZE CCL_SYCL_BROADCAST_SCALEOUT_THRESHOLD \
         SYCL_UR_USE_LEVEL_ZERO_V2 ZE_ENABLE_PCI_ID_DEVICE_ORDER \
         TORCH_LLM_ALLREDUCE VLLM_ENABLE_V1_MULTIPROCESSING \
         HYPERACTOR_HOST_SPAWN_READY_TIMEOUT HYPERACTOR_MESH_PROC_SPAWN_MAX_IDLE \
         HF_DATASETS_OFFLINE HF_HUB_OFFLINE \
         TITAN_XPU_OMP_NUM_THREADS TITAN_XPU_MKL_NUM_THREADS \
         TITAN_XPU_OPENBLAS_NUM_THREADS TITAN_XPU_TOKIO_WORKER_THREADS \
         PYTHONUNBUFFERED WANDB_MODE NNODES OUTPUT_DIR LOG_DIR \
         NUM_STEPS VAL_SAMPLES GPUS_PER_NODE TP GEN_TP MODEL_FLAVOR \
         CHECKPOINT_INTERVAL JOB_NAME TORCHTITAN_RL_PYTHON_EXE EXTRA_ARGS; do
    [ -n "${!v:-}" ] && VARS="${VARS},${v}=${!v}"
done

echo "=== qsub torchtitan: ${NNODES} nodes, ${WALLTIME}, queue ${PBS_QUEUE}, account ${PBS_ACCOUNT}"
echo "=== dump: ${TORCHTITAN_RL_DUMP_FOLDER}"
qsub -N tt_grpo_2n \
     -l select="${NNODES}" \
     -l place=scatter \
     -l walltime="${WALLTIME}" \
     -l filesystems="${PBS_FILESYSTEMS}" \
     -q "${PBS_QUEUE}" \
     -A "${PBS_ACCOUNT}" \
     -j oe \
     -o "${LOG_DIR}/" \
     -v "${VARS}" \
     "${WF_DIR}/run_grpo.sh"