#!/bin/bash
# Per-shell: load oneAPI 2026.1, activate the torch 2.15 env built by
# create_env.sh, and set the site paths the upstream launchers do not default
# correctly for Aurora/Sunspot.
#
#   source scripts/setup_env.sh
#
# Safe to source more than once. Do not enable `set -u` around it: Lmod's
# `module` function reads unset variables.

_SETUP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" && pwd)"
export BASE_DIR="${BASE_DIR:-$(cd -- "${_SETUP_DIR}/.." && pwd)}"

if [ -z "${SYSTEM:-}" ]; then
    case "${HOSTNAME}" in
        aurora*|x4*)       SYSTEM=aurora  ;;
        sunspot*|uan*|x1*) SYSTEM=sunspot ;;
        *) echo "setup_env.sh: unrecognized host '${HOSTNAME}'" >&2 ;;
    esac
fi
export SYSTEM
# Site-specific; set these in the submitting shell (the submit wrapper
# requires them). No queue, filesystem or allocation is hard-coded here.
export PBS_QUEUE="${PBS_QUEUE:-}"
export PBS_FILESYSTEMS="${PBS_FILESYSTEMS:-}"

export ENV_NAME="${ENV_NAME:-conda_titanRL_torch215}"
export DATA_SANDBOX="${DATA_SANDBOX:-${BASE_DIR}}"
export REPOS_DIR="${REPOS_DIR:-${DATA_SANDBOX}/venv_repos}"
export TORCHTITAN_DIR="${TORCHTITAN_DIR:-${REPOS_DIR}/torchtitan}"

# Held in plain, non-CONDA-named variables across the toolchain setup below,
# which runs `module reset`.
_env_prefix="${CONDA_ENV:-${DATA_SANDBOX}/${ENV_NAME}}"
_conda_base="${CONDA_PREFIX_BASE:-}"

# oneAPI 2026.1 (same toolchain for torch 2.14 and 2.15). Never source a
# oneAPI 2025.x environment in the same shell: two SYCL runtimes segfault.
export ONEAPI_ENV_SCRIPT="${ONEAPI_ENV_SCRIPT:-${_SETUP_DIR}/env_2026.1.sh}"
if [ -r "${ONEAPI_ENV_SCRIPT}" ]; then
    source "${ONEAPI_ENV_SCRIPT}"
elif [ -r "${TORCHTITAN_DIR}/scripts/rl/xpu/env_torch215.sh" ]; then
    source "${TORCHTITAN_DIR}/scripts/rl/xpu/env_torch215.sh"
elif [ -r "${TORCHTITAN_DIR}/scripts/rl/xpu/env_torch214.sh" ]; then
    source "${TORCHTITAN_DIR}/scripts/rl/xpu/env_torch214.sh"
else
    echo "setup_env.sh: ${ONEAPI_ENV_SCRIPT} not found; run scripts/create_env.sh first" >&2
fi

CONDA_MODULE="${CONDA_MODULE:-miniforge3}"
CONDA_MODULE_FALLBACK="${CONDA_MODULE_FALLBACK:-miniforge3/25.11.0-1}"
if [ -z "$_conda_base" ]; then
    module load "${CONDA_MODULE}" 2>/dev/null || true
    _conda_exe="${CONDA_EXE:-$(type -P conda || true)}"
    if [ ! -x "${_conda_exe:-}" ]; then
        module load "${CONDA_MODULE_FALLBACK}" 2>/dev/null || true
        _conda_exe="${CONDA_EXE:-$(type -P conda || true)}"
    fi
    [ -x "$_conda_exe" ] && _conda_base="$(cd -- "$(dirname -- "$(dirname -- "$_conda_exe")")" && pwd)"
fi
export CONDA_PREFIX_BASE="$_conda_base"
export CONDA_ENV="$_env_prefix"
if [ -n "${CONDA_PREFIX_BASE}" ] && [ -d "${CONDA_ENV}" ]; then
    eval "$("${CONDA_PREFIX_BASE}/bin/conda" shell.bash hook)"
    conda activate "${CONDA_ENV}"
else
    echo "setup_env.sh: WARNING: ${CONDA_ENV} not activated; run scripts/create_env.sh" >&2
fi

# conda puts its own Intel MPI first on PATH. Prefer Cray PALS: the reference
# launcher probes both the Sunspot (/opt/cray/pals/bin) and Aurora
# (/opt/cray/pals/1.8/bin) locations. PALS_BIN and MPIEXEC remain overridable.
if [ -z "${MPIEXEC:-}" ]; then
    for _pals_dir in "${PALS_BIN:-}" /opt/cray/pals/bin /opt/cray/pals/1.8/bin; do
        [ -n "${_pals_dir}" ] || continue
        if [ -x "${_pals_dir}/mpiexec" ]; then
            PALS_BIN="${_pals_dir}"
            MPIEXEC="${_pals_dir}/mpiexec"
            break
        fi
    done
    unset _pals_dir
fi
if [ -n "${PALS_BIN:-}" ] && [ -x "${PALS_BIN}/mpiexec" ]; then
    case ":${PATH}:" in
        *":${PALS_BIN}:"*) ;;
        *) export PATH="${PALS_BIN}:${PATH}" ;;
    esac
fi
export PALS_BIN="${PALS_BIN:-}"
if [ -n "${MPIEXEC:-}" ]; then export MPIEXEC; fi

# Model and dataset. Defaults next to the env/clones; point DATA_MODEL_PATH at
# a project filesystem if the example directory is on a small home quota.
export DATA_MODEL_PATH="${DATA_MODEL_PATH:-${DATA_SANDBOX}/huggingface}"
export HF_MODEL_REPO="${HF_MODEL_REPO:-Qwen/Qwen3-0.6B}"
export HF_ASSETS_PATH="${HF_ASSETS_PATH:-${DATA_MODEL_PATH}/${HF_MODEL_REPO}}"
export HF_DATA_REPO="${HF_DATA_REPO:-kalomaze/alphabetic-arxiv-authors-it1}"

# The launchers run offline and never set HF_HOME; without this they look in
# ~/.cache/huggingface and fail to find the dataset.
export HF_HOME="${HF_HOME:-${DATA_MODEL_PATH}/cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
[ -f "${HF_HOME}/token" ] && export HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME}/token")}"

# Node-local, not $HOME and not an inherited TMPDIR: home is shared, and one
# Inductor cache written concurrently by every node is slow and corrupts.
# Matches the reference's /tmp intent (fabric_env.sh also forces TMPDIR=/tmp).
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/${USER}/torchinductor_xpu}"

# Monarch's HostMesh::attach() barrier defaults to 60s, too tight here. The
# value is parsed by humantime, so the unit is required.
export HYPERACTOR_MESH_ATTACH_CONFIG_TIMEOUT="${HYPERACTOR_MESH_ATTACH_CONFIG_TIMEOUT:-300s}"

# torchtitan is installed editable. Each workflow launcher adds its own
# recipes directory; BASE_DIR is the shared torchtitan root.
if [[ ":${PYTHONPATH:-}:" != *":${BASE_DIR}:"* ]]; then
    export PYTHONPATH="${BASE_DIR}:${PYTHONPATH:-}"
fi

export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-offline}"

# Rollout workers inherit the login-node proxy and would proxy localhost env
# steps through it. Keep loopback in both lists, preserving any site entries.
case ",${no_proxy:-}," in
    *,127.0.0.1,*) ;;
    *) no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost"; export no_proxy ;;
esac
case ",${NO_PROXY:-}," in
    *,127.0.0.1,*) ;;
    *) NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"; export NO_PROXY ;;
esac

echo "torchtitan: ${SYSTEM}, env ${CONDA_ENV} (torch $(${CONDA_ENV}/bin/python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo unknown))"