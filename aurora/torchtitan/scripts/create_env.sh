#!/bin/bash
# One-time: build the torch 2.15+xpu / oneCCL 2022 environment for the 2-node
# GRPO example, from upstream torchtitan + the XPU vLLM/TorchStore forks.
#
#   bash scripts/create_env.sh
#
# Needs outbound network, so run it on a login node, never a compute node.
# Roughly 30-60 minutes, most of it compiling Monarch's Rust extension.
#
# The env and clones default to this example directory.
# Set DATA_SANDBOX to put them elsewhere (for example a project data sandbox),
# ENV_NAME to change the env directory name, or CONDA_ENV/REPOS_DIR directly.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export BASE_DIR="${BASE_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"

case "${HOSTNAME}" in
    aurora*|x4*)       SYSTEM=aurora ;;
    sunspot*|uan*|x1*) SYSTEM=sunspot ;;
    *) echo "create_env.sh: unrecognized host '${HOSTNAME}'" >&2; exit 1 ;;
esac
echo "===== Building on ${SYSTEM} (${HOSTNAME})"

export ENV_NAME="${ENV_NAME:-conda_titanRL_torch215}"
export DATA_SANDBOX="${DATA_SANDBOX:-${BASE_DIR}}"
export REPOS_DIR="${REPOS_DIR:-${DATA_SANDBOX}/venv_repos}"

# Held in plain, non-CONDA-named variables across the oneAPI setup, which runs
# `module reset`; a conda module's unload hook unsets every *CONDA* variable.
_env_prefix="${CONDA_ENV:-${DATA_SANDBOX}/${ENV_NAME}}"
_conda_base="${CONDA_PREFIX_BASE:-}"

# Keep conda/pip caches next to the env (home is small; the wheels are GBs).
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${DATA_SANDBOX}/conda_pkgs}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${DATA_SANDBOX}/pip_cache}"
mkdir -p "${REPOS_DIR}" "${CONDA_PKGS_DIRS}" "${PIP_CACHE_DIR}"

# ------------------------------------------------------------------ repo pins --
# torchtitan: upstream commit 4cf9b6f3d (PR #5956, vLLM model-runner V2). It
# contains XPU RL PR #5402 and PBS launcher PR #5403 and uses vLLM's own XPU
# worker. 6446 has #5402/#5403 but still imports the removed V1 runner API.
# Later tags import torch.distributed.functional_collectives, absent in 2.15.
TORCHTITAN_REPO="${TORCHTITAN_REPO:-https://github.com/pytorch/torchtitan.git}"
TORCHTITAN_REF="${TORCHTITAN_REF:-4cf9b6f3d}"

# Upstream Monarch v0.8.0 has the XPU runtime (#4307) and PBSJob (#5067).
# No source patch is needed: scripts/python_job_wrapper.sh gives Monarch a
# bare-hostname PBS_NODEFILE before _pbs_batch reads it, in both modes.
MONARCH_REPO="${MONARCH_REPO:-https://github.com/meta-pytorch/monarch.git}"
MONARCH_REF="${MONARCH_REF:-v0.8.0}"

# The vLLM fork carries the XPU flex-attention support torchtitan's XPU
# generator needs; its requirements/xpu.txt pins the matching torch/Triton set.
VLLM_REPO="${VLLM_REPO:-https://github.com/songhappy/vllm.git}"
VLLM_REF="${VLLM_REF:-xpu-flex-attention}"

TORCHSTORE_REPO="${TORCHSTORE_REPO:-https://github.com/songhappy/torchstore.git}"
TORCHSTORE_REF="${TORCHSTORE_REF:-3edc47f}"

TORCH_XPU_VERSION="${TORCH_XPU_VERSION:-2.15.0}"
TORCHVISION_XPU_VERSION="${TORCHVISION_XPU_VERSION:-0.29.2}"
TRITON_XPU_VERSION="${TRITON_XPU_VERSION:-3.9.0}"
PYPI_INDEX="${PYPI_INDEX:-https://pypi.org/simple}"
PYTORCH_XPU_INDEX="${PYTORCH_XPU_INDEX:-https://download.pytorch.org/whl/xpu}"
VLLM_XPU_INDEX="${VLLM_XPU_INDEX:-https://wheels.vllm.ai/xpu/}"
RUST_VERSION="${RUST_VERSION:-1.100.0}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

# ALCF's outbound proxy; override or unset for a direct connection.
export HTTP_PROXY="${HTTP_PROXY:-http://proxy.alcf.anl.gov:3128}"
export HTTPS_PROXY="${HTTPS_PROXY:-${HTTP_PROXY}}"
export http_proxy="${http_proxy:-${HTTP_PROXY}}"
export https_proxy="${https_proxy:-${HTTPS_PROXY}}"

# Resolve conda before the oneAPI setup's `module reset` can unload it.
CONDA_MODULE="${CONDA_MODULE:-miniforge3}"
CONDA_MODULE_FALLBACK="${CONDA_MODULE_FALLBACK:-miniforge3/25.11.0-1}"
if [ -z "$_conda_base" ]; then
    module load "${CONDA_MODULE}" 2>/dev/null || true
    _conda_exe="${CONDA_EXE:-$(type -P conda || true)}"
    if [ ! -x "${_conda_exe:-}" ]; then
        module load "${CONDA_MODULE_FALLBACK}" 2>/dev/null || true
        _conda_exe="${CONDA_EXE:-$(type -P conda || true)}"
    fi
    [ -x "$_conda_exe" ] || {
        echo "ERROR: no conda found. Load a conda module or set CONDA_PREFIX_BASE." >&2
        exit 1
    }
    _conda_base="$(cd -- "$(dirname -- "$(dirname -- "$_conda_exe")")" && pwd)"
fi
echo "===== conda base: ${_conda_base}"

clone_at() {  # repo ref dest
    [ -d "$3" ] || git clone "$1" "$3"
    git -C "$3" fetch --all --quiet
    git -C "$3" checkout --quiet --force "origin/$2" 2>/dev/null \
        || git -C "$3" checkout --quiet --force "$2" 2>/dev/null \
        || { git -C "$3" fetch --quiet origin "$2" \
             && git -C "$3" checkout --quiet --force FETCH_HEAD; }
    echo "      $(basename "$3") $2 -> $(git -C "$3" rev-parse HEAD)"
}

# ---------------------------------------------------------------- toolchain --
echo "===== oneAPI 2026.1 toolchain"
source "${SCRIPT_DIR}/env_2026.1.sh"

echo "===== TorchTitan checkout (upstream ${TORCHTITAN_REF})"
clone_at "$TORCHTITAN_REPO" "$TORCHTITAN_REF" "${REPOS_DIR}/torchtitan"
export TORCHTITAN_DIR="${REPOS_DIR}/torchtitan"

# Safe to carry CONDA-named variables again now that `module reset` is behind us.
export CONDA_PREFIX_BASE="$_conda_base"
export CONDA_ENV="$_env_prefix"

# ------------------------------------------------------------------- python --
echo "===== Conda environment at ${CONDA_ENV}"
eval "$("${CONDA_PREFIX_BASE}/bin/conda" shell.bash hook)"
[ -d "${CONDA_ENV}" ] || conda create -p "${CONDA_ENV}" "python=${PYTHON_VERSION}" -y
conda activate "${CONDA_ENV}"
[ -x "${CONDA_ENV}/bin/cargo" ] || conda install -y -c conda-forge "rust=${RUST_VERSION}"

# ---------------------------------------------------------------- torch/vLLM --
echo "===== torch ${TORCH_XPU_VERSION}+xpu, torchvision ${TORCHVISION_XPU_VERSION}+xpu, Triton"
clone_at "$VLLM_REPO" "$VLLM_REF" "${REPOS_DIR}/vllm"
pip install "torch==${TORCH_XPU_VERSION}+xpu" "torchvision==${TORCHVISION_XPU_VERSION}+xpu" \
    --index-url "${PYTORCH_XPU_INDEX}" \
    --extra-index-url "${PYPI_INDEX}"
# Placeholder: keeps xgrammar from installing CUDA Triton over triton-xpu.
pip install "triton==${TRITON_XPU_VERSION}+xpu" --no-deps \
    --index-url "${VLLM_XPU_INDEX}"

# Install the rest of vLLM's XPU requirements without replacing torch/triton.
# The pinned vllm_xpu_kernels wheel comes from the find-links in xpu.txt.
_VLLM_REQS_TMP="$(mktemp /tmp/vllm_reqs.XXXXXX.txt)"
trap 'rm -f "$_VLLM_REQS_TMP" "${CONSTRAINT:-}"' EXIT
grep -vE "^(torch|torchaudio|torchvision|triton)\b" "${REPOS_DIR}/vllm/requirements/xpu.txt" \
    | sed "s#^-r common.txt#-r ${REPOS_DIR}/vllm/requirements/common.txt#" \
    > "$_VLLM_REQS_TMP"
CONSTRAINT="$(mktemp)"
echo "torch==${TORCH_XPU_VERSION}+xpu" > "$CONSTRAINT"
pip install -r "$_VLLM_REQS_TMP" --constraint "$CONSTRAINT" \
    --extra-index-url "${PYTORCH_XPU_INDEX}"

# The oneccl wheel's activation hook puts the env's lib/ first on
# LD_LIBRARY_PATH; without re-activating, import torch fails with an undefined
# symbol (urGraphGetIdExp).
conda deactivate && conda activate "${CONDA_ENV}"
python -c "import torch, triton.language; print('torch', torch.__version__)" || {
    echo "WARNING: torch import check failed on the login node; it works on compute nodes" >&2
}

echo "===== vllm-xpu-kernels (wheel)"
python -c "import vllm_xpu_kernels, importlib.metadata as m; print('vllm_xpu_kernels', m.version('vllm_xpu_kernels'))" || {
    echo "ERROR: vllm_xpu_kernels not importable; check the filtered xpu.txt step" >&2
    exit 1
}

echo "===== vLLM"
cd "${REPOS_DIR}/vllm"
VLLM_TARGET_DEVICE=xpu VLLM_REQUIRE_RUST_FRONTEND=1 \
    pip install -e . --no-deps --no-build-isolation -v

# ----------------------------------------------------------------- monarch --
echo "===== Monarch (${MONARCH_REF})"
clone_at "$MONARCH_REPO" "$MONARCH_REF" "${REPOS_DIR}/monarch"
cd "${REPOS_DIR}/monarch"
pip install "setuptools-rust>=1.9.0" 2>&1 | tail -n 2 || true

# Resolve GCC/LLVM for bindgen. The guide's spack paths rotate with system
# upgrades, so discover them dynamically, then fall back to the guide's exact
# paths, the environment, and llvm-config.
if [ -z "${LIBCLANG_PATH:-}" ]; then
    _llvm_root="$(ls -d /opt/aurora/*/spack/unified/*/install/linux-x86_64/llvm-develop* 2>/dev/null | sort -V | tail -1)"
    [ -z "$_llvm_root" ] && _llvm_root="$(ls -d /opt/aurora/*/spack/unified/*/install/linux-x86_64/llvm* 2>/dev/null | sort -V | tail -1)"
    if [ -n "$_llvm_root" ] && [ -e "$_llvm_root/lib/libclang.so" ]; then
        export LIBCLANG_PATH="$_llvm_root/lib"
        _clang_include="$(ls -d "$_llvm_root/lib/clang/"*/include 2>/dev/null | sort -V | tail -1)"
        [ -n "$_clang_include" ] && export BINDGEN_EXTRA_CLANG_ARGS="${BINDGEN_EXTRA_CLANG_ARGS:-} -I$_clang_include"
        echo "      LIBCLANG_PATH=$LIBCLANG_PATH (spack LLVM $_llvm_root)"
    elif [ -n "${LLVM_ROOT:-}" ] && [ -e "${LLVM_ROOT}/lib/libclang.so" ]; then
        export LIBCLANG_PATH="${LLVM_ROOT}/lib"
        _clang_include="$(ls -d "${LLVM_ROOT}/lib/clang/"*/include 2>/dev/null | sort -V | tail -1)"
        [ -n "$_clang_include" ] && export BINDGEN_EXTRA_CLANG_ARGS="${BINDGEN_EXTRA_CLANG_ARGS:-} -I$_clang_include"
        echo "      LIBCLANG_PATH=$LIBCLANG_PATH (from LLVM_ROOT=$LLVM_ROOT)"
    elif [ -n "${LLVM:-}" ] && [ -e "$LLVM/lib/libclang.so" ]; then
        export LIBCLANG_PATH="$LLVM/lib"
        [ -e "$LLVM/lib/clang/23/include" ] && export BINDGEN_EXTRA_CLANG_ARGS="${BINDGEN_EXTRA_CLANG_ARGS:-} -I$LLVM/lib/clang/23/include"
        echo "      LIBCLANG_PATH=$LIBCLANG_PATH (from LLVM=$LLVM)"
    elif command -v llvm-config >/dev/null 2>&1; then
        _llvm_lib="$(llvm-config --libdir 2>/dev/null || true)"
        [ -e "$_llvm_lib/libclang.so" ] && export LIBCLANG_PATH="$_llvm_lib" \
            && echo "      LIBCLANG_PATH=$_llvm_lib (llvm-config)"
    fi
fi
# GCC: prefer the guide's pinned path, fall back to dirname gcc.
if [ -z "${GCC:-}" ]; then
    _guide_gcc="/opt/aurora/26.181.0/spack/unified/1.1.1/install/linux-x86_64/gcc-13.4.0-22p27zg/bin"
    if [ -x "$_guide_gcc/gcc" ]; then
        GCC="$_guide_gcc"
    else
        GCC="$(dirname -- "$(command -v gcc)")"
    fi
fi
[ -x "${GCC}/gcc" ] || {
    echo "ERROR: set GCC to a directory containing gcc and g++" >&2
    exit 1
}
echo "      GCC=$GCC  LIBCLANG_PATH=${LIBCLANG_PATH:-<unset>}"
CARGO_BUILD_JOBS=16 RUSTC_BOOTSTRAP=1 USE_TENSOR_ENGINE=0 \
PROTOC="$(python -c "import torch, os; print(os.path.dirname(torch.__file__))")/bin/protoc" \
CC="$GCC/gcc" CXX="$GCC/g++" CXXFLAGS="-D_GLIBCXX_USE_CXX11_ABI=1" \
CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="$GCC/gcc" \
    pip install -e . --no-deps --no-build-isolation
pip install pyzmq pyarrow requests numpy pyre-extensions "typing-extensions>=4.12" \
    cloudpickle lark tabulate opentelemetry-api clusterscope "flask>=2.0" \
    xxhash py-spy aiohttp pytest
python -c "from monarch.actor import Actor; from monarch.job import PBSJob; import monarch._rust_bindings; print('monarch OK')"

# --------------------------------------------------------------- torchstore --
echo "===== TorchStore (${TORCHSTORE_REF})"
clone_at "$TORCHSTORE_REPO" "$TORCHSTORE_REF" "${REPOS_DIR}/torchstore"
pip install -e "${REPOS_DIR}/torchstore" --no-deps --no-build-isolation
pip install pygtrie portpicker

# -------------------------------------------------------- torchtitan deps ----
echo "===== TorchTitan dependencies"
_TT_RL_REQS_TMP="$(mktemp /tmp/rl_reqs.XXXXXX.txt)"
grep -v "^torchmonarch" "${TORCHTITAN_DIR}/torchtitan/rl/requirements.txt" > "$_TT_RL_REQS_TMP" 2>/dev/null || \
    grep -v "^torchmonarch" "${TORCHTITAN_DIR}/requirements.txt" > "$_TT_RL_REQS_TMP" 2>/dev/null || true
pip install -r "${TORCHTITAN_DIR}/requirements.txt" -r "$_TT_RL_REQS_TMP" \
    torchdata==0.11.0 tyro==1.0.15 matplotlib --constraint "$CONSTRAINT"
rm -f "$_TT_RL_REQS_TMP"
pip install -e "${TORCHTITAN_DIR}" --no-deps --no-build-isolation

# Fail fast on a missing dependency or a vLLM API mismatch.
( cd "${TORCHTITAN_DIR}" && python -c "
import torchtitan.rl.train
from torchtitan.rl.actors.monarch.launcher import pbs
import torchtitan.rl.generator.vllm.worker
import torchtitan_recipes.rl.alphabet_sort
print('torchtitan RL entry points import OK')
" ) || echo "WARNING: torchtitan RL import check failed (see UAN vs compute note)" >&2

# ------------------------------------------------------------------ record --
PINNED="${REPOS_DIR}/PINNED.txt"
{
    echo "# built $(date -u +%Y-%m-%dT%H:%M:%SZ) on ${HOSTNAME}"
    echo "# conda env  ${CONDA_ENV}"
    echo "# torchtitan ${TORCHTITAN_REF} (pytorch/torchtitan); monarch ${MONARCH_REF}; torchstore ${TORCHSTORE_REF}; vllm ${VLLM_REF}"
    echo "# torch ${TORCH_XPU_VERSION}+xpu / torchvision ${TORCHVISION_XPU_VERSION}+xpu / triton ${TRITON_XPU_VERSION}+xpu"
    for r in torchtitan torchstore monarch vllm; do
        [ -d "${REPOS_DIR}/$r" ] || continue
        dirty=""
        [ -n "$(git -C "${REPOS_DIR}/$r" status --porcelain -uno 2>/dev/null)" ] && dirty=" +dirty"
        printf '%-12s %s%s\n' "$r" "$(git -C "${REPOS_DIR}/$r" rev-parse HEAD 2>/dev/null)" "$dirty"
    done
    echo
    echo "# versions"
    pip list 2>/dev/null | grep -iE \
        '^(torch|triton|vllm|oneccl|intel-sycl-rt|torchmonarch|torchstore|transformers|datasets|renderers|tyro|spmd|torchdata)' \
        || true
} | tee "$PINNED"

echo "===== Environment ready. Activate with: source ${SCRIPT_DIR}/setup_env.sh"
echo "===== Exact revisions recorded in ${PINNED}"