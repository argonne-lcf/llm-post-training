#!/bin/bash
# oneAPI 2026.1 toolchain for the torch 2.15 XPU stack; sourced by
# setup_env.sh and create_env.sh (override with ONEAPI_ENV_SCRIPT).
#
# torch 2.15+xpu ships the oneAPI 2026.1 SYCL runtime (libsycl.so.9). Never
# mix it with a oneAPI 2025.x environment (libsycl.so.8): two SYCL runtimes in
# one process segfault in sycl::device::get_backend().

# This file may be sourced more than once. `module reset` unloads the
# miniforge3 module, whose unload hook unsets every *CONDA* variable, so hold
# them across the reset.
_pre_conda_prefix_base="${CONDA_PREFIX_BASE:-}"
_pre_conda_env="${CONDA_ENV:-}"
ONEAPI_MODULE="${ONEAPI_MODULE:-oneapi/release/2026.1.0}"
GCC_MODULE="${GCC_MODULE:-gcc/14.3.0}"
ONEAPI_VERSION="${ONEAPI_VERSION:-2026.1}"
module reset 2>/dev/null || true
module load "${ONEAPI_MODULE}" "${GCC_MODULE}" 2>/dev/null || true
[ -n "${_pre_conda_prefix_base}" ] && export CONDA_PREFIX_BASE="${_pre_conda_prefix_base}"
[ -n "${_pre_conda_env}" ] && export CONDA_ENV="${_pre_conda_env}"
unset _pre_conda_prefix_base _pre_conda_env

if ! icpx --version 2>/dev/null | head -1 | grep -q "${ONEAPI_VERSION//./\.}"; then
    echo "ERROR: env_2026.1.sh expected icpx ${ONEAPI_VERSION}, got: $(icpx --version 2>&1 | head -1)" >&2
fi

# The 2026.1 module sets COMPOSITE (one device per card). The launchers use
# one tile per process, so FLAT is required.
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
unset ZE_ENABLE_API_TRACING ZE_ENABLE_PCI_ID_DEVICE_ORDER

# PBS cgroups cap tasks per node (8192 on Aurora). Uncapped thread pools sized
# to the core count exhaust that at 8-12 tiles and the job dies in clone().
# The opt-out names are TITAN_XPU_* because PBS exports OMP_NUM_THREADS=208.
export OMP_NUM_THREADS=${TITAN_XPU_OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS=${TITAN_XPU_MKL_NUM_THREADS:-$OMP_NUM_THREADS}
export OPENBLAS_NUM_THREADS=${TITAN_XPU_OPENBLAS_NUM_THREADS:-1}
export TOKIO_WORKER_THREADS=${TITAN_XPU_TOKIO_WORKER_THREADS:-4}