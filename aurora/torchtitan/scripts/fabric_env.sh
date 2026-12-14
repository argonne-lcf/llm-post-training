#!/bin/bash
# Cray Slingshot / oneCCL environment for torchtitan RL on Aurora/Sunspot XPU.
# Sourced by the workflow launcher; the job inherits it. Set LIBFABRIC_ROOT to the Cray
# libfabric prefix (the directory containing lib64/libfabric.so.1).

if [ -z "${LIBFABRIC_ROOT:-}" ]; then
    LIBFABRIC_ROOT="$(ls -d /opt/cray/libfabric/*/ 2>/dev/null | sort -V | tail -1)"
    LIBFABRIC_ROOT="${LIBFABRIC_ROOT%/}"
fi
if [ -z "${LIBFABRIC_ROOT}" ] || [ ! -e "${LIBFABRIC_ROOT}/lib64/libfabric.so.1" ]; then
    echo "fabric_env.sh: ERROR: set LIBFABRIC_ROOT to the Cray libfabric prefix" >&2
    return 2 2>/dev/null || exit 2
fi
export LIBFABRIC_ROOT
# Point oneCCL/libfabric at the Cray provider explicitly; do not inherit a
# module-provided path to a different libfabric.
export CCL_OFI_LIBRARY_PATH="${LIBFABRIC_ROOT}/lib64/libfabric.so.1"
export LD_LIBRARY_PATH="${LIBFABRIC_ROOT}/lib64:${LD_LIBRARY_PATH:-}"
export FI_PROVIDER_PATH="${LIBFABRIC_ROOT}/lib64/libfabric"
# The module environment sets FI_PROVIDER=cxi,tcp;ofi_rxm. oneCCL 2022.1.2
# falls through to tcp;ofi_rxm and segfaults on compute nodes, so do not
# inherit it. A dedicated variable keeps an explicit override possible.
export FI_PROVIDER="${TITAN_XPU_FI_PROVIDER:-cxi}"
export CCL_ATL_TRANSPORT="${CCL_ATL_TRANSPORT:-ofi}"
export CCL_ATL_OFI_PROVIDER="${CCL_ATL_OFI_PROVIDER:-cxi}"
export FI_CXI_DEFAULT_CQ_SIZE="${FI_CXI_DEFAULT_CQ_SIZE:-131072}"
# The reference exported FI_CXI_OVFLOW_BUF_SIZE, a typo libfabric ignores, so
# its intended 8 MiB overflow buffer was never applied. Set the correct name.
export FI_CXI_OFLOW_BUF_SIZE=8388608
export FI_CXI_CQ_FILL_PERCENT="${FI_CXI_CQ_FILL_PERCENT:-20}"
export CCL_ALLREDUCE_SCALEOUT="${CCL_ALLREDUCE_SCALEOUT:-direct}"
export CCL_BCAST="${CCL_BCAST:-double_tree}"
export CCL_SYCL_SCALEOUT_HOST_BUF_SIZE="${CCL_SYCL_SCALEOUT_HOST_BUF_SIZE:-$((256 * 1024 * 1024))}"
export CCL_SYCL_BROADCAST_SCALEOUT_THRESHOLD="${CCL_SYCL_BROADCAST_SCALEOUT_THRESHOLD:-0}"
export SYCL_UR_USE_LEVEL_ZERO_V2="${SYCL_UR_USE_LEVEL_ZERO_V2:-1}"
export ZE_ENABLE_PCI_ID_DEVICE_ORDER="${ZE_ENABLE_PCI_ID_DEVICE_ORDER:-1}"
export TORCH_LLM_ALLREDUCE="${TORCH_LLM_ALLREDUCE:-1}"
# Node-local scratch. An inherited shared TMPDIR would put Inductor and other
# per-node caches back on a filesystem every node writes concurrently.
export TMPDIR=/tmp
# Monarch creates its unix-socket runtime dir under XDG_RUNTIME_DIR. PAM
# pre-sets it to /run/user/<uid>, which can disappear during a job and take
# the socket with it, so force node-local /tmp.
export XDG_RUNTIME_DIR=/tmp
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-hsn0}"
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-1}"
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HYPERACTOR_HOST_SPAWN_READY_TIMEOUT="${HYPERACTOR_HOST_SPAWN_READY_TIMEOUT:-300s}"
export HYPERACTOR_MESH_PROC_SPAWN_MAX_IDLE="${HYPERACTOR_MESH_PROC_SPAWN_MAX_IDLE:-300s}"
unset CCL_OP_SYNC CCL_WORKER_AFFINITY
# Monarch's provisioner sets a per-process single-tile mask; a global 12-tile
# mask is unnecessary and PALS rejects it.
unset ZE_AFFINITY_MASK
# Monarch uses HOSTNAME to decide which workers are local. PBS can export the
# same value on every node, so let it fall back to the kernel hostname instead.
unset HOSTNAME