#!/bin/bash
# oneCCL and PALS settings for ALCF Aurora/Sunspot.
# Sourced by launcher scripts before mpiexec, and again inside each rank.
#
# One configuration for both systems. Keep it minimal: this is the set under
# which FSDP2 has actually been observed to train here, and adding the
# Aurora-style collective tuning back (CCL_ATL_SYNC_COLL, CCL_OP_SYNC,
# CCL_KVS_MODE=mpi, CCL_CONFIGURATION, CCL_ALLREDUCE_SCALEOUT, CCL_BCAST,
# FI_CXI_*) reintroduced a hang in which every rank spins in sched_yield
# inside ccl_allgather -> urEventWait and FSDP2's first parameter all-gather
# never returns.
#
# Values are overridable ONLY through an OVERRIDE_ prefix, never through the
# bare name: `module load frameworks` sets several of these itself, and a plain
# ${VAR:-default} would silently let the module win.

export CCL_PROCESS_LAUNCHER=none

# The transport must match the launcher. With CCL_PROCESS_LAUNCHER=none oneCCL
# does not bootstrap its topology from the launcher, which is what the `mpi`
# transport relies on; `mpi` then hangs. Measured on Sunspot, 1 node /
# 12 tiles, with repro_allgather.py: none+mpi dies, none+ofi completes in
# 0.09 s. If the launcher is ever set back to pmix, `mpi` becomes the correct
# pairing again -- change both together, never one alone.
export CCL_ATL_TRANSPORT="${OVERRIDE_CCL_ATL_TRANSPORT:-ofi}"

# Number of oneCCL progress threads. Set explicitly so the value is part of
# the recorded configuration rather than whatever the stack defaults to, but
# note it is currently a no-op: oneCCL logs a "value of X changed to be Y"
# warning for every variable it takes from the environment, and no such line
# appears for CCL_WORKER_COUNT, so 1 already is the default in this version.
export CCL_WORKER_COUNT="${OVERRIDE_CCL_WORKER_COUNT:-1}"
unset CCL_WORKER_AFFINITY

# The frameworks module can leave ONEAPI_DEVICE_SELECTOR=level_zero:gpu, under
# which Triton-XPU compilation has been seen to fail with SYCL "No device of
# requested type" on multi-tile runs. Both backends must be listed.
export ONEAPI_DEVICE_SELECTOR="${OVERRIDE_ONEAPI_DEVICE_SELECTOR:-opencl:gpu;level_zero:gpu}"

export TORCH_CPP_LOG_LEVEL="${OVERRIDE_TORCH_CPP_LOG_LEVEL:-ERROR}"

export PALS_PING_PERIOD=240
export PALS_RPC_TIMEOUT=240
