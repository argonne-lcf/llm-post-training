#!/bin/bash
# PBSLauncher python_exe wrapper, used identically by batch and interactive
# runs. It does two things before exec'ing the real interpreter:
#
# 1. Give Monarch a PBS_NODEFILE it can use. Sunspot's nodefile names the HSN
#    interface (<node>-hsn0.<domain>), which PALS rejects in --hosts and which
#    differs from the hostname workers advertise. Write a bare-hostname copy
#    into the run's dump folder and export it. The wrapper runs before
#    `monarch._src.job._pbs_batch` reads the file, so no Monarch patch is
#    needed. The client inherits the sanitized path and leaves it alone.
# 2. Warm the page cache for torch. Monarch's SetupActor imports torch under a
#    hardcoded 10s status timeout; a cold-node import can exceed it and the
#    actor is declared failed. The import here happens outside that monitor.

if [ -n "${PBS_NODEFILE:-}" ] && [ -f "${PBS_NODEFILE}" ]; then
    _sanitized_dir="${TORCHTITAN_RL_DUMP_FOLDER:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/outputs}/launcher"
    _sanitized="${_sanitized_dir}/pbs_nodefile"
    if [ "${PBS_NODEFILE}" != "${_sanitized}" ] && grep -qE '[-.]hsn' "${PBS_NODEFILE}"; then
        mkdir -p "${_sanitized_dir}" || exit 1
        _sanitized_dir="$(cd -- "${_sanitized_dir}" && pwd)"
        _sanitized="${_sanitized_dir}/pbs_nodefile"
        _tmp="${_sanitized}.$$"
        # Keep node order: sort -u would change which node is trainer.
        sed 's/[-.]hsn.*//' "${PBS_NODEFILE}" | awk 'NF && !seen[$0]++' > "${_tmp}" || exit 1
        mv -f "${_tmp}" "${_sanitized}" || exit 1
        export PBS_NODEFILE="${_sanitized}"
    fi
fi

if [ -n "${CONDA_ENV:-}" ] && [ -x "${CONDA_ENV}/bin/python" ]; then
    PYTHON="${CONDA_ENV}/bin/python"
elif [ -n "${DATA_SANDBOX:-}" ] && [ -x "${DATA_SANDBOX}/${ENV_NAME:-conda_titanRL_torch215}/bin/python" ]; then
    PYTHON="${DATA_SANDBOX}/${ENV_NAME:-conda_titanRL_torch215}/bin/python"
else
    PYTHON="$(command -v python)"
fi
"${PYTHON}" -c "import torch" >/dev/null 2>&1 || true
exec "${PYTHON}" "$@"