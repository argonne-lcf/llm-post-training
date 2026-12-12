#!/bin/bash
# Where models and the HuggingFace cache live, and which model to train.
# Separate from create_env.sh/setup_env.sh on purpose: those build and activate
# the Python environment and have nothing to do with assets.
#
# Sourced by download_assets.sh and run_grpo.sh. Every value is overridable;
# set them in your shell or your submit script to point somewhere else.
#
#   export HF_HOME=/lus/<fs>/projects/<project>/$USER/huggingface/cache
#   export DATA_MODEL_PATH=/lus/<fs>/projects/<project>/$USER/huggingface
#   source scripts/hf_env.sh

# /lus/<fs>/projects holds one directory per allocation, so there is no default
# that is right for everyone. Unset, these fall back to $HOME and say so,
# rather than silently filling a home quota with model weights.
if [ -z "${HF_HOME:-}" ] && [ -z "${DATA_MODEL_PATH:-}" ]; then
    echo "hf_env.sh: HF_HOME and DATA_MODEL_PATH unset, using ${HOME}/.cache/huggingface." \
         "Point them at a project filesystem to avoid the home quota, e.g." \
         "/lus/${FSYS:-<fs>}/projects/<project>/${USER}/huggingface{/cache,}" >&2
fi

export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"

# The token normally lives under HF_HOME, but HF_HOME is usually redirected to
# a project filesystem while `hf auth login` writes to the home cache.
export HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME}/token" 2>/dev/null \
    || cat "${HOME}/.cache/huggingface/token" 2>/dev/null)}"

export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export DATA_MODEL_PATH="${DATA_MODEL_PATH:-${HF_HOME}/local}"
export HF_MODEL_REPO="${HF_MODEL_REPO:-Qwen/Qwen3-0.6B}"
