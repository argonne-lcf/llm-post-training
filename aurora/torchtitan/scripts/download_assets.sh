#!/bin/bash
# Download the model and dataset into $DATA_MODEL_PATH. Login node only (it is
# the only place with outbound network).
#   source scripts/setup_env.sh && bash scripts/download_assets.sh
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/setup_env.sh"

# This script needs the network; training shells export offline mode.
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE

export HTTP_PROXY="${HTTP_PROXY:-http://proxy.alcf.anl.gov:3128}"
export HTTPS_PROXY="${HTTPS_PROXY:-${HTTP_PROXY}}"
export http_proxy="${http_proxy:-${HTTP_PROXY}}"
export https_proxy="${https_proxy:-${HTTPS_PROXY}}"

# `hf download` can succeed and still exit non-zero (typer's Exit: 0 escapes),
# so judge by whether the files arrived.
fetch() {  # repo_id  repo_type  target  sentinel
    if [ -e "$3/$4" ]; then
        echo "===== Already present: $3"
        return
    fi
    echo "===== Downloading $1"
    hf download "$1" --repo-type="$2" --local-dir="$3" || true
    if [ ! -e "$3/$4" ]; then
        echo "ERROR: $1 did not produce $3/$4" >&2
        exit 1
    fi
}

fetch "${HF_MODEL_REPO}" model "${HF_ASSETS_PATH}" config.json
fetch "${HF_DATA_REPO}" dataset "${DATA_MODEL_PATH}/${HF_DATA_REPO}" alphabetic_names.jsonl

# The runs set HF_HUB_OFFLINE and HF_DATASETS_OFFLINE, so the dataset also has
# to be in the datasets cache that load_dataset consults.
echo "===== Warming the datasets cache"
python -c "
import os
from datasets import load_dataset
load_dataset('${HF_DATA_REPO}', split='train', cache_dir=os.environ['HF_DATASETS_CACHE'])
"

echo "===== Done. HF_ASSETS_PATH=${HF_ASSETS_PATH}"