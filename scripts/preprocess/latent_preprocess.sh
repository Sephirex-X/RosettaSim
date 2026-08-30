#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

python -m src.rosettasim.eval.rte.prepare latents \
    --val_raw_dir "$PREPROCESSED_WAYMO/validation" \
    --save_path "$PREPROCESSED_SD_LATENTS"
