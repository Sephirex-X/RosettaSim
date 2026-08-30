#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

cd "$REPO_ROOT"


python -m src.rosettasim.eval.rte.prepare global-features \
    --log_dir "$PREPROCESSED_WAYMO" \
    --save_dir "$RTE_LOG_FEATURES_DIR" \
    --no_batch \
    --dump_log \
    --aggregate_log
