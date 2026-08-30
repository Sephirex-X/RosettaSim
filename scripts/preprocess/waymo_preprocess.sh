#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATA_SPLIT="${DATA_SPLIT:-validation}"
# if you opts for WOSAC submission, we recommend to use the CAT-K repo.
# the performance on short-term under infgen style data-preprocessing is lower than the CAT-K one.

cd "$REPO_ROOT"
echo "Waymo raw data dir: $RAW_WAYMO"
echo "Waymo preprocessed data dir: $PREPROCESSED_WAYMO"
echo "Data split: $DATA_SPLIT"

python -m src.data_preprocess \
    --input_dir "$RAW_WAYMO" \
    --output_dir "$PREPROCESSED_WAYMO" \
    --split "$DATA_SPLIT" \
    --no_batch
python -m src.data_preprocess \
    --input_dir "$RAW_WAYMO" \
    --output_dir "$PREPROCESSED_WAYMO" \
    --split "$DATA_SPLIT" \
    --generate_meta_infos
