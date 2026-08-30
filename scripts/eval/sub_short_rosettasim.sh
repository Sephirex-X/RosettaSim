#!/bin/bash

python -m src.rosettasim.eval.pipeline rollout \
  --task short \
  --model rosettasim \
  ++name=rosettasim_submission \
  '++rollout_gpus=[0]' \
  ++rollout_workers_per_gpu=1 \
  ++data.val_raw_dir=your_path_to_testing_data
python -m src.rosettasim.eval.pipeline submission \
  --task short \
  --model rosettasim \
  ++name=rosettasim_submission \
  '++rollout_gpus=[0]' \
  ++rollout_workers_per_gpu=1 \
  ++data.val_raw_dir=your_path_to_testing_data
