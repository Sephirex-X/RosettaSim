#!/usr/bin/env bash

export WANDB_MODE="${WANDB_MODE:-offline}"
# export WANDB_PROJECT="${WANDB_PROJECT:-rosettasim}"

NUM_GPUS=8
TRAIN_CONFIG=./configs/train.yaml

torchrun \
  --standalone \
  --nproc_per_node "$NUM_GPUS" \
  --module src.rosettasim.train.train \
  --config "$TRAIN_CONFIG" \
  ++name=rosettasim_train_debug \
  "$@"
