#!/bin/bash

python -m src.rosettasim.eval.pipeline run \
  --task short \
  --model rosettasim \
  --backend trajtok
