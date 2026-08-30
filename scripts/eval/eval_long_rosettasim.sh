#!/bin/bash

python -m src.rosettasim.eval.pipeline run \
  --task long \
  --model rosettasim \
  --backend trajtok \
  ++name=rosettasim_long 