#!/bin/bash

python -m src.rosettasim.eval.pipeline run \
  --task long \
  --model smart \
  --backend trajtok \
  ++name=smart_long
