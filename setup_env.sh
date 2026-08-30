#!/bin/bash
# general path related 
export ROSETTASIM_PROJECT_ROOT="${ROSETTASIM_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export RAW_WAYMO='data/waymo_open_dataset_motion_v_1_2_1/uncompressed/scenario'
export PREPROCESSED_WAYMO='data/waymo_processed'
export SD_CKPT_PATH='your checkpoint path for last_scenariodreamer_autoenc.ckpt'
export PREPROCESSED_SD_LATENTS=${PREPROCESSED_WAYMO}/waymo_sd_latents
    
# Training paths. Override these before sourcing this file for another machine.
export PRETRAIN_MOTION_ENC='your checkpoint path for smart'
export ROSETTASIM_OUTPUT_ROOT="${ROSETTASIM_PROJECT_ROOT}/output"
export ROSETTASIM_TRAIN_RAW_DIR="${PREPROCESSED_WAYMO}/training"
export ROSETTASIM_QWEN_MODEL_PATH="Qwen/Qwen2.5-0.5B-Instruct"

#RTE related
export WAYMO_VALIDATION_TFRECORDS='waymo_open_dataset_motion_v_1_3_0/uncompressed/tf_example/validation/validation_tfexample.tfrecord@150' # optional if you use waymax as long-term backend, if you use trajtok as long-term backend, this is not required
export RTE_LOG_FEATURES_DIR=${PREPROCESSED_WAYMO}/log_features
export RTE_VALIDATION_DATA_DIR=${PREPROCESSED_WAYMO}/validation

# misc
export LOGLEVEL="${LOGLEVEL:-INFO}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-3}"
export TF_USE_LEGACY_KERAS="${TF_USE_LEGACY_KERAS:-1}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="${PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION:-python}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_ALLOCATOR="${XLA_PYTHON_CLIENT_ALLOCATOR:-platform}"
