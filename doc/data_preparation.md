# Data Preparation

This document describes the data layout expected by RosettaSim training and
evaluation. Waymo data and generated caches are local files and are not
distributed with this repository.

## 1. Environment

From the repository root, edit the placeholder paths for the local machine and
source the public path template:

```bash
source setup_env.sh
```
The important paths are:

| Variable | Meaning |
| --- | --- |
| `RAW_WAYMO` | Raw Waymo scenario directory |
| `PREPROCESSED_WAYMO` | Generated RosettaSim data directory |
| `PREPROCESSED_SD_LATENTS` | ScenarioDreamer latent cache |
| `RTE_LOG_FEATURES_DIR` | Long-term log feature cache |
| `RTE_VALIDATION_DATA_DIR` | Long-term validation data |
| `SD_CKPT_PATH` | ScenarioDreamer autoencoder checkpoint |
| `WAYMO_VALIDATION_TFRECORDS` | Optional Waymax validation TFRecords |

## 2. Waymo Data

Download the [Waymo Open Motion Dataset](https://waymo.com/open/download/).
The preprocessing scripts expect the following layout:

```text
data/
└── waymo_open_dataset_motion_v_1_2_1/
    └── uncompressed/
        └── scenario/
            ├── training/
            ├── validation/
            └── testing/
```

The raw scenario root is configured by `RAW_WAYMO`. The validation split is
used by the release evaluation scripts.


## 3. Waymo Preprocessing

The preprocessing wrapper converts raw scenarios into the cached format used
by training and evaluation:

```bash
bash scripts/preprocess/waymo_preprocess.sh
```

The output is written below `PREPROCESSED_WAYMO`:

```text
$PREPROCESSED_WAYMO/
├── training/
├── validation/
├── testing/                       # Optional
└── validation_tfrecords_splitted/
```

The wrapper defaults to the validation split. Select another split without
editing the script:

```bash
DATA_SPLIT=training bash scripts/preprocess/waymo_preprocess.sh
```

For short-term WOSAC evaluation, use the official CAT-K/SMART preprocessing
pipeline for both offline validation and online test submission. Its data
conversion matches the short-term protocol more closely.

## 4. Long-Term Log Features
### Option 1: Download from Hugging Face

The preprocessed log features are available from the
[RosettaSim WOMD examples dataset](https://huggingface.co/datasets/Sephirex-x/RosettaSim-WOMD-Examples),
subject to acceptance of the WOMD terms.

### Option 2: Process locally

Generate the cached log features required by the TrajTok and Waymax RTE
backends:

```bash
bash scripts/preprocess/global_feature_preprocess.sh
```

The output is:

```text
$RTE_LOG_FEATURES_DIR/
├── <scenario_id>.pkl
└── total_features.pkl
```

## 5. ScenarioDreamer Latents
Download the ScenarioDreamer autoencoder checkpoint from the
[ScenarioDreamer release resources](https://drive.google.com/drive/folders/1kGvNQleNL_FAn956ngdx2Ga0iQDRkX_8)
and set `SD_CKPT_PATH`.

### Option 1: Download from Hugging Face

The preprocessed ScenarioDreamer latents are available from the
[RosettaSim WOMD examples dataset](https://huggingface.co/datasets/Sephirex-x/RosettaSim-WOMD-Examples),
subject to acceptance of the WOMD terms.

### Option 2: Process locally

Generate the latent cache:

```bash
bash scripts/preprocess/latent_preprocess.sh
```

The output is written to:

```text
$PREPROCESSED_SD_LATENTS/
```

## 6. Waymax Input

The `trajtok` long-term backend does not require the original Waymo
validation TFRecord collection. The `waymax` backend additionally requires
`WAYMO_VALIDATION_TFRECORDS` to point to the validation TFRecord shard pattern.
