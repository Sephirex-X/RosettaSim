
# Long-term Traffic Simulation via Structured Autoregressive Modeling

This is the official repository for Long-term Traffic Simulation via
Structured Autoregressive Modeling.

[![Project Page](https://img.shields.io/badge/Project-Page-176B87?style=flat-square)](https://sephirex-x.github.io/rosettasim/)
[![Paper](https://img.shields.io/badge/arXiv-2606.31209-B31B1B?style=flat-square&logo=arxiv)](https://arxiv.org/abs/2606.31209)
[![Model](https://img.shields.io/badge/Hugging_Face-Model-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/Sephirex-x/Rosettasim)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](environment.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](requirements.txt)

<p align="center">
  <img src="doc/architecture_pipeline.jpg" alt="RosettaSim architecture and long-term closed-loop rollout" width="100%">
</p>

<p align="center">
  TL;DL Rosettasim Jointly models motion and agent generation under a unified framework, and introduces a fair long-horizon simulation realism assessment.
</p>


## Installation

<details>
<summary><strong>Create the environment and install dependencies</strong></summary>

```bash
conda env create -f environment.yml
conda activate rosim
python -m pip install --no-deps -r requirements.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

Initialize the required third-party repositories and build the native
extensions:

```bash
bash scripts/setup_third_party.sh
(cd ops/nms && python setup.py build_ext --inplace)
(cd ops/map_motion2sd && python setup.py build_ext --inplace)
```

Waymax is an optional long-term regression backend:

```bash
bash scripts/setup_third_party.sh --with-waymax
```

</details>

<details>
<summary><strong>Configure local paths</strong></summary>

Edit the placeholders in `setup_env.sh`, then source it from the repository
root before preprocessing, training, or evaluation:

```bash
source setup_env.sh
```
Code sturcture can been ref <a href="doc/code_structure.md">here</a>
</details>


## Data Preparation

See [doc/data_preparation.md](doc/data_preparation.md) for Waymo download,
preprocessing, long-term feature generation, and ScenarioDreamer latent
generation.


## Checkpoints

Download the RosettaSim checkpoint and place its files under
`ckpts/rosettasim-qwen-0.5b/`.

The optional SMART baseline expects its checkpoint at
`ckpts/pre_bc_E31.ckpt`. Both checkpoint paths can be changed in
`configs/models/` or with `++model.checkpoint=/path/to/checkpoint`.

The remaining checkpoint variables are task-specific:

| Variable | Purpose |
| --- | --- |
| `PRETRAIN_MOTION_ENC` | checkpoint from [SMART/CATK](https://github.com/NVlabs/catk), only needed when training from the Qwen base |
| `SD_CKPT_PATH` | [ScenarioDreamer](https://github.com/princeton-computational-imaging/scenario-dreamer) autoencoder checkpoint for long-term RTE |
| `ROSETTASIM_QWEN_MODEL_PATH` | [Qwen-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), only needed when training from the Qwen base |

RosettaSim model inference loads the complete RosettaSim checkpoint. It does
not use `PRETRAIN_MOTION_ENC` or `ROSETTASIM_QWEN_MODEL_PATH`. Long-term RTE
additionally requires the ScenarioDreamer checkpoint specified by
`SD_CKPT_PATH`.



## Evaluation

The unified short-term and long-term evaluation commands are documented in
[doc/eval.md](doc/eval.md).

Example long-term evaluation:

```bash
bash scripts/eval/eval_long_rosettasim.sh
```

Example SMART long-term evaluation:

```bash
bash scripts/eval/eval_long_smart.sh
```

## Training

Training uses the RosettaSim model config and shared training config:

```bash
bash scripts/train.sh
```

See [doc/train.md](doc/train.md) for training configuration, overrides, and
checkpoint resume behavior.

## Citation

If you find our work is useful, please consider citing and 🌟 us:

```
@article{xiao2026longterm,
  title={Long-term Traffic Simulation via Structured Autoregressive Modeling},
  author={Xiao, Lingyu and Feng, Zexin and Yan, Xintao},
  journal={arXiv preprint arXiv:2606.31209},
  year={2026}
}
```
## Acknowledgements

This repository builds upon the following projects:\
[rainmaker22/SMART](https://github.com/rainmaker22/SMART)\
[NVlabs/catk](https://github.com/NVlabs/catk)\
[OrangeSodahub/infgen](https://github.com/OrangeSodahub/infgen)\
[haotian-liu/llava](https://github.com/haotian-liu/llava)\
[waymo-research/waymax](https://github.com/waymo-research/waymax)\
[Thinklab-SJTU/TrajTok](https://github.com/Thinklab-SJTU/TrajTok)
