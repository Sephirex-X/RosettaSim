# Code Structure

RosettaSim separates project code, integrated model code, external source
checkouts, native extensions, and generated artifacts.

![RosettaSim code and evaluation structure](code_structure.png)

```text
rosettasim/
├── configs/
│   ├── eval/                    # Short/long protocols and metric backends
│   ├── models/                  # RosettaSim and SMART model presets
│   ├── deepspeed/               # Distributed training configuration
│   └── train.yaml               # Shared training configuration
├── doc/
│   ├── code_structure.md
│   ├── data_preparation.md
│   ├── eval.md
│   ├── train.md
│   └── workflow.md
├── ops/                         # Native NMS and map-motion extensions
├── scripts/
│   ├── eval/                    # Release evaluation entrypoints
│   ├── preprocess/              # Data and RTE preprocessing wrappers
│   ├── setup_third_party.sh
│   └── train.sh
├── src/
│   ├── rosettasim/
│   │   ├── data/                # Training and evaluation data adapters
│   │   ├── eval/                # Unified rollout and metric pipeline
│   │   ├── metrics/             # Shared traffic metric implementations
│   │   ├── model/               # Traffic LLM and projectors
│   │   └── train/               # Trainer and callbacks
│   ├── smart/                   # Integrated SMART fork
│   └── data_preprocess.py       # WOMD preprocessing entrypoint
├── tests/                       # Evaluation and training regression tests
├── third_party/                 # Version-pinned external repositories
├── environment.yml
├── requirements.txt
└── setup_env.sh
```

## Evaluation Package

```text
src/rosettasim/eval/
├── config.py                    # Config composition and validation
├── pipeline.py                  # Unified stage orchestrator
├── rollout.py                   # RosettaSim rollout worker
├── smart_rollout.py             # Batched SMART rollout worker
├── short.py                     # Fast short-term WOSAC metrics
├── submission.py                # WOSAC submission serialization
└── rte/
    ├── runner.py                # Long-term metric process orchestration
    ├── features.py              # Shared RTE structures and aggregation
    ├── trajtok.py               # PyTorch feature backend
    ├── waymax.py                # Optional Waymax feature backend
    ├── latents.py               # ScenarioDreamer judge loading
    └── prepare.py               # RTE preprocessing entrypoint
```

## Generated Outputs

Generated data, checkpoints, evaluation runs, and training artifacts are not
part of the source tree committed to Git.

```text
output/
├── train/<run-name>/
│   ├── checkpoints/
│   ├── wandb/
│   └── artifacts/
└── eval/<run-name>/seed<seed>/
    ├── resolved_config.yaml
    ├── shards/
    ├── rollouts/
    ├── metrics/
    ├── submission/
    └── _*_SUCCESS
```

Third-party repositories are restored with `scripts/setup_third_party.sh` and
live under `third_party/`; project-specific compatibility logic remains in
RosettaSim adapters rather than modifying those repositories.
