# Training

Training uses the RosettaSim model config and a shared train config:

```text
configs/train.yaml
configs/models/rosettasim.yaml
```

The training config contains only `data` and `trainer`. Model structure and
backbone are selected from `configs/models`. SMART is evaluation-only and is
rejected by the training entrypoint.

## Run

```bash
source setup_env.sh
bash scripts/train.sh
```

The GPU count and training config are declared at the top of
`scripts/train.sh`. `torchrun` only starts the distributed workers;
`trainer.deepspeed` in `configs/train.yaml` is the single DeepSpeed
configuration source.

## Overrides

Training overrides use the actual config namespaces:

```bash
bash scripts/train.sh \
  ++trainer.num_train_epochs=10 \
  ++trainer.per_device_train_batch_size=2 \
  ++trainer.learning_rate=3e-5 \
  ++data.train_max_num=128
```

The default output layout is:

```text
output/train/<run-name>/
├── checkpoints/
├── wandb/
└── artifacts/
```

Checkpoints are saved below `checkpoints/checkpoint-*`. Existing checkpoints
are resumed automatically unless `trainer.resume_from` is set.
