# Evaluation

Evaluation is composed from three selectors:

```text
task     = short | long
model    = rosettasim | smart
backend  = trajtok | waymax
```

`trajtok` and `waymax` calculate metrics. A standalone `rollout` or
`submission` does not need a backend.

The paper uses the Waymax backend. It requires additional Waymo TFExample data.
The release defaults to TrajTok for feature calculation, so its absolute
RMM-F1 score differs from the paper result while preserving the same metric
definition and model-comparison workflow.

Our release rerun produced the following metrics:

| Method | RMM-F1 | Traffic Flow Realism | Behavior Realism |
| --- | --- | --- | --- |
| SMART | 0.73781 | 0.73781 | 0.75694 |
| RosettaSim | 0.75950 | 0.78752 | 0.73340 |

## Commands

Run commands from the repository root after configuring paths:

```bash
source setup_env.sh
```

Complete RosettaSim long-term evaluation:

```bash
python -m src.rosettasim.eval.pipeline run \
  --task long --model rosettasim --backend trajtok
```

Complete RosettaSim short-term evaluation:

```bash
python -m src.rosettasim.eval.pipeline run \
  --task short --model rosettasim --backend trajtok
```

SMART long-term evaluation from the checkpoint:

```bash
python -m src.rosettasim.eval.pipeline run \
  --task long --model smart --backend trajtok
```

Evaluate an existing SMART rollout cache directly:

```bash
python -m src.rosettasim.eval.pipeline metric \
  --task long --model smart --backend trajtok \
  --rollout-dir your_rollout_dict
```

Use Waymax for long-term regression:

```bash
python -m src.rosettasim.eval.pipeline run \
  --task long --model rosettasim --backend waymax
```

Generate a short submission:

```bash
python -m src.rosettasim.eval.pipeline rollout \
  --task short --model rosettasim
```

`submission` only serializes completed rollout shards into WOSAC protobuf
files. It does not calculate metrics and does not need a backend:

```bash
python -m src.rosettasim.eval.pipeline submission \
  --task short --model rosettasim
```

Use `--dry-run` to resolve configuration without starting workers. Use
`--force` to rerun a completed stage.

## Configuration

The component files are:

```text
configs/
├── models/rosettasim.yaml
├── models/smart.yaml
├── eval/long.yaml
├── eval/short.yaml
└── eval/backend/{trajtok,waymax}.yaml
```


The task files own the evaluation protocol:

```text
long:  future_steps=300, num_rollouts=1, insert_agents=true
short: future_steps=80,  num_rollouts=32, insert_agents=false
```

Evaluation input paths (`data.val_raw_dir` and `data.tf_record_dir`) also
belong to the task files. Model files only contain model structure,
checkpoint, and inference settings.

Configuration overrides use Hydra's `++root.leaf=value` syntax. The same form
works for model, data, output, and resource fields:

```bash
python -m src.rosettasim.eval.pipeline run \
  --task long --model smart --backend trajtok \
  ++model.checkpoint=/path/to/checkpoint \
  ++model.infer.top_k=48 \
  ++model.infer.temperature=1.0 \
  ++seed=817 \
  ++rollout_gpus=[6] \
  ++rollout_workers_per_gpu=1
```

The task protocol fields `future_steps`, `num_rollouts`, and `insert_agents`
are owned by `short.yaml` or `long.yaml` and cannot be overridden.

The release presets target an eight-GPU rollout machine. On a smaller machine,
override `rollout_gpus` and `rollout_workers_per_gpu`. Long-term RTE also uses
the GPU assignments in `configs/eval/backend/trajtok.yaml`; keep metric and
judge devices separate when memory permits.

## Outputs

The default output root is `output/eval`. Set `EVAL_RUN_ROOT` to change it.

```text
output/eval/<model>_<task>/seed<seed>/
├── resolved_config.yaml
├── shards/
├── rollouts/
├── metrics/
│   ├── wosac_metrics.txt
│   └── rte_metrics.xlsx
├── submission/
├── _ROLLOUT_SUCCESS
├── _METRIC_SUCCESS
└── _SUBMISSION_SUCCESS
```

`metric --rollout-dir` uses the given cache as input while writing metrics and
the stage marker under the selected run directory. A failed stage does not
write its success marker. The default `cleanup_shards: true` removes
intermediate shards after a successful `run`, `metric`, or `submission` stage.
A standalone `rollout` retains shards for a later stage. Set
`++cleanup_shards=false` when both shards and final rollouts should be kept.

Seed behavior is explicit. The model config supplies a deterministic default,
an integer can override it, and `--seed random` or `++seed=random` requests one
random seed for the whole run. The generated integer is written to
`resolved_config.yaml` and shared by every worker. Omitting the seed does not
silently create a random run.

## Backend info

`trajtok` uses the PyTorch fast evaluator. The long-term TrajTok metric stage
does not load Waymax or JAX. `waymax` is an optional regression backend:
the setup script clones the public [Waymax repository](https://github.com/waymo-research/waymax.git)
at a compatible commit, applies `scripts/patches/waymax_compat.patch`, and
installs its JAX/TensorFlow dependencies. It also requires
`WAYMO_VALIDATION_TFRECORDS`.

Initialize third-party dependencies once:

```bash
bash scripts/setup_third_party.sh
```

Install the optional Waymax backend only when it is needed:

```bash
bash scripts/setup_third_party.sh --with-waymax
```


## Resume Behavior

`rollout`, `metric`, and `submission` skip work when their success marker
already exists. Rerun a stage with `--force`. A metric run over an external
cache does not require the selected run's `_ROLLOUT_SUCCESS` marker.
