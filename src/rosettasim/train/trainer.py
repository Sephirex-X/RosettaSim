import torch
from transformers import Trainer


class TrafficTrainer(Trainer):
    """HF Trainer with the traffic-specific auxiliary loss metrics."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.custom_metrics = {}

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs.loss

        if self.model.training:
            for name in (
                "motion_loss",
                "remove_loss",
                "insert_loss",
                "insert_yaw_loss",
                "insert_init_motion_loss",
                "insert_type_loss",
            ):
                value = getattr(outputs, name, None)
                if value is not None:
                    self.custom_metrics[name] = value.item()

        return (loss, outputs) if return_outputs else loss

    def log(self, logs: dict[str, float], *args, **kwargs):
        logs.update(self.custom_metrics)
        super().log(logs, *args, **kwargs)

    def _save_checkpoint(self, model, trial, metrics=None):
        if self.deepspeed:
            torch.cuda.synchronize()
        super()._save_checkpoint(model, trial)
