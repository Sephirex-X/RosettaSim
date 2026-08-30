from __future__ import annotations

from rich import print as rprint
from rich.tree import Tree
from transformers import TrainerCallback


class ShowTrainableTreeCallback(TrainerCallback):
    """Print the trainable/frozen module tree once at the start of training."""

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if model is None or state is not None and not state.is_world_process_zero:
            return

        tree = Tree("[bold gold1]Model Architecture (Trainable Status)[/]")

        def build_tree(module, branch):
            for name, child in module.named_children():
                trainable = any(parameter.requires_grad for parameter in child.parameters())
                style = "bold green" if trainable else "dim red"
                status = "Trainable" if trainable else "Frozen"
                child_branch = branch.add(f"[{style}]{name} ({status})[/]")
                build_tree(child, child_branch)

        build_tree(model, tree)

        trainable_size = sum(
            parameter.numel() * parameter.element_size()
            for parameter in model.parameters()
            if parameter.requires_grad
        ) / (1024 * 1024)
        total_size = sum(
            parameter.numel() * parameter.element_size()
            for parameter in model.parameters()
        ) / (1024 * 1024)
        percentage = 100 * trainable_size / total_size if total_size else 0.0

        rprint(tree)
        rprint(
            f"\n[bold]Trainable Params:[/] {trainable_size:.2f} MB || "
            f"[bold]All Params:[/] {total_size:.2f} MB || "
            f"[bold]Trainable %:[/] {percentage:.2f}%"
        )
