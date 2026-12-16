from __future__ import annotations

from KenanMiniNN.nn.module import Module
from KenanMiniNN.ops.loss import CrossEntropy as CrossEntropyFunction
from KenanMiniNN.ops.loss import MSE as MSEFunction


def _validate_reduction(reduction: str) -> str:
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError("reduction must be 'none', 'mean', or 'sum'")
    return reduction


class MSELoss(Module):
    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = _validate_reduction(reduction)

    def forward(self, prediction, target):
        from KenanMiniNN.ops._utils import as_tensor
        return MSEFunction(self.reduction)(as_tensor(prediction), as_tensor(target))


class CrossEntropyLoss(Module):
    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = _validate_reduction(reduction)

    def forward(self, logits, labels):
        from KenanMiniNN.ops._utils import as_tensor
        return CrossEntropyFunction(self.reduction)(
            as_tensor(logits),
            as_tensor(labels),
        )