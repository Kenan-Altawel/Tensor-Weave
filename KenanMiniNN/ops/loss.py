from __future__ import annotations

import numpy as np

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.tensor import Tensor


class MSE(Function):
    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        prediction: np.ndarray,
        target: np.ndarray,
    ) -> np.ndarray:
        squared = np.square(prediction - target)
        if self.reduction == "none":
            return np.asarray(squared)
        if self.reduction == "sum":
            return np.asarray(np.sum(squared))
        return np.asarray(np.mean(squared))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        prediction, target = self.inputs
        difference = prediction.data - target.data
        if self.reduction == "none":
            gradient = 2.0 * difference
            if grad_output.shape != prediction.shape:
                gradient = np.asarray(grad_output.data).reshape(prediction.shape) * gradient
        elif self.reduction == "sum":
            gradient = 2.0 * difference
            gradient = np.broadcast_to(grad_output.data, difference.shape) * gradient
        else:
            gradient = (2.0 / difference.size) * difference
            gradient = np.broadcast_to(grad_output.data, difference.shape) * gradient
        return (
            Tensor(gradient, dtype=prediction.data.dtype),
            None,
        )


class CrossEntropy(Function):
    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
    ) -> np.ndarray:
        if logits.ndim != 2:
            raise ValueError("CrossEntropy logits must have shape (N, C)")
        if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
            raise ValueError("labels must have shape (N,) matching logits")
        if labels.dtype.kind not in "iu":
            raise ValueError("labels must use integer dtype")

        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_partition = np.log(
            np.sum(np.exp(shifted), axis=1, keepdims=False)
        )
        rows = np.arange(logits.shape[0])
        losses = log_partition - shifted[rows, labels.astype(np.int64)]
        if self.reduction == "none":
            return np.asarray(losses)
        if self.reduction == "sum":
            return np.asarray(np.sum(losses))
        return np.asarray(np.mean(losses))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        logits, labels = self.inputs
        shifted = logits.data - np.max(logits.data, axis=1, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= np.sum(probabilities, axis=1, keepdims=True)

        gradient = probabilities
        rows = np.arange(logits.shape[0])
        gradient[rows, labels.data.astype(np.int64)] -= 1.0

        if self.reduction == "none":
            scale = grad_output.data[:, None]
        elif self.reduction == "sum":
            scale = grad_output.data
        else:
            scale = grad_output.data / logits.shape[0]
        gradient = np.asarray(gradient * scale)
        return (
            Tensor(gradient, dtype=logits.data.dtype),
            None,
        )