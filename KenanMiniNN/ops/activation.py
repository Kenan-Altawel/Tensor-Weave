from __future__ import annotations

import numpy as np

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.tensor import Tensor


class ReLU(Function):
    def forward(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(np.maximum(value, 0.0))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        derivative = (value.data > 0).astype(value.data.dtype)
        return (
            Tensor(
                grad_output.data * derivative,
                dtype=value.data.dtype,
            ),
        )


class Sigmoid(Function):
    def forward(self, value: np.ndarray) -> np.ndarray:
        result = np.empty_like(value, dtype=np.result_type(value.dtype, np.float32))
        positive = value >= 0
        result[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
        negative_exp = np.exp(value[~positive])
        result[~positive] = negative_exp / (1.0 + negative_exp)
        return np.asarray(result)

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        output = Sigmoid()(self.inputs[0])
        derivative = output.data * (1.0 - output.data)
        return (
            Tensor(
                grad_output.data * derivative,
                dtype=self.inputs[0].data.dtype,
            ),
        )


class Tanh(Function):
    def forward(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(np.tanh(value))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        output = Tanh()(self.inputs[0])
        derivative = 1.0 - np.square(output.data)
        return (
            Tensor(
                grad_output.data * derivative,
                dtype=self.inputs[0].data.dtype,
            ),
        )


class Softmax(Function):
    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, value: np.ndarray) -> np.ndarray:
        dim = self.dim % value.ndim if self.dim < 0 else self.dim
        shifted = value - np.max(value, axis=dim, keepdims=True)
        exp_values = np.exp(shifted)
        denominator = np.sum(exp_values, axis=dim, keepdims=True)
        return np.asarray(exp_values / denominator)

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        dim = self.dim % value.ndim if self.dim < 0 else self.dim
        output = Softmax(self.dim)(value)
        dot = np.sum(
            grad_output.data * output.data,
            axis=dim,
            keepdims=True,
        )
        derivative = output.data * (grad_output.data - dot)
        return (
            Tensor(
                derivative,
                dtype=value.data.dtype,
            ),
        )