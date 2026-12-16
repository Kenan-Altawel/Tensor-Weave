from __future__ import annotations

import numpy as np

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.tensor import Tensor


class Reshape(Function):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.shape = shape

    def forward(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(np.reshape(value, self.shape))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        return (
            Tensor(
                np.reshape(grad_output.data, value.shape),
                dtype=value.data.dtype,
            ),
        )


class Transpose(Function):
    def __init__(self, axes: tuple[int, ...] | None = None) -> None:
        super().__init__()
        self.axes = axes

    def forward(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(np.transpose(value, axes=self.axes))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        if self.axes is None:
            inverse = None
        else:
            inverse = tuple(np.argsort(self.axes))
        gradient = np.transpose(grad_output.data, axes=inverse)
        return (
            Tensor(
                gradient,
                dtype=self.inputs[0].data.dtype,
            ),
        )


class GetItem(Function):
    def __init__(self, key: object) -> None:
        super().__init__()
        self.key = key

    def forward(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(value[self.key])

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        gradient = np.zeros_like(value.data)
        np.add.at(gradient, self.key, grad_output.data)
        return (Tensor(gradient, dtype=value.data.dtype),)


class Concat(Function):
    def __init__(self, axis: int = 0) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, *inputs: np.ndarray) -> np.ndarray:
        return np.asarray(np.concatenate(inputs, axis=self.axis))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return tuple(None for _ in self.inputs)
        split_points = []
        offset = 0
        for value in self.inputs:
            offset += value.shape[self.axis]
            split_points.append(offset)
        gradients = np.split(
            grad_output.data,
            split_points[:-1],
            axis=self.axis,
        )
        return tuple(
            Tensor(np.array(gradient, copy=True), dtype=value.data.dtype)
            for gradient, value in zip(gradients, self.inputs)
        )


class Stack(Function):
    def __init__(self, axis: int = 0) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, *inputs: np.ndarray) -> np.ndarray:
        return np.asarray(np.stack(inputs, axis=self.axis))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return tuple(None for _ in self.inputs)
        gradients = np.split(
            np.moveaxis(grad_output.data, self.axis, 0),
            len(self.inputs),
            axis=0,
        )
        return tuple(
            Tensor(np.squeeze(gradient, axis=0), dtype=value.data.dtype)
            for gradient, value in zip(gradients, self.inputs)
        )


class BroadcastTo(Function):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.shape = shape

    def forward(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(np.broadcast_to(value, self.shape))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        from KenanMiniNN.ops._utils import unbroadcast
        return (unbroadcast(grad_output, value.shape),)


class Squeeze(Function):
    def __init__(self, axis: int | tuple[int, ...] | None = None) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(np.squeeze(value, axis=self.axis))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        return (
            Tensor(
                np.reshape(grad_output.data, value.shape),
                dtype=value.data.dtype,
            ),
        )


class Unsqueeze(Function):
    def __init__(self, axis: int) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(np.expand_dims(value, axis=self.axis))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        return (
            Tensor(
                np.reshape(grad_output.data, value.shape),
                dtype=value.data.dtype,
            ),
        )