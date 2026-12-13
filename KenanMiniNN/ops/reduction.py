from __future__ import annotations

import numpy as np

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.tensor import Tensor


def _axes(axis: int | tuple[int, ...] | None, ndim: int) -> tuple[int, ...] | None:
    if axis is None:
        return tuple(range(ndim))
    if isinstance(axis, int):
        axis = axis % ndim if axis < 0 else axis
        return (axis,)
    return tuple(a % ndim if a < 0 else a for a in axis)


class Sum(Function):
    def __init__(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> None:
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(np.sum(value, axis=self.axis, keepdims=self.keepdims))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        gradient = grad_output.data
        if not self.keepdims and self.axis is not None:
            for axis in sorted(_axes(self.axis, value.ndim) or (), reverse=True):
                gradient = np.expand_dims(gradient, axis)
        gradient = np.broadcast_to(gradient, value.shape)
        return (Tensor(np.array(gradient, copy=True), dtype=value.data.dtype),)


class Mean(Function):
    def __init__(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> None:
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(np.mean(value, axis=self.axis, keepdims=self.keepdims))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        gradient = grad_output.data
        axes = _axes(self.axis, value.ndim)
        if not self.keepdims and self.axis is not None:
            for axis in sorted(axes or (), reverse=True):
                gradient = np.expand_dims(gradient, axis)
        count = value.data.size if axes is None else int(np.prod([value.shape[a] for a in axes]))
        gradient = np.broadcast_to(gradient / count, value.shape)
        return (Tensor(np.array(gradient, copy=True), dtype=value.data.dtype),)


class Var(Function):
    def __init__(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> None:
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(np.var(value, axis=self.axis, keepdims=self.keepdims))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        axes = _axes(self.axis, value.ndim)
        count = value.data.size if axes is None else int(np.prod([value.shape[a] for a in axes]))
        mean = np.mean(value.data, axis=self.axis, keepdims=True)
        gradient = grad_output.data
        if not self.keepdims and self.axis is not None:
            for axis in sorted(axes or (), reverse=True):
                gradient = np.expand_dims(gradient, axis)
        derivative = (2.0 / count) * (value.data - mean)
        gradient = np.broadcast_to(gradient, derivative.shape) * derivative
        return (Tensor(np.array(gradient, copy=True), dtype=value.data.dtype),)


class Max(Function):
    def __init__(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> None:
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(np.max(value, axis=self.axis, keepdims=self.keepdims))

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        gradient = grad_output.data
        if not self.keepdims and self.axis is not None:
            axes = _axes(self.axis, value.ndim) or ()
            for axis in sorted(axes, reverse=True):
                gradient = np.expand_dims(gradient, axis)
        elif self.axis is None:
            gradient = np.asarray(gradient).reshape((1,) * value.ndim)
        if self.axis is None:
            flat_index = int(np.argmax(value.data))
            mask = np.zeros_like(value.data)
            np.put(mask, flat_index, 1.0)
        elif isinstance(self.axis, int):
            axis = self.axis % value.ndim if self.axis < 0 else self.axis
            indices = np.argmax(value.data, axis=axis)
            mask = np.zeros_like(value.data)
            np.put_along_axis(
                mask,
                np.expand_dims(indices, axis=axis),
                1.0,
                axis=axis,
            )
        else:
            maximum = np.max(value.data, axis=self.axis, keepdims=True)
            mask = np.equal(value.data, maximum)
            counts = np.sum(mask, axis=self.axis, keepdims=True)
            mask = np.asarray(mask) / np.broadcast_to(counts, value.shape)
        gradient = np.asarray(gradient).reshape(mask.shape if gradient.ndim == 0 else gradient.shape)
        gradient = np.broadcast_to(gradient, value.shape)
        return (
            Tensor(
                np.array(mask * gradient, copy=True),
                dtype=value.data.dtype,
            ),
        )