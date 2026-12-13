from __future__ import annotations

from typing import Any

import numpy as np

from KenanMiniNN.autograd.tensor import Tensor


def as_tensor(value: Any) -> Tensor:
    """Convert a number or NumPy array to a Tensor."""
    if isinstance(value, Tensor):
        return value
    if isinstance(value, np.ndarray) or np.isscalar(value):
        return Tensor(value)
    raise TypeError("value must be a Tensor, number, or NumPy array")


def unbroadcast(gradient: Tensor, shape: tuple[int, ...]) -> Tensor:
    """Sum broadcasted gradient axes and restore an input's original shape."""
    if gradient.shape == shape:
        return gradient

    if not shape:
        return Tensor(
            np.asarray(np.sum(gradient.data)).reshape(()),
            dtype=gradient.data.dtype,
        )

    result_array = gradient.data
    padded_shape = (1,) * (result_array.ndim - len(shape)) + shape
    singleton_axes = tuple(
        axis
        for axis, (result_size, target_size) in enumerate(
            zip(result_array.shape, padded_shape)
        )
        if target_size == 1 and result_size != 1
    )
    if singleton_axes:
        result_array = np.sum(
            result_array,
            axis=singleton_axes,
            keepdims=True,
        )

    result_array = np.asarray(result_array).reshape(shape)
    return Tensor(result_array, dtype=result_array.dtype)