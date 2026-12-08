from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from KenanMiniNN._dtype import resolve_dtype
from KenanMiniNN._random import _get_rng, manual_seed

if TYPE_CHECKING:
    from KenanMiniNN.autograd.tensor import Tensor


def tensor(
    data: object,
    dtype: np.dtype | type | str | None = None,
    requires_grad: bool = False,
) -> Tensor:
    """Create a Tensor from input data."""
    from KenanMiniNN.autograd.tensor import Tensor

    return Tensor(data, requires_grad=requires_grad, dtype=dtype)


def zeros(
    shape: int | tuple[int, ...],
    dtype: np.dtype | type | str | None = None,
    requires_grad: bool = False,
) -> Tensor:
    """Create a zero-filled Tensor."""
    from KenanMiniNN.autograd.tensor import Tensor

    data = np.zeros(shape, dtype=resolve_dtype(0.0, dtype))
    return Tensor(data, requires_grad=requires_grad, dtype=dtype)


def ones(
    shape: int | tuple[int, ...],
    dtype: np.dtype | type | str | None = None,
    requires_grad: bool = False,
) -> Tensor:
    """Create a one-filled Tensor."""
    from KenanMiniNN.autograd.tensor import Tensor

    data = np.ones(shape, dtype=resolve_dtype(0.0, dtype))
    return Tensor(data, requires_grad=requires_grad, dtype=dtype)


def randn(
    shape: int | tuple[int, ...],
    dtype: np.dtype | type | str | None = None,
    requires_grad: bool = False,
) -> Tensor:
    """Create a Tensor with normally distributed values."""
    from KenanMiniNN.autograd.tensor import Tensor

    result_dtype = resolve_dtype(0.0, dtype)
    if result_dtype.kind != "f":
        raise TypeError("randn requires a floating-point dtype")

    data = _get_rng().standard_normal(size=shape).astype(result_dtype)
    return Tensor(data, requires_grad=requires_grad, dtype=dtype)
