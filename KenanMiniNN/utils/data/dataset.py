from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from KenanMiniNN.autograd.tensor import Tensor


class Dataset(ABC):
    """Base interface for indexed datasets."""

    @abstractmethod
    def __getitem__(self, index: int):
        raise NotImplementedError

    @abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError


class TensorDataset(Dataset):
    """Store tensors or arrays and return matching rows."""

    def __init__(self, *arrays: Tensor | np.ndarray | list | tuple) -> None:
        if not arrays:
            raise ValueError("TensorDataset requires at least one array")

        tensors: list[Tensor] = []
        row_count: int | None = None
        for array in arrays:
            tensor = array if isinstance(array, Tensor) else Tensor(array)
            tensor = Tensor(
                tensor.data,
                requires_grad=False,
                dtype=tensor.data.dtype,
            )
            if row_count is None:
                row_count = tensor.shape[0] if tensor.ndim else 1
            tensors.append(tensor)

        if any(tensor.ndim == 0 for tensor in tensors):
            raise ValueError("TensorDataset arrays must contain at least one dimension")
        if row_count is None:
            raise ValueError("TensorDataset requires at least one array")
        if any(tensor.shape[0] != row_count for tensor in tensors):
            raise ValueError("all TensorDataset arrays must have the same row count")

        self.tensors = tuple(tensors)
        self._length = row_count

    def __getitem__(self, index: int) -> tuple[Tensor, ...] | Tensor:
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError("TensorDataset index out of range")
        values = tuple(
            Tensor(
                tensor.data[index],
                requires_grad=False,
                dtype=tensor.data.dtype,
            )
            for tensor in self.tensors
        )
        return values[0] if len(values) == 1 else values

    def __len__(self) -> int:
        return self._length