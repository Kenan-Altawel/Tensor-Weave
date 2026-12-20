from __future__ import annotations

import math

from KenanMiniNN.nn.module import Module
from KenanMiniNN.ops.shape import Reshape


class Flatten(Module):
    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, value):
        start = self.start_dim % value.ndim if self.start_dim < 0 else self.start_dim
        end = self.end_dim % value.ndim if self.end_dim < 0 else self.end_dim
        if start > end:
            raise ValueError("start_dim must not exceed end_dim")
        flat_shape = (
            value.shape[:start]
            + (int(math.prod(value.shape[start:end + 1])),)
            + value.shape[end + 1:]
        )
        return Reshape(flat_shape)(value)