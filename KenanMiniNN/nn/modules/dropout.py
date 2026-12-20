from __future__ import annotations

from KenanMiniNN.nn.module import Module
from KenanMiniNN.ops.regularization import Dropout as DropoutFunction


class Dropout(Module):
    """Inverted dropout that disables scaling during evaluation."""

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= p <= 1.0:
            raise ValueError("Dropout probability must be in [0, 1]")
        self.p = p

    def forward(self, value):
        if not self.training or self.p == 0.0:
            return value
        return DropoutFunction(self.p)(value)