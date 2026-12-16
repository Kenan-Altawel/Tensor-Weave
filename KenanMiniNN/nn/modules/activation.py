from __future__ import annotations

from KenanMiniNN.nn.module import Module
from KenanMiniNN.ops.activation import ReLU as ReLUFunction
from KenanMiniNN.ops.activation import Sigmoid as SigmoidFunction
from KenanMiniNN.ops.activation import Softmax as SoftmaxFunction
from KenanMiniNN.ops.activation import Tanh as TanhFunction


class ReLU(Module):
    def forward(self, value):
        return ReLUFunction()(value)


class Sigmoid(Module):
    def forward(self, value):
        return SigmoidFunction()(value)


class Tanh(Module):
    def forward(self, value):
        return TanhFunction()(value)


class Softmax(Module):
    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, value):
        return SoftmaxFunction(dim=self.dim)(value)