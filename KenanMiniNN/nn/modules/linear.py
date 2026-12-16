from __future__ import annotations

import math
import numpy as np

from KenanMiniNN.nn.module import Module
from KenanMiniNN.nn.parameter import Parameter


class Linear(Module):
    """Apply a linear transformation: y = x @ weight.T + bias."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("Linear dimensions must be positive")

        bound = 1.0 / math.sqrt(in_features)
        weight = Parameter(
            np.random.uniform(
                -bound,
                bound,
                size=(out_features, in_features),
            ),
            dtype=None,
        )
        self.weight = weight

        if bias:
            bias_parameter = Parameter(
                np.random.uniform(
                    -bound,
                    bound,
                    size=(out_features,),
                ),
                dtype=None,
            )
            self.bias = bias_parameter
        else:
            self.bias = None

    def forward(self, value):
        output = value @ self.weight.transpose(1, 0)
        if self.bias is not None:
            output = output + self.bias
        return output