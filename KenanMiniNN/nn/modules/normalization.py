from __future__ import annotations

import numpy as np

from KenanMiniNN.autograd.grad_mode import no_grad
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn.module import Module
from KenanMiniNN.nn.parameter import Parameter


class BatchNorm2d(Module):
    """Batch normalization over NCHW channel dimensions."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        gamma: Tensor | None = None,
        beta: Tensor | None = None,
    ) -> None:
        super().__init__()
        if num_features <= 0:
            raise ValueError("num_features must be positive")
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        if isinstance(gamma, Tensor):
            if gamma.shape != (num_features,):
                raise ValueError("gamma must have shape (num_features,)")
            gamma.requires_grad_(True)
            self.gamma = gamma
            self._parameters["gamma"] = gamma
        else:
            self.gamma = Parameter(
                np.ones(num_features, dtype=np.float32)
            )
        if isinstance(beta, Tensor):
            if beta.shape != (num_features,):
                raise ValueError("beta must have shape (num_features,)")
            beta.requires_grad_(True)
            self.beta = beta
            self._parameters["beta"] = beta
        else:
            self.beta = Parameter(
                np.zeros(num_features, dtype=np.float32)
            )
        self.register_buffer(
            "running_mean",
            Tensor(np.zeros(num_features, dtype=np.float32)),
        )
        self.register_buffer(
            "running_var",
            Tensor(np.ones(num_features, dtype=np.float32)),
        )

    def forward(self, value):
        if value.ndim != 4:
            raise ValueError("BatchNorm2d input must have shape (N, C, H, W)")
        if value.shape[1] != self.num_features:
            raise ValueError("input channel count does not match num_features")

        gamma = self.gamma.reshape((1, self.num_features, 1, 1))
        beta = self.beta.reshape((1, self.num_features, 1, 1))

        if self.training:
            mean = value.mean(axis=(0, 2, 3), keepdims=True)
            batch_var = value.var(axis=(0, 2, 3), keepdims=True)
            normalized = (
                value - mean
            ) / (batch_var + self.eps).sqrt()

            batch_mean_data = mean.data.reshape(-1)
            batch_var_data = batch_var.data.reshape(-1)
            with no_grad():
                count = value.shape[0] * value.shape[2] * value.shape[3]
                unbiased_var = batch_var_data * count / max(count - 1, 1)
                self.running_mean.data[...] = (
                    (1.0 - self.momentum) * self.running_mean.data
                    + self.momentum * batch_mean_data
                )
                self.running_var.data[...] = (
                    (1.0 - self.momentum) * self.running_var.data
                    + self.momentum * unbiased_var
                )
        else:
            mean = Tensor(
                self.running_mean.data.reshape(1, self.num_features, 1, 1),
                dtype=self.running_mean.data.dtype,
            )
            variance = Tensor(
                self.running_var.data.reshape(1, self.num_features, 1, 1),
                dtype=self.running_var.data.dtype,
            )
            normalized = (
                value - mean
            ) / (variance + self.eps).sqrt()

        return normalized * gamma + beta