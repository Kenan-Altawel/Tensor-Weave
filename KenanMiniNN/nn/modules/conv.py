from __future__ import annotations

import math

import numpy as np

from KenanMiniNN.nn.module import Module
from KenanMiniNN.nn.parameter import Parameter
from KenanMiniNN.ops.conv import Conv2d as Conv2dFunction


class Conv2d(Module):
    """NCHW 2-D convolution module."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("channel counts must be positive")

        if isinstance(kernel_size, int):
            kernel_pair = (kernel_size, kernel_size)
        elif isinstance(kernel_size, tuple) and len(kernel_size) == 2:
            kernel_pair = (int(kernel_size[0]), int(kernel_size[1]))
        else:
            raise TypeError("kernel_size must be an int or a pair")
        if kernel_pair[0] <= 0 or kernel_pair[1] <= 0:
            raise ValueError("kernel_size values must be positive")

        if isinstance(stride, int):
            stride_pair = (stride, stride)
        else:
            stride_pair = (int(stride[0]), int(stride[1]))
        if isinstance(padding, int):
            padding_pair = (padding, padding)
        else:
            padding_pair = (int(padding[0]), int(padding[1]))

        if stride_pair[0] <= 0 or stride_pair[1] <= 0:
            raise ValueError("stride must be positive")
        if padding_pair[0] < 0 or padding_pair[1] < 0:
            raise ValueError("padding must be non-negative")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_pair
        self.stride = stride_pair
        self.padding = padding_pair

        fan_in = in_channels * kernel_pair[0] * kernel_pair[1]
        bound = 1.0 / math.sqrt(fan_in)
        weight_data = np.random.uniform(
            -bound,
            bound,
            size=(out_channels, in_channels, *kernel_pair),
        )
        self.weight = Parameter(weight_data)
        if bias:
            bias_data = np.random.uniform(-bound, bound, size=(out_channels,))
            self.bias = Parameter(bias_data)
        else:
            self.bias = None

    def forward(self, value):
        inputs = [value, self.weight]
        if self.bias is not None:
            inputs.append(self.bias)
        return Conv2dFunction(
            stride=self.stride,
            padding=self.padding,
        )(*inputs)