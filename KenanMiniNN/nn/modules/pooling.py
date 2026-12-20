from __future__ import annotations

from KenanMiniNN.nn.module import Module
from KenanMiniNN.ops.pooling import MaxPool2d as MaxPool2dFunction
from KenanMiniNN.ops.pooling import AvgPool2d as AvgPool2dFunction


class MaxPool2d(Module):
    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        self.kernel_size = (
            (kernel_size, kernel_size)
            if isinstance(kernel_size, int)
            else tuple(kernel_size)
        )
        self.stride = (
            None
            if stride is None
            else (
                (stride, stride)
                if isinstance(stride, int)
                else tuple(stride)
            )
        )

    def forward(self, value):
        return MaxPool2dFunction(
            kernel_size=self.kernel_size,
            stride=self.stride,
        )(value)


class AvgPool2d(Module):
    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
        count_include_pad: bool = True,
    ) -> None:
        super().__init__()
        self.kernel_size = (
            (kernel_size, kernel_size)
            if isinstance(kernel_size, int)
            else tuple(kernel_size)
        )
        self.stride = (
            None
            if stride is None
            else (
                (stride, stride)
                if isinstance(stride, int)
                else tuple(stride)
            )
        )
        self.padding = (
            (padding, padding)
            if isinstance(padding, int)
            else tuple(padding)
        )
        self.count_include_pad = count_include_pad

    def forward(self, value):
        return AvgPool2dFunction(
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            count_include_pad=self.count_include_pad,
        )(value)