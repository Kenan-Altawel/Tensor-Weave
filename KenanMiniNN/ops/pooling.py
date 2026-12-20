from __future__ import annotations

import numpy as np

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.tensor import Tensor


def _pair(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("kernel_size and stride must be positive")
        return value, value
    if isinstance(value, (tuple, list)) and len(value) == 2:
        pair = (int(value[0]), int(value[1]))
        if pair[0] <= 0 or pair[1] <= 0:
            raise ValueError("kernel_size and stride must be positive")
        return pair
    raise TypeError("value must be an int or a pair")


class MaxPool2d(Function):
    """Max pooling over NCHW tensors."""

    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride if stride is not None else kernel_size)

    def forward(self, value: np.ndarray) -> np.ndarray:
        if value.ndim != 4:
            raise ValueError("MaxPool2d input must have shape (N, C, H, W)")
        batch, channels, height, width = value.shape
        kernel_height, kernel_width = self.kernel_size
        stride_height, stride_width = self.stride
        output_height = (height - kernel_height) // stride_height + 1
        output_width = (width - kernel_width) // stride_width + 1
        if output_height <= 0 or output_width <= 0:
            raise ValueError("kernel is larger than the input")

        output = np.empty(
            (batch, channels, output_height, output_width),
            dtype=value.dtype,
        )
        for n in range(batch):
            for channel in range(channels):
                for row in range(output_height):
                    row_start = row * stride_height
                    for column in range(output_width):
                        column_start = column * stride_width
                        window = value[
                            n,
                            channel,
                            row_start:row_start + kernel_height,
                            column_start:column_start + kernel_width,
                        ]
                        output[n, channel, row, column] = np.max(window)
        return np.asarray(output)

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        value = self.inputs[0]
        batch, channels, height, width = value.shape
        kernel_height, kernel_width = self.kernel_size
        stride_height, stride_width = self.stride
        output_height = (height - kernel_height) // stride_height + 1
        output_width = (width - kernel_width) // stride_width + 1
        gradient = np.zeros_like(value.data)

        for n in range(batch):
            for channel in range(channels):
                for row in range(output_height):
                    row_start = row * stride_height
                    for column in range(output_width):
                        column_start = column * stride_width
                        window = value.data[
                            n,
                            channel,
                            row_start:row_start + kernel_height,
                            column_start:column_start + kernel_width,
                        ]
                        maximum = np.max(window)
                        matches = np.argwhere(window == maximum)
                        if matches.size:
                            first_row, first_column = matches[0]
                            gradient[
                                n,
                                channel,
                                row_start + first_row,
                                column_start + first_column,
                            ] += grad_output.data[
                                n,
                                channel,
                                row,
                                column,
                            ]
        return (
            Tensor(
                gradient,
                dtype=value.data.dtype,
            ),
        )


class AvgPool2d(Function):
    """Average pooling over NCHW tensors, with optional padding."""

    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
        count_include_pad: bool = True,
    ) -> None:
        super().__init__()
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride if stride is not None else kernel_size)
        if isinstance(padding, int):
            if padding < 0:
                raise ValueError("padding must be non-negative")
            self.padding = (padding, padding)
        elif isinstance(padding, (tuple, list)) and len(padding) == 2:
            height, width = int(padding[0]), int(padding[1])
            if height < 0 or width < 0:
                raise ValueError("padding must be non-negative")
            self.padding = (height, width)
        else:
            raise TypeError("padding must be an int or a pair")
        self.count_include_pad = count_include_pad

    def forward(self, value: np.ndarray) -> np.ndarray:
        if value.ndim != 4:
            raise ValueError("AvgPool2d input must have shape (N, C, H, W)")

        batch, channels, height, width = value.shape
        kernel_height, kernel_width = self.kernel_size
        stride_height, stride_width = self.stride
        pad_height, pad_width = self.padding
        output_height = (
            height + 2 * pad_height - kernel_height
        ) // stride_height + 1
        output_width = (
            width + 2 * pad_width - kernel_width
        ) // stride_width + 1
        if output_height <= 0 or output_width <= 0:
            raise ValueError("kernel is larger than the padded input")

        padded = np.pad(
            value,
            (
                (0, 0),
                (0, 0),
                (pad_height, pad_height),
                (pad_width, pad_width),
            ),
            mode="constant",
            constant_values=0,
        )
        output = np.empty(
            (batch, channels, output_height, output_width),
            dtype=value.dtype,
        )
        kernel_area = kernel_height * kernel_width
        for n in range(batch):
            for channel in range(channels):
                for row in range(output_height):
                    row_start = row * stride_height
                    for column in range(output_width):
                        column_start = column * stride_width
                        window = padded[
                            n,
                            channel,
                            row_start:row_start + kernel_height,
                            column_start:column_start + kernel_width,
                        ]
                        if self.count_include_pad:
                            divisor = kernel_area
                        else:
                            divisor = np.count_nonzero(
                                (
                                    (np.arange(row_start, row_start + kernel_height) >= pad_height)
                                    & (np.arange(row_start, row_start + kernel_height) < height + pad_height)
                                )[:, None]
                                & (
                                    (np.arange(column_start, column_start + kernel_width) >= pad_width)
                                    & (np.arange(column_start, column_start + kernel_width) < width + pad_width)
                                )[None, :]
                            )
                            if divisor == 0:
                                divisor = 1
                        output[n, channel, row, column] = np.sum(window) / divisor
        return np.asarray(output)

    def backward(self, grad_output: Tensor | None) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)

        value = self.inputs[0]
        batch, channels, height, width = value.shape
        kernel_height, kernel_width = self.kernel_size
        stride_height, stride_width = self.stride
        pad_height, pad_width = self.padding
        output_height = (
            height + 2 * pad_height - kernel_height
        ) // stride_height + 1
        output_width = (
            width + 2 * pad_width - kernel_width
        ) // stride_width + 1
        gradient = np.zeros_like(value.data)

        for n in range(batch):
            for channel in range(channels):
                for row in range(output_height):
                    row_start = row * stride_height
                    for column in range(output_width):
                        column_start = column * stride_width
                        if self.count_include_pad:
                            divisor = kernel_height * kernel_width
                        else:
                            valid_rows = [
                                padded_row
                                for padded_row in range(row_start, row_start + kernel_height)
                                if pad_height <= padded_row < height + pad_height
                            ]
                            valid_columns = [
                                padded_column
                                for padded_column in range(column_start, column_start + kernel_width)
                                if pad_width <= padded_column < width + pad_width
                            ]
                            divisor = len(valid_rows) * len(valid_columns)
                            if divisor == 0:
                                continue

                        distributed = grad_output.data[
                            n,
                            channel,
                            row,
                            column,
                        ] / divisor
                        for padded_row in range(row_start, row_start + kernel_height):
                            if padded_row < pad_height or padded_row >= height + pad_height:
                                continue
                            for padded_column in range(column_start, column_start + kernel_width):
                                if padded_column < pad_width or padded_column >= width + pad_width:
                                    continue
                                gradient[
                                    n,
                                    channel,
                                    padded_row - pad_height,
                                    padded_column - pad_width,
                                ] += distributed

        return (
            Tensor(
                gradient,
                dtype=value.data.dtype,
            ),
        )