from __future__ import annotations

from typing import Iterable

import numpy as np

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.grad_mode import is_grad_enabled
from KenanMiniNN.autograd.tensor import Tensor


def _pair(value: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    if isinstance(value, int):
        if value < 0:
            raise ValueError("stride and padding must be non-negative")
        return value, value
    if isinstance(value, (tuple, list)) and len(value) == 2:
        height, width = int(value[0]), int(value[1])
        if height < 0 or width < 0:
            raise ValueError("stride and padding must be non-negative")
        return height, width
    raise TypeError("value must be an int or a pair")


def conv2d_forward_reference(
    input_array: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    stride: int | tuple[int, int] = (1, 1),
    padding: int | tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Slow NCHW reference implementation of Conv2d."""
    stride_height, stride_width = _pair(stride)
    pad_height, pad_width = _pair(padding)
    if stride_height == 0 or stride_width == 0:
        raise ValueError("stride must be positive")
    if padding in (0, (0, 0), [0, 0]):
        pad_height = pad_width = 0

    batch, in_channels, height, width = input_array.shape
    out_channels, weight_channels, kernel_height, kernel_width = weight.shape
    if in_channels != weight_channels:
        raise ValueError("input and weight channel counts do not match")

    output_height = (
        height + 2 * pad_height - kernel_height
    ) // stride_height + 1
    output_width = (
        width + 2 * pad_width - kernel_width
    ) // stride_width + 1
    if output_height <= 0 or output_width <= 0:
        raise ValueError("kernel is larger than the padded input")

    padded = np.pad(
        input_array,
        (
            (0, 0),
            (0, 0),
            (pad_height, pad_height),
            (pad_width, pad_width),
        ),
    )
    output = np.zeros(
        (batch, out_channels, output_height, output_width),
        dtype=np.result_type(input_array.dtype, weight.dtype),
    )
    for n in range(batch):
        for out_channel in range(out_channels):
            for out_row in range(output_height):
                row = out_row * stride_height
                for out_column in range(output_width):
                    column = out_column * stride_width
                    patch = padded[
                        n,
                        :,
                        row:row + kernel_height,
                        column:column + kernel_width,
                    ]
                    output[n, out_channel, out_row, out_column] = np.sum(
                        patch * weight[out_channel]
                    )
    if bias is not None:
        output += bias.reshape(1, -1, 1, 1)
    return output


class Conv2d(Function):
    """Two-dimensional convolution over NCHW tensors."""

    def __init__(
        self,
        stride: int | tuple[int, int] = (1, 1),
        padding: int | tuple[int, int] = (0, 0),
    ) -> None:
        super().__init__()
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        if 0 in self.stride:
            raise ValueError("stride must be positive")

    def forward(
        self,
        input_array: np.ndarray,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
    ) -> np.ndarray:
        if input_array.ndim != 4:
            raise ValueError("Conv2d input must have shape (N, C, H, W)")
        if weight.ndim != 4:
            raise ValueError("Conv2d weight must have shape (O, C, kH, kW)")

        batch, in_channels, height, width = input_array.shape
        out_channels, weight_channels, kernel_height, kernel_width = weight.shape
        if in_channels != weight_channels:
            raise ValueError("input and weight channel counts do not match")
        if bias is not None:
            if bias.ndim != 1 or bias.shape[0] != out_channels:
                raise ValueError("bias must have shape (out_channels,)")

        stride_height, stride_width = self.stride
        pad_height, pad_width = self.padding
        padded_height = height + 2 * pad_height
        padded_width = width + 2 * pad_width
        output_height = (padded_height - kernel_height) // stride_height + 1
        output_width = (padded_width - kernel_width) // stride_width + 1
        if output_height <= 0 or output_width <= 0:
            raise ValueError("kernel is larger than the padded input")

        padded = np.pad(
            input_array,
            (
                (0, 0),
                (0, 0),
                (pad_height, pad_height),
                (pad_width, pad_width),
            ),
        )
        windows = np.lib.stride_tricks.sliding_window_view(
            padded,
            (kernel_height, kernel_width),
            axis=(2, 3),
        )
        windows = windows[
            :,
            :,
            ::stride_height,
            ::stride_width,
            :,
            :,
        ]
        if windows.shape[2] != output_height or windows.shape[3] != output_width:
            raise ValueError("kernel, stride, or padding produces an invalid shape")

        columns = windows.transpose(0, 2, 3, 1, 4, 5).reshape(
            batch * output_height * output_width,
            weight_channels * kernel_height * kernel_width,
        )
        output = columns @ weight.reshape(out_channels, -1).T
        output = output.reshape(batch, output_height, output_width, out_channels)
        output = output.transpose(0, 3, 1, 2)
        if bias is not None:
            output = output + bias.reshape(1, out_channels, 1, 1)
        return np.asarray(output)

    def backward(
        self,
        grad_output: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None, None, None) if len(self.inputs) == 3 else (None, None)
        input_tensor, weight_tensor = self.inputs[0], self.inputs[1]
        input_array = input_tensor.data
        weight = weight_tensor.data
        batch, in_channels, height, width = input_array.shape
        out_channels, weight_channels, kernel_height, kernel_width = weight.shape
        stride_height, stride_width = self.stride
        pad_height, pad_width = self.padding

        pad_height = int(pad_height)
        pad_width = int(pad_width)
        padded_height = height + 2 * pad_height
        padded_width = width + 2 * pad_width
        output_height = (
            padded_height - kernel_height
        ) // stride_height + 1
        output_width = (
            padded_width - kernel_width
        ) // stride_width + 1

        padded = np.pad(
            input_array,
            (
                (0, 0),
                (0, 0),
                (pad_height, pad_height),
                (pad_width, pad_width),
            ),
        )
        windows = np.lib.stride_tricks.sliding_window_view(
            padded,
            (kernel_height, kernel_width),
            axis=(2, 3),
        )
        windows = windows[
            :,
            :,
            ::stride_height,
            ::stride_width,
            :,
            :,
        ]
        columns = windows.transpose(0, 2, 3, 1, 4, 5).reshape(
            batch * output_height * output_width,
            in_channels * kernel_height * kernel_width,
        )
        grad_matrix = grad_output.data.transpose(0, 2, 3, 1).reshape(
            batch * output_height * output_width,
            out_channels,
        )

        grad_weight = (
            grad_matrix.T @ columns
        ).reshape(out_channels, in_channels, kernel_height, kernel_width)

        grad_columns = grad_matrix @ weight.reshape(out_channels, -1)
        grad_columns = grad_columns.reshape(
            batch,
            output_height,
            output_width,
            in_channels,
            kernel_height,
            kernel_width,
        )
        grad_padded = np.zeros_like(padded)
        for n in range(batch):
            for out_row in range(output_height):
                row = out_row * stride_height
                for out_column in range(output_width):
                    column = out_column * stride_width
                    grad_padded[
                        n,
                        :,
                        row:row + kernel_height,
                        column:column + kernel_width,
                    ] += grad_columns[
                        n,
                        out_row,
                        out_column,
                    ]

        grad_input = grad_padded[
            :,
            :,
            pad_height:pad_height + height if pad_height else height,
            pad_width:pad_width + width if pad_width else width,
        ]

        dtype = np.result_type(
            grad_output.data.dtype,
            input_array.dtype,
            weight.dtype,
        )
        grad_input_tensor = Tensor(grad_input, dtype=dtype)
        grad_weight_tensor = Tensor(grad_weight, dtype=dtype)
        if len(self.inputs) == 3:
            grad_bias = np.sum(
                grad_output.data,
                axis=(0, 2, 3),
            )
            grad_bias_tensor = Tensor(grad_bias, dtype=dtype)
            return grad_input_tensor, grad_weight_tensor, grad_bias_tensor
        return grad_input_tensor, grad_weight_tensor


conv2d = conv2d_forward_reference