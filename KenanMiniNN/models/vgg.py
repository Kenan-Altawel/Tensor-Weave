from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn.module import Module
from KenanMiniNN.nn.modules.activation import ReLU
from KenanMiniNN.nn.modules.container import Sequential
from KenanMiniNN.nn.modules.conv import Conv2d
from KenanMiniNN.nn.modules.dropout import Dropout
from KenanMiniNN.nn.modules.flatten import Flatten
from KenanMiniNN.nn.modules.linear import Linear
from KenanMiniNN.nn.modules.normalization import BatchNorm2d
from KenanMiniNN.nn.modules.pooling import AvgPool2d, MaxPool2d

VGGConfigItem = int | Literal["M", "A"]


class VGGBlock(Module):
    """A padded convolution block with optional batch normalization and ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("channel counts must be positive")

        self.conv = Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=not batch_norm,
        )
        self.norm = BatchNorm2d(out_channels) if batch_norm else None
        self.activation = ReLU()

    def forward(self, value: Tensor) -> Tensor:
        output = self.conv(value)
        if self.norm is not None:
            output = self.norm(output)
        return self.activation(output)


class VGG(Module):
    """Configurable VGG-style convolutional classifier."""

    def __init__(
        self,
        config: Sequence[VGGConfigItem],
        in_channels: int,
        num_classes: int,
        input_size: int | tuple[int, int],
        batch_norm: bool = True,
        dropout_p: float = 0.5,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or num_classes <= 0:
            raise ValueError("channel counts and num_classes must be positive")
        if isinstance(input_size, int):
            height, width = input_size, input_size
        elif isinstance(input_size, tuple) and len(input_size) == 2:
            height, width = input_size
        else:
            raise TypeError("input_size must be an int or a height-width pair")
        if height <= 0 or width <= 0:
            raise ValueError("input_size dimensions must be positive")
        if not config:
            raise ValueError("config must contain at least one layer")

        layers: list[Module] = []
        current_channels = in_channels
        has_convolution = False
        for item in config:
            if isinstance(item, bool):
                raise TypeError("config entries must be positive channels or pool tokens")
            if isinstance(item, int):
                if item <= 0:
                    raise ValueError("config channel counts must be positive")
                layers.append(VGGBlock(current_channels, item, batch_norm))
                current_channels = item
                has_convolution = True
            elif item == "M":
                layers.append(MaxPool2d(kernel_size=2, stride=2))
                height //= 2
                width //= 2
            elif item == "A":
                layers.append(AvgPool2d(kernel_size=2, stride=2))
                height //= 2
                width //= 2
            else:
                raise ValueError(f"unsupported VGG config entry: {item!r}")

            if height <= 0 or width <= 0:
                raise ValueError("config collapses a spatial dimension to zero")

        if not has_convolution:
            raise ValueError("config must contain at least one channel count")

        self.config = tuple(config)
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.input_size = (input_size, input_size) if isinstance(input_size, int) else input_size
        self.features = Sequential(*layers)
        self.classifier = Sequential(
            Flatten(start_dim=1),
            Dropout(dropout_p),
            Linear(current_channels * height * width, num_classes),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.classifier(self.features(value))