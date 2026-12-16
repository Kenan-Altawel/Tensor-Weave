from __future__ import annotations

import numpy as np

from KenanMiniNN.nn.parameter import Parameter


def zeros(parameter: Parameter) -> Parameter:
    parameter.data.fill(0)
    return parameter


def ones(parameter: Parameter) -> Parameter:
    parameter.data.fill(1)
    return parameter


def uniform(parameter: Parameter, a: float = 0.0, b: float = 1.0) -> Parameter:
    if parameter.data.dtype.kind != "f":
        raise TypeError("uniform initialization requires floating-point Parameter")
    parameter.data[...] = np.random.uniform(a, b, size=parameter.data.shape)
    return parameter


def normal(parameter: Parameter, mean: float = 0.0, std: float = 1.0) -> Parameter:
    if parameter.data.dtype.kind != "f":
        raise TypeError("normal initialization requires floating-point Parameter")
    parameter.data[...] = np.random.normal(mean, std, size=parameter.data.shape)
    return parameter


def xavier_uniform(parameter: Parameter, gain: float = 1.0) -> Parameter:
    if parameter.data.ndim < 2:
        raise ValueError("xavier_uniform requires at least 2 dimensions")
    fan_in = parameter.data.shape[1]
    fan_out = parameter.data.shape[0]
    bound = gain * np.sqrt(6.0 / (fan_in + fan_out))
    return uniform(parameter, -bound, bound)


def xavier_normal(parameter: Parameter, gain: float = 1.0) -> Parameter:
    if parameter.data.ndim < 2:
        raise ValueError("xavier_normal requires at least 2 dimensions")
    fan_in = parameter.data.shape[1]
    fan_out = parameter.data.shape[0]
    std = gain * np.sqrt(2.0 / (fan_in + fan_out))
    return normal(parameter, 0.0, std)