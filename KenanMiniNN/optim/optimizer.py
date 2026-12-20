from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from KenanMiniNN.nn.parameter import Parameter


class Optimizer:
    """Base class for optimizers that update Module Parameters."""

    def __init__(
        self,
        params: Iterable[Parameter] | None,
        defaults: dict[str, Any],
    ) -> None:
        if params is None:
            params = []
        self.defaults = dict(defaults)
        self.param_groups: list[dict[str, Any]] = []
        self.state: dict[int, dict[str, Any]] = {}
        self.add_param_group({"params": list(params)})

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        group = dict(self.defaults)
        group.update(param_group)

        params = group.get("params")
        if params is None:
            raise TypeError("param group must contain 'params'")
        if isinstance(params, Parameter):
            params = [params]
        else:
            params = list(params)
        if any(not isinstance(param, Parameter) for param in params):
            raise TypeError("optimizer parameters must be Parameters")

        existing = {
            id(param)
            for current_group in self.param_groups
            for param in current_group["params"]
        }
        unique_params = []
        for param in params:
            if id(param) not in existing:
                unique_params.append(param)
                existing.add(id(param))
        if not unique_params:
            group["params"] = []
        else:
            group["params"] = unique_params
        self.param_groups.append(group)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for group in self.param_groups:
            for parameter in group["params"]:
                parameter.grad = None if set_to_none else Parameter(
                    parameter.data * 0.0,
                    dtype=parameter.data.dtype,
                )

    def step(self) -> None:
        raise NotImplementedError