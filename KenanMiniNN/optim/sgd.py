from __future__ import annotations

from collections.abc import Iterable

from KenanMiniNN.autograd.grad_mode import no_grad
from KenanMiniNN.nn.parameter import Parameter
from KenanMiniNN.optim.optimizer import Optimizer


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum."""

    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float = 0.01,
        momentum: float = 0.0,
    ) -> None:
        if lr < 0:
            raise ValueError("lr must be non-negative")
        if momentum < 0:
            raise ValueError("momentum must be non-negative")
        super().__init__(
            params,
            defaults={"lr": lr, "momentum": momentum},
        )

    def step(self) -> None:
        with no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                momentum = group["momentum"]
                for parameter in group["params"]:
                    if parameter.grad is None:
                        continue

                    parameter_id = id(parameter)
                    parameter_state = self.state.setdefault(parameter_id, {})
                    velocity = parameter_state.get("momentum_buffer")
                    if velocity is None:
                        velocity = parameter.grad.data.copy()
                    else:
                        velocity = momentum * velocity + parameter.grad.data
                    parameter_state["momentum_buffer"] = velocity
                    parameter.data = parameter.data - lr * velocity