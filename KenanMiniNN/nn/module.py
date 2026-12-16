from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn.parameter import Parameter


class Module:
    """Base class for modules that own parameters and submodules."""

    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "_buffers", {})
        object.__setattr__(self, "training", True)

    def _require_initialized(self) -> None:
        if not hasattr(self, "_parameters"):
            raise RuntimeError(
                f"{type(self).__name__}.__init__ must call super().__init__()"
            )

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"_parameters", "_modules", "_buffers", "training"}:
            object.__setattr__(self, name, value)
            return

        if hasattr(self, "_parameters"):
            if isinstance(value, Parameter):
                self._parameters[name] = value
                object.__setattr__(self, name, value)
                return
            if name in self._parameters:
                del self._parameters[name]

            if isinstance(value, Module):
                self._modules[name] = value
                object.__setattr__(self, name, value)
                return
            if name in self._modules:
                del self._modules[name]

            if name in self._buffers:
                if value is None:
                    del self._buffers[name]
                elif isinstance(value, Tensor):
                    self._buffers[name] = value
                    object.__setattr__(self, name, value)
                    return
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if hasattr(self, "_parameters"):
            self._parameters.pop(name, None)
            self._modules.pop(name, None)
            self._buffers.pop(name, None)
        if hasattr(self, name):
            object.__delattr__(self, name)

    def register_buffer(self, name: str, value: Tensor | None) -> None:
        self._require_initialized()
        if name in self._parameters or name in self._modules:
            raise KeyError(f"{name} is already registered")
        if value is None:
            self._buffers.pop(name, None)
        else:
            if not isinstance(value, Tensor):
                raise TypeError("buffers must be Tensors")
            self._buffers[name] = value
        object.__setattr__(self, name, value)

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Parameter]]:
        self._require_initialized()
        seen: set[int] = set()

        def visit(module: Module, parent: str) -> Iterator[tuple[str, Parameter]]:
            for name, parameter in module._parameters.items():
                if id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                yield ((parent + "." if parent else "") + name, parameter)
            for name, child in module._modules.items():
                child_prefix = ((parent + "." if parent else "") + name)
                yield from visit(child, child_prefix)

        yield from visit(self, prefix)

    def parameters(self) -> Iterator[Parameter]:
        for _, parameter in self.named_parameters():
            yield parameter

    def named_buffers(self, prefix: str = "") -> Iterator[tuple[str, Tensor]]:
        self._require_initialized()
        seen: set[int] = set()

        def visit(module: Module, parent: str) -> Iterator[tuple[str, Tensor]]:
            for name, buffer in module._buffers.items():
                full_name = ((parent + "." if parent else "") + name)
                if id(buffer) not in seen:
                    seen.add(id(buffer))
                    yield full_name, buffer
            for name, child in module._modules.items():
                child_prefix = ((parent + "." if parent else "") + name)
                yield from visit(child, child_prefix)

        yield from visit(self, prefix)

    def children(self) -> Iterator["Module"]:
        self._require_initialized()
        seen: set[int] = set()
        for child in self._modules.values():
            if id(child) not in seen:
                seen.add(id(child))
                yield child

    def modules(self) -> Iterator["Module"]:
        self._require_initialized()
        seen: set[int] = set()

        def visit(module: Module) -> Iterator["Module"]:
            if id(module) in seen:
                return
            seen.add(id(module))
            yield module
            for child in module.children():
                yield from visit(child)

        yield from visit(self)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._require_initialized()
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            f"{type(self).__name__} must implement forward(*args, **kwargs)"
        )

    def train(self, mode: bool = True) -> "Module":
        self._require_initialized()
        self.training = mode
        for child in self.children():
            child.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._require_initialized()
        for parameter in self.parameters():
            parameter.grad = None if set_to_none else Parameter(
                np.zeros_like(parameter.data),
                dtype=parameter.data.dtype,
            )

    def state_dict(self) -> dict[str, Tensor]:
        self._require_initialized()
        state: dict[str, Tensor] = {}
        for name, parameter in self.named_parameters():
            state[name] = Tensor(
                parameter.data,
                dtype=parameter.data.dtype,
            )
        for name, buffer in self.named_buffers():
            state[name] = Tensor(
                buffer.data,
                dtype=buffer.data.dtype,
            )
        return state

    def load_state_dict(self, state_dict: dict[str, Tensor]) -> None:
        self._require_initialized()
        expected = self.state_dict()
        missing = [name for name in expected if name not in state_dict]
        unexpected = [name for name in state_dict if name not in expected]
        if missing or unexpected:
            raise RuntimeError(
                f"Error(s) in loading state_dict: missing={missing}, unexpected={unexpected}"
            )

        parameter_names = dict(self.named_parameters())
        buffer_names = dict(self.named_buffers())
        for name, parameter in parameter_names.items():
            value = state_dict[name]
            if not isinstance(value, Tensor):
                raise TypeError(f"{name} state value must be a Tensor")
            if value.shape != parameter.shape:
                raise RuntimeError(f"{name} size mismatch")
            parameter.data = np.array(
                value.data,
                dtype=parameter.data.dtype,
                copy=True,
            )
        for name, buffer in buffer_names.items():
            value = state_dict[name]
            if not isinstance(value, Tensor):
                raise TypeError(f"{name} state value must be a Tensor")
            if value.shape != buffer.shape:
                raise RuntimeError(f"{name} size mismatch")
            buffer.data = np.array(
                value.data,
                dtype=buffer.data.dtype,
                copy=True,
            )