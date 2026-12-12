from __future__ import annotations

from abc import ABC, abstractmethod
import weakref

import numpy as np

from KenanMiniNN.autograd.grad_mode import is_grad_enabled
from KenanMiniNN.autograd.tensor import Tensor


class Function(ABC):
    """One invocation of a differentiable operation."""

    def __init__(self) -> None:
        self.inputs: tuple[Tensor, ...] = ()
        self.outputs: tuple[weakref.ReferenceType[Tensor], ...] = ()

    @property
    def released(self) -> bool:
        """Return whether this operation's saved inputs have been released."""
        return bool(self.outputs) and not self.inputs

    def __call__(self, *inputs: Tensor) -> Tensor | tuple[Tensor, ...]:
        """Run forward and link outputs to this operation when tracking."""
        if not inputs:
            raise ValueError("Function requires at least one Tensor input")
        if any(not isinstance(value, Tensor) for value in inputs):
            raise TypeError("Function inputs must all be Tensors")
        if self.inputs or self.outputs:
            raise RuntimeError("Function instances can only be called once")

        self.inputs = tuple(inputs)
        raw_outputs = self.forward(*(value.data for value in self.inputs))
        arrays = raw_outputs if isinstance(raw_outputs, tuple) else (raw_outputs,)
        if not arrays:
            raise ValueError("Function.forward must return at least one output")
        if any(not isinstance(value, np.ndarray) for value in arrays):
            raise TypeError("Function.forward outputs must be NumPy arrays")

        requires_grad = is_grad_enabled() and any(
            value.requires_grad for value in self.inputs
        )
        outputs = tuple(
            Tensor(value, requires_grad=requires_grad, dtype=value.dtype)
            for value in arrays
        )
        if requires_grad:
            for output in outputs:
                output.creator = self

        self.outputs = tuple(weakref.ref(output) for output in outputs)
        return outputs[0] if len(outputs) == 1 else outputs

    def release(self) -> None:
        """Release saved inputs after backward when the graph is not retained."""
        self.inputs = ()

    @abstractmethod
    def forward(self, *inputs: np.ndarray) -> np.ndarray | tuple[np.ndarray, ...]:
        """Compute operation output arrays from input arrays."""

    @abstractmethod
    def backward(
        self, *grad_outputs: Tensor | None
    ) -> tuple[Tensor | None, ...]:
        """Return one Tensor gradient (or None) for each input."""