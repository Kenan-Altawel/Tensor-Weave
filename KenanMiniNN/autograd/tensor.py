from __future__ import annotations

import numpy as np

from KenanMiniNN._dtype import resolve_dtype


class Tensor:
    """NumPy-backed data container with autograd metadata."""

    __array_priority__ = 1000
    __hash__ = object.__hash__

    def __init__(
        self,
        data: object,
        requires_grad: bool = False,
        dtype: np.dtype | type | str | None = None,
    ) -> None:
        """Create a Tensor with copied data and optional gradient tracking."""
        self.data = np.array(data, dtype=resolve_dtype(data, dtype), copy=True)
        if requires_grad and self.data.dtype.kind != "f":
            raise ValueError(
                "requires_grad=True is only supported for floating-point data"
            )

        self.grad = None
        self.creator: object | None = None
        self.requires_grad = requires_grad

    @property
    def grad(self) -> Tensor | None:
        """Return the accumulated gradient Tensor, if one is set."""
        return self._grad

    @grad.setter
    def grad(self, value: Tensor | None) -> None:
        if value is not None and not isinstance(value, Tensor):
            raise TypeError("grad must be a Tensor or None")
        self._grad = value

    @property
    def grad_fn(self) -> object | None:
        """Return the creator function associated with this Tensor."""
        return self.creator

    @property
    def is_leaf(self) -> bool:
        """Return whether this Tensor has no creator."""
        return self.creator is None

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape of the stored data."""
        return self.data.shape

    @property
    def ndim(self) -> int:
        """Return the number of dimensions in the stored data."""
        return self.data.ndim

    def size(self) -> tuple[int, ...]:
        """Return the shape as a tuple."""
        return self.data.shape

    @property
    def T(self) -> Tensor:
        """Return a transposed Tensor without gradient tracking."""
        return Tensor(self.data.T, dtype=self.data.dtype)

    def item(self) -> object:
        """Return the scalar value stored in a single-element Tensor."""
        return self.data.item()

    def numpy(self) -> np.ndarray:
        """Return the underlying NumPy array."""
        return self.data

    def detach(self) -> Tensor:
        """Return a copied Tensor without gradient tracking."""
        return Tensor(self.data, dtype=self.data.dtype)

    def backward(
        self,
        gradient: Tensor | None = None,
        retain_graph: bool = False,
        create_graph: bool = False,
    ) -> None:
        """Compute gradients from this Tensor and accumulate them on leaves."""
        from KenanMiniNN.autograd.engine import backward

        backward(
            self,
            gradient=gradient,
            retain_graph=retain_graph,
            create_graph=create_graph,
        )

    def requires_grad_(self, requires_grad: bool = True) -> Tensor:
        """Set gradient tracking and return this Tensor."""
        if requires_grad and self.data.dtype.kind != "f":
            raise ValueError(
                "requires_grad=True is only supported for floating-point data"
            )
        self.requires_grad = requires_grad
        return self

    def __repr__(self) -> str:
        """Return a readable representation of this Tensor."""
        return f"Tensor(data={self.data!r}, requires_grad={self.requires_grad})"
