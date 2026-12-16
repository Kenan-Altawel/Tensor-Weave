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

    def __add__(self, other: object) -> Tensor:
        from KenanMiniNN.ops._utils import as_tensor
        from KenanMiniNN.ops.arithmetic import Add

        return Add()(self, as_tensor(other))

    def __radd__(self, other: object) -> Tensor:
        return self.__add__(other)

    def __sub__(self, other: object) -> Tensor:
        from KenanMiniNN.ops._utils import as_tensor
        from KenanMiniNN.ops.arithmetic import Sub

        return Sub()(self, as_tensor(other))

    def __rsub__(self, other: object) -> Tensor:
        from KenanMiniNN.ops._utils import as_tensor
        from KenanMiniNN.ops.arithmetic import Sub

        return Sub()(as_tensor(other), self)

    def __mul__(self, other: object) -> Tensor:
        from KenanMiniNN.ops._utils import as_tensor
        from KenanMiniNN.ops.arithmetic import Mul

        return Mul()(self, as_tensor(other))

    def __rmul__(self, other: object) -> Tensor:
        return self.__mul__(other)

    def __truediv__(self, other: object) -> Tensor:
        from KenanMiniNN.ops._utils import as_tensor
        from KenanMiniNN.ops.arithmetic import Div

        return Div()(self, as_tensor(other))

    def __rtruediv__(self, other: object) -> Tensor:
        from KenanMiniNN.ops._utils import as_tensor
        from KenanMiniNN.ops.arithmetic import Div

        return Div()(as_tensor(other), self)

    def __pow__(self, exponent: object) -> Tensor:
        from KenanMiniNN.ops._utils import as_tensor
        from KenanMiniNN.ops.arithmetic import Pow

        if isinstance(exponent, Tensor):
            return Pow()(self, exponent)
        if np.isscalar(exponent):
            return Pow(exponent)(self)
        return Pow()(self, as_tensor(exponent))

    def __rpow__(self, base: object) -> Tensor:
        from KenanMiniNN.ops._utils import as_tensor
        from KenanMiniNN.ops.arithmetic import Pow

        return Pow()(as_tensor(base), self)

    def __neg__(self) -> Tensor:
        from KenanMiniNN.ops.arithmetic import Neg

        return Neg()(self)

    def __matmul__(self, other: object) -> Tensor:
        from KenanMiniNN.ops._utils import as_tensor
        from KenanMiniNN.ops.arithmetic import MatMul

        return MatMul()(self, as_tensor(other))

    def __rmatmul__(self, other: object) -> Tensor:
        from KenanMiniNN.ops._utils import as_tensor
        from KenanMiniNN.ops.arithmetic import MatMul

        return MatMul()(as_tensor(other), self)

    def exp(self) -> Tensor:
        from KenanMiniNN.ops.elementwise import Exp
        return Exp()(self)

    def log(self) -> Tensor:
        from KenanMiniNN.ops.elementwise import Log
        return Log()(self)

    def sin(self) -> Tensor:
        from KenanMiniNN.ops.elementwise import Sin
        return Sin()(self)

    def cos(self) -> Tensor:
        from KenanMiniNN.ops.elementwise import Cos
        return Cos()(self)

    def sqrt(self) -> Tensor:
        from KenanMiniNN.ops.elementwise import Sqrt
        return Sqrt()(self)

    def abs(self) -> Tensor:
        from KenanMiniNN.ops.elementwise import Abs
        return Abs()(self)

    def clip(self, minimum: float, maximum: float) -> Tensor:
        from KenanMiniNN.ops.elementwise import Clip
        return Clip(minimum, maximum)(self)

    def sum(
        self,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> Tensor:
        from KenanMiniNN.ops.reduction import Sum
        return Sum(axis, keepdims)(self)

    def mean(
        self,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> Tensor:
        from KenanMiniNN.ops.reduction import Mean
        return Mean(axis, keepdims)(self)

    def var(
        self,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> Tensor:
        from KenanMiniNN.ops.reduction import Var
        return Var(axis, keepdims)(self)

    def max(
        self,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> Tensor:
        from KenanMiniNN.ops.reduction import Max
        return Max(axis, keepdims)(self)

    def reshape(self, shape: int | tuple[int, ...]) -> Tensor:
        from KenanMiniNN.ops.shape import Reshape
        if isinstance(shape, int):
            shape = (shape,)
        return Reshape(tuple(shape))(self)

    def transpose(self, *axes: int) -> Tensor:
        from KenanMiniNN.ops.shape import Transpose
        return Transpose(tuple(axes) if axes else None)(self)

    def permute(self, *axes: int) -> Tensor:
        return self.transpose(*axes)

    def __getitem__(self, key: object) -> Tensor:
        from KenanMiniNN.ops.shape import GetItem
        return GetItem(key)(self)

    def concat(self, *others: Tensor | object, axis: int = 0) -> Tensor:
        from KenanMiniNN.ops._utils import as_tensor
        from KenanMiniNN.ops.shape import Concat
        return Concat(axis)(self, *(as_tensor(other) for other in others))

    def stack(self, *others: Tensor | object, axis: int = 0) -> Tensor:
        from KenanMiniNN.ops._utils import as_tensor
        from KenanMiniNN.ops.shape import Stack
        return Stack(axis)(self, *(as_tensor(other) for other in others))

    def broadcast_to(self, shape: int | tuple[int, ...]) -> Tensor:
        from KenanMiniNN.ops.shape import BroadcastTo
        if isinstance(shape, int):
            shape = (shape,)
        return BroadcastTo(tuple(shape))(self)

    def squeeze(self, axis: int | tuple[int, ...] | None = None) -> Tensor:
        from KenanMiniNN.ops.shape import Squeeze
        return Squeeze(axis)(self)

    def unsqueeze(self, axis: int) -> Tensor:
        from KenanMiniNN.ops.shape import Unsqueeze
        return Unsqueeze(axis)(self)

    def relu(self) -> Tensor:
        from KenanMiniNN.ops.activation import ReLU
        return ReLU()(self)

    def sigmoid(self) -> Tensor:
        from KenanMiniNN.ops.activation import Sigmoid
        return Sigmoid()(self)

    def tanh(self) -> Tensor:
        from KenanMiniNN.ops.activation import Tanh
        return Tanh()(self)

    def softmax(self, dim: int = -1) -> Tensor:
        from KenanMiniNN.ops.activation import Softmax
        return Softmax(dim=dim)(self)

    def __repr__(self) -> str:
        """Return a readable representation of this Tensor."""
        return f"Tensor(data={self.data!r}, requires_grad={self.requires_grad})"
