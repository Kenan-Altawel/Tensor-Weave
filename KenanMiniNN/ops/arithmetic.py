import numpy as np

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.grad_mode import is_grad_enabled
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.ops._utils import unbroadcast


class Add(Function):
    """Elementwise addition with NumPy broadcasting."""

    def forward(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return np.asarray(np.add(left, right))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        if not is_grad_enabled():
            grad_output = grad_output.detach()
        left, right = self.inputs
        return (
            unbroadcast(grad_output, left.shape),
            unbroadcast(grad_output, right.shape),
        )


class Mul(Function):
    """Elementwise multiplication with NumPy broadcasting."""

    def forward(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return np.asarray(np.multiply(left, right))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        left, right = self.inputs
        left_grad = Mul()(grad_output, right)
        right_grad = Mul()(grad_output, left)
        return (
            unbroadcast(left_grad, left.shape),
            unbroadcast(right_grad, right.shape),
        )


class Sub(Function):
    """Elementwise subtraction with NumPy broadcasting."""

    def forward(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return np.asarray(np.subtract(left, right))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        left, right = self.inputs
        if not is_grad_enabled():
            left_grad = grad_output.detach()
            right_grad = Tensor(
                -grad_output.data,
                dtype=grad_output.data.dtype,
            )
        else:
            left_grad = grad_output
            right_grad = Neg()(grad_output)
        return (
            unbroadcast(left_grad, left.shape),
            unbroadcast(right_grad, right.shape),
        )


class Div(Function):
    """Elementwise division with NumPy broadcasting."""

    def forward(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return np.asarray(np.true_divide(left, right))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        left, right = self.inputs

        if is_grad_enabled():
            left_grad = Div()(grad_output, right)
            right_grad = Mul()(
                Neg()(Mul()(grad_output, left)),
                Pow()(right, -2),
            )
        else:
            left_grad = Tensor(
                np.divide(grad_output.data, right.data),
                dtype=np.result_type(grad_output.data.dtype, right.data.dtype),
            )
            right_grad = Tensor(
                -grad_output.data * left.data / np.square(right.data),
                dtype=np.result_type(
                    grad_output.data.dtype,
                    left.data.dtype,
                    right.data.dtype,
                ),
            )
        return (
            unbroadcast(left_grad, left.shape),
            unbroadcast(right_grad, right.shape),
        )


class Pow(Function):
    """Raise a Tensor to a Tensor or constant exponent."""

    def __init__(self, exponent: object | None = None) -> None:
        super().__init__()
        self._exponent = exponent

    def forward(self, *inputs: np.ndarray) -> np.ndarray:
        if len(inputs) == 1:
            return np.asarray(np.power(inputs[0], self._exponent))
        return np.asarray(np.power(inputs[0], inputs[1]))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,) * len(self.inputs)
        base = self.inputs[0]

        if len(self.inputs) == 1:
            exponent = Tensor(
                self._exponent,
                dtype=np.dtype(np.float32)
                if np.isscalar(self._exponent)
                else np.asarray(self._exponent).dtype,
            )
            left_grad = Mul()(
                grad_output,
                Mul()(exponent, Pow(self._exponent - 1)(base)),
            )
            return (left_grad,)

        exponent = self.inputs[1]
        exponent_minus_one = Tensor(
            exponent.data - 1,
            dtype=exponent.data.dtype,
        )
        if is_grad_enabled():
            left_grad = Mul()(
                grad_output,
                Mul()(exponent, Pow()(base, exponent_minus_one)),
            )
        else:
            left_grad = Tensor(
                grad_output.data
                * exponent.data
                * np.power(base.data, exponent.data - 1),
                dtype=np.result_type(
                    grad_output.data.dtype,
                    base.data.dtype,
                    exponent.data.dtype,
                ),
            )
        right_grad = Tensor(
            grad_output.data
            * np.power(base.data, exponent.data)
            * np.log(base.data),
            dtype=np.result_type(
                grad_output.data.dtype,
                base.data.dtype,
                exponent.data.dtype,
            ),
        )
        return (
            unbroadcast(left_grad, base.shape),
            unbroadcast(right_grad, exponent.shape),
        )


class Neg(Function):
    """Negate a Tensor."""

    def forward(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(np.negative(value))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, ...]:
        if grad_output is None:
            return (None,)
        if not is_grad_enabled():
            return (grad_output.detach(),)
        return (Neg()(grad_output),)


class MatMul(Function):
    """Matrix multiplication for 1-D, 2-D, and batched 2-D tensors."""

    def forward(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return np.asarray(np.matmul(left, right))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        left, right = self.inputs

        if left.ndim == 1 and right.ndim == 1:
            left_grad = Tensor(
                grad_output.data * right.data,
                dtype=np.result_type(grad_output.data.dtype, right.data.dtype),
            )
            right_grad = Tensor(
                grad_output.data * left.data,
                dtype=np.result_type(grad_output.data.dtype, left.data.dtype),
            )
        elif left.ndim == 1:
            left_grad = Tensor(
                np.matmul(grad_output.data, np.swapaxes(right.data, -1, -2)),
                dtype=np.result_type(grad_output.data.dtype, right.data.dtype),
            )
            if right.ndim == 2:
                right_grad = Tensor(
                    np.outer(left.data, grad_output.data),
                    dtype=np.result_type(left.data.dtype, grad_output.data.dtype),
                )
            else:
                right_grad = Tensor(
                    np.matmul(
                        left.data.reshape((1,) * (right.ndim - 1) + (left.data.size,)),
                        grad_output.data.reshape(
                            grad_output.data.shape[:-1] + (grad_output.data.shape[-1],)
                        ),
                    ),
                    dtype=np.result_type(left.data.dtype, grad_output.data.dtype),
                )
        elif right.ndim == 1:
            left_grad = Tensor(
                np.multiply(
                    grad_output.data[..., np.newaxis]
                    if grad_output.data.ndim > 1
                    else grad_output.data,
                    right.data,
                ),
                dtype=np.result_type(grad_output.data.dtype, right.data.dtype),
            )
            right_grad = Tensor(
                np.matmul(
                    np.swapaxes(left.data, -1, -2),
                    grad_output.data,
                ),
                dtype=np.result_type(left.data.dtype, grad_output.data.dtype),
            )
        else:
            left_grad = Tensor(
                np.matmul(
                    grad_output.data,
                    np.swapaxes(right.data, -1, -2),
                ),
                dtype=np.result_type(grad_output.data.dtype, right.data.dtype),
            )
            right_grad = Tensor(
                np.matmul(
                    np.swapaxes(left.data, -1, -2),
                    grad_output.data,
                ),
                dtype=np.result_type(left.data.dtype, grad_output.data.dtype),
            )
        return left_grad, right_grad