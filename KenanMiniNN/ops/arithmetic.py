import numpy as np

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.grad_mode import is_grad_enabled
from KenanMiniNN.autograd.tensor import Tensor


class Add(Function):
    """Elementwise addition for equally shaped Tensors."""

    def forward(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return np.asarray(np.add(left, right))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        if not is_grad_enabled():
            return grad_output.detach(), grad_output.detach()
        return grad_output, grad_output


class Mul(Function):
    """Elementwise multiplication for equally shaped Tensors."""

    def forward(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return np.asarray(np.multiply(left, right))

    def backward(
        self, grad_output: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        if grad_output is None:
            return None, None
        left, right = self.inputs
        return Mul()(grad_output, right), Mul()(grad_output, left)