import numpy as np

from KenanMiniNN.autograd.gradcheck import gradcheck
from KenanMiniNN.autograd.tensor import Tensor


def test_gradcheck_scalar_and_vector_operations() -> None:
    value = Tensor([1.2, 0.7], dtype=np.float64, requires_grad=True)

    assert gradcheck(lambda x: x.exp() + x.sin(), [value])
    assert gradcheck(lambda x: (x * x).sum(), [value])