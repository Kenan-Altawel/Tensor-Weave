import numpy as np

from KenanMiniNN.autograd.tensor import Tensor


def test_third_derivative_of_cubic() -> None:
    value = Tensor(3.0, requires_grad=True)

    cube = value * value * value
    cube.backward(create_graph=True)
    first = value.grad
    assert first is not None
    assert first.item() == 27.0

    value.grad = None
    first.backward(create_graph=True)
    second = value.grad
    assert second is not None
    assert second.item() == 18.0

    value.grad = None
    second.backward(create_graph=False)
    assert value.grad is not None
    assert value.grad.item() == 6.0


def test_higher_order_grad_is_tensor_and_supported() -> None:
    value = Tensor(2.0, dtype=np.float64, requires_grad=True)

    result = value * value
    result.backward(create_graph=True)

    first = value.grad
    assert isinstance(first, Tensor)
    assert first.requires_grad is True