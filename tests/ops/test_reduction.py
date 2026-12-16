import numpy as np

from KenanMiniNN.autograd.tensor import Tensor


def test_sum_and_mean_axis_keepdims() -> None:
    value = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)

    total = value.sum()
    total.backward()
    np.testing.assert_array_equal(value.grad.data, np.ones((2, 2)))

    value.grad = None
    mean = value.mean(axis=1, keepdims=True)
    mean.backward(Tensor([[1.0], [1.0]]))
    np.testing.assert_array_equal(value.grad.data, [[0.5, 0.5], [0.5, 0.5]])


def test_var_forward_and_backward() -> None:
    value = Tensor([1.0, 2.0, 3.0], requires_grad=True)

    variance = value.var()
    variance.backward()

    assert np.isclose(variance.item(), 2.0 / 3.0)
    np.testing.assert_allclose(value.grad.data, [-2.0 / 3.0, 0.0, 2.0 / 3.0])


def test_max_documented_equal_value_behavior() -> None:
    value = Tensor([[1.0, 3.0, 3.0], [2.0, 0.0, 1.0]], requires_grad=True)

    maximum = value.max(axis=1)
    maximum.backward(Tensor([1.0, 1.0]))

    np.testing.assert_array_equal(
        value.grad.data,
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    )