import numpy as np

from KenanMiniNN.autograd.tensor import Tensor


def test_elementwise_operations_backward() -> None:
    value = Tensor([1.0, 2.0], dtype=np.float64, requires_grad=True)

    exp_result = value.exp()
    exp_result.backward(Tensor([1.0, 1.0], dtype=np.float64))
    np.testing.assert_allclose(value.grad.data, np.exp([1.0, 2.0]))

    value.grad = None
    log_result = value.log()
    log_result.backward(Tensor([1.0, 1.0], dtype=np.float64))
    np.testing.assert_allclose(value.grad.data, [1.0, 0.5])

    value.grad = None
    trig_result = value.sin()
    trig_result.backward(Tensor([1.0, 1.0], dtype=np.float64))
    np.testing.assert_allclose(value.grad.data, np.cos([1.0, 2.0]))

    value.grad = None
    clipped_input = Tensor([1.6, 2.0], dtype=np.float64, requires_grad=True)
    clipped = clipped_input.clip(1.5, 1.8)
    clipped.backward(Tensor([1.0, 1.0], dtype=np.float64))
    np.testing.assert_allclose(clipped_input.grad.data, [1.0, 0.0])