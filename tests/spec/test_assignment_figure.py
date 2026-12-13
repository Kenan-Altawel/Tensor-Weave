import numpy as np

from KenanMiniNN.autograd.tensor import Tensor


def test_assignment_forward_and_backward_values() -> None:
    x1 = Tensor(2.0, dtype=np.float64, requires_grad=True)
    x2 = Tensor(3.0, dtype=np.float64, requires_grad=True)

    a = x1 * x2
    y1 = a.log()
    y2 = x2.sin()
    z = y1 * y2
    z.backward()

    assert np.isclose(z.item(), 0.252851, rtol=1e-5)
    assert np.isclose(x1.grad.item(), 0.07056, rtol=1e-3)
    assert np.isclose(x2.grad.item(), -1.72679, rtol=1e-3)