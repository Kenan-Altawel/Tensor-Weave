import numpy as np
from reference import (
    finite_difference_grad,
    linear_forward,
    linear_tanh_sum_grad_x,
    tanh_forward,
)


def test_numpy_forward_and_analytical_grad(
    sample_batch: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    x, w, b = sample_batch

    out = tanh_forward(linear_forward(x, w, b))
    assert out.shape == (4, 2)
    assert np.all(np.isfinite(out))

    grad_analytical = linear_tanh_sum_grad_x(x, w, b)
    grad_numerical = finite_difference_grad(
        lambda x_in: float(np.sum(tanh_forward(linear_forward(x_in, w, b)))),
        x,
    )

    assert grad_analytical.shape == x.shape
    assert np.allclose(grad_analytical, grad_numerical, rtol=1e-6, atol=1e-8)