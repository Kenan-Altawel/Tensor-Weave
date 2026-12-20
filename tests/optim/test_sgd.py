import numpy as np

from KenanMiniNN.nn import Parameter
from KenanMiniNN.optim import SGD


def test_sgd_updates_parameter_without_tracking() -> None:
    parameter = Parameter([1.0, -1.0])
    parameter.grad = __import__("KenanMiniNN").Tensor([0.5, 1.0])
    optimizer = SGD([parameter], lr=0.1)

    optimizer.step()

    np.testing.assert_allclose(parameter.data, [0.95, -1.1])
    assert parameter.creator is None


def test_sgd_skips_parameters_without_grad() -> None:
    parameter = Parameter([1.0])
    optimizer = SGD([parameter], lr=0.1)

    optimizer.step()

    np.testing.assert_allclose(parameter.data, [1.0])


def test_sgd_momentum_accumulates_velocity() -> None:
    parameter = Parameter([1.0])
    parameter.grad = __import__("KenanMiniNN").Tensor([2.0])
    optimizer = SGD([parameter], lr=0.1, momentum=0.9)

    optimizer.step()
    np.testing.assert_allclose(parameter.data, [0.8])

    parameter.grad = __import__("KenanMiniNN").Tensor([2.0])
    optimizer.step()
    np.testing.assert_allclose(parameter.data, [0.42])


def test_optimizer_materializes_generator_and_zero_grad() -> None:
    first = Parameter([1.0])
    second = Parameter([2.0])
    first.grad = __import__("KenanMiniNN").Tensor([1.0])
    second.grad = __import__("KenanMiniNN").Tensor([1.0])
    optimizer = SGD((parameter for parameter in (first, second)), lr=0.1)

    optimizer.zero_grad(set_to_none=True)
    assert first.grad is None
    assert second.grad is None

    optimizer.add_param_group({"params": [first], "lr": 0.05})
    assert len(optimizer.param_groups) == 2