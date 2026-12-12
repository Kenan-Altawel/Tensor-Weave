import numpy as np
import pytest

from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.ops.arithmetic import Add, Mul


def test_backward_on_scalar_add_mul_chain() -> None:
    value = Tensor(3.0, requires_grad=True)
    squared = Mul()(value, value)
    result = Add()(squared, value)

    result.backward()

    assert isinstance(value.grad, Tensor)
    assert value.grad.item() == 7.0
    assert squared.grad is None


def test_backward_accumulates_diamond_contributions() -> None:
    value = Tensor(3.0, requires_grad=True)
    left = Mul()(value, value)
    right = Add()(value, value)
    result = Add()(left, right)

    result.backward()

    assert value.grad is not None
    assert value.grad.item() == 8.0
    assert left.grad is None
    assert right.grad is None


def test_backward_requires_explicit_gradient_for_non_scalar_output() -> None:
    value = Tensor([2.0, 3.0], requires_grad=True)
    result = Mul()(value, value)

    with pytest.raises(RuntimeError, match="non-scalar"):
        result.backward()


def test_backward_uses_explicit_tensor_gradient() -> None:
    value = Tensor([2.0, 3.0], requires_grad=True)
    result = Mul()(value, value)
    upstream = Tensor([1.0, 2.0])

    result.backward(gradient=upstream)

    assert value.grad is not None
    np.testing.assert_array_equal(value.grad.data, [4.0, 12.0])
    np.testing.assert_array_equal(upstream.data, [1.0, 2.0])


def test_backward_rejects_gradient_with_wrong_shape() -> None:
    value = Tensor([2.0, 3.0], requires_grad=True)
    result = Mul()(value, value)

    with pytest.raises(ValueError, match="shape"):
        result.backward(gradient=Tensor([1.0]))


def test_backward_rejects_non_tensor_gradient() -> None:
    value = Tensor(2.0, requires_grad=True)
    result = Mul()(value, value)

    with pytest.raises(TypeError, match="Tensor"):
        result.backward(gradient=np.array(1.0))


def test_backward_rejects_untracked_output() -> None:
    result = Add()(Tensor(1.0), Tensor(2.0))

    with pytest.raises(RuntimeError, match="does not require gradients"):
        result.backward()


def test_backward_releases_graph_and_rejects_second_call() -> None:
    value = Tensor(2.0, requires_grad=True)
    result = Mul()(value, value)
    creator = result.creator

    result.backward()

    assert creator.released is True
    assert creator.inputs == ()
    with pytest.raises(RuntimeError, match="freed"):
        result.backward()


def test_retain_graph_allows_repeated_backward_and_accumulation() -> None:
    value = Tensor(2.0, requires_grad=True)
    result = Mul()(value, value)

    result.backward(retain_graph=True)
    assert value.grad is not None
    assert value.grad.item() == 4.0

    result.backward(retain_graph=True)

    assert value.grad.item() == 8.0
    assert result.creator.released is False


def test_backward_handles_deep_graph_iteratively() -> None:
    value = Tensor(0.0, requires_grad=True)
    result = value
    constant = Tensor(1.0)
    for _ in range(5000):
        result = Add()(result, constant)

    result.backward()

    assert value.grad is not None
    assert value.grad.item() == 1.0


def test_backward_does_not_mutate_shared_upstream_gradient() -> None:
    value = Tensor([2.0, 3.0], requires_grad=True)
    result = Add()(value, value)
    upstream = Tensor([4.0, 5.0])

    result.backward(gradient=upstream)

    assert value.grad is not None
    np.testing.assert_array_equal(value.grad.data, [8.0, 10.0])
    np.testing.assert_array_equal(upstream.data, [4.0, 5.0])


def test_create_graph_supports_higher_order_gradients() -> None:
    value = Tensor(2.0, requires_grad=True)
    square = Mul()(value, value)
    cube = Mul()(square, value)

    cube.backward(create_graph=True)

    first_derivative = value.grad
    assert first_derivative is not None
    assert first_derivative.item() == 12.0
    assert first_derivative.requires_grad is True

    value.grad = None
    first_derivative.backward(create_graph=True)
    second_derivative = value.grad
    assert second_derivative is not None
    assert second_derivative.item() == 12.0
    assert second_derivative.requires_grad is True

    value.grad = None
    second_derivative.backward()

    assert value.grad is not None
    assert value.grad.item() == 6.0