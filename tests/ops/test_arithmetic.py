import numpy as np

from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.ops import arithmetic as arithmetic_module


def arithmetic_types() -> tuple[type, type]:
    assert hasattr(arithmetic_module, "Add")
    assert hasattr(arithmetic_module, "Mul")
    return arithmetic_module.Add, arithmetic_module.Mul


def test_add_forward_and_creator_metadata() -> None:
    add_type, _ = arithmetic_types()
    left = Tensor([1.0, 2.0], requires_grad=True)
    right = Tensor([3.0, 4.0])
    operation = add_type()

    result = operation(left, right)

    np.testing.assert_array_equal(result.data, [4.0, 6.0])
    assert result.requires_grad is True
    assert result.creator is operation
    assert operation.inputs == (left, right)


def test_add_backward_returns_tensor_gradient_for_each_input() -> None:
    add_type, _ = arithmetic_types()
    left = Tensor([1.0, 2.0], requires_grad=True)
    right = Tensor([3.0, 4.0], requires_grad=True)
    operation = add_type()
    operation(left, right)
    upstream = Tensor([5.0, 6.0])

    left_grad, right_grad = operation.backward(upstream)

    assert isinstance(left_grad, Tensor)
    assert isinstance(right_grad, Tensor)
    np.testing.assert_array_equal(left_grad.data, upstream.data)
    np.testing.assert_array_equal(right_grad.data, upstream.data)
    assert left_grad is upstream
    assert right_grad is upstream


def test_mul_forward_and_tensor_backward() -> None:
    _, mul_type = arithmetic_types()
    left = Tensor([2.0, 3.0], requires_grad=True)
    right = Tensor([4.0, 5.0], requires_grad=True)
    operation = mul_type()
    result = operation(left, right)
    upstream = Tensor([7.0, 11.0])

    left_grad, right_grad = operation.backward(upstream)

    np.testing.assert_array_equal(result.data, [8.0, 15.0])
    assert result.creator is operation
    assert isinstance(left_grad, Tensor)
    assert isinstance(right_grad, Tensor)
    np.testing.assert_array_equal(left_grad.data, [28.0, 55.0])
    np.testing.assert_array_equal(right_grad.data, [14.0, 33.0])


def test_mul_backward_builds_graph_when_tracking_is_enabled() -> None:
    _, mul_type = arithmetic_types()
    left = Tensor([2.0], requires_grad=True)
    right = Tensor([3.0], requires_grad=True)
    upstream = Tensor([1.0], requires_grad=True)
    operation = mul_type()
    operation(left, right)

    left_grad, right_grad = operation.backward(upstream)

    assert isinstance(left_grad.creator, type(operation))
    assert isinstance(right_grad.creator, type(operation))
    assert left_grad.requires_grad is True
    assert right_grad.requires_grad is True
    assert left_grad.creator.inputs == (upstream, right)
    assert right_grad.creator.inputs == (upstream, left)


def test_mul_backward_respects_disabled_gradient_tracking() -> None:
    from KenanMiniNN.autograd.grad_mode import is_grad_enabled, set_grad_enabled

    _, mul_type = arithmetic_types()
    left = Tensor([2.0], requires_grad=True)
    right = Tensor([3.0], requires_grad=True)
    upstream = Tensor([1.0])
    operation = mul_type()
    operation(left, right)
    previous = is_grad_enabled()

    try:
        set_grad_enabled(False)
        left_grad, right_grad = operation.backward(upstream)
    finally:
        set_grad_enabled(previous)

    assert left_grad.creator is None
    assert right_grad.creator is None
    assert left_grad.requires_grad is False
    assert right_grad.requires_grad is False


def test_add_backward_detaches_gradient_when_tracking_is_disabled() -> None:
    from KenanMiniNN.autograd.grad_mode import is_grad_enabled, set_grad_enabled

    add_type, _ = arithmetic_types()
    operation = add_type()
    operation(Tensor([1.0], requires_grad=True), Tensor([2.0], requires_grad=True))
    upstream = Tensor([1.0], requires_grad=True)
    previous = is_grad_enabled()

    try:
        set_grad_enabled(False)
        left_grad, right_grad = operation.backward(upstream)
    finally:
        set_grad_enabled(previous)

    assert left_grad.requires_grad is False
    assert right_grad.requires_grad is False
    assert left_grad.creator is None
    assert right_grad.creator is None


def test_add_and_mul_preserve_output_dtype() -> None:
    add_type, mul_type = arithmetic_types()
    left = Tensor([1.0], dtype=np.float64)
    right = Tensor([2.0], dtype=np.float64)

    add_result = add_type()(left, right)
    mul_result = mul_type()(left, right)

    assert add_result.data.dtype == np.dtype(np.float64)
    assert mul_result.data.dtype == np.dtype(np.float64)


def test_ops_package_exports_add_and_mul() -> None:
    from KenanMiniNN import ops

    assert ops.Add is arithmetic_module.Add
    assert ops.Mul is arithmetic_module.Mul