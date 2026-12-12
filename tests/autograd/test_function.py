import gc
import weakref

import numpy as np

from KenanMiniNN.autograd import function as function_module
from KenanMiniNN.autograd import grad_mode as grad_mode_module
from KenanMiniNN.autograd.tensor import Tensor


def pair_output_type() -> type:
    assert hasattr(function_module, "Function")

    class PairOutput(function_module.Function):
        def forward(self, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return value + 1, value - 1

        def backward(
            self, grad_a: Tensor | None, grad_b: Tensor | None
        ) -> tuple[Tensor,]:
            (value,) = self.inputs
            grad_a_data = (
                np.zeros_like(value.data) if grad_a is None else grad_a.data
            )
            grad_b_data = (
                np.zeros_like(value.data) if grad_b is None else grad_b.data
            )
            return (
                Tensor(grad_a_data + grad_b_data, dtype=value.data.dtype),
            )

    return PairOutput


def test_function_links_outputs_to_creator_and_retains_inputs() -> None:
    value = Tensor([1.0], requires_grad=True)
    function = pair_output_type()()
    result, other = function(value)

    assert function.inputs == (value,)
    assert result.creator is function
    assert result.grad_fn is function
    assert result.requires_grad is True
    assert result.is_leaf is False
    assert other.creator is function
    assert len(function.outputs) == 2
    assert function.outputs[0]() is result
    assert function.outputs[1]() is other


def test_function_outputs_are_weakly_referenced() -> None:
    value = Tensor([1.0], requires_grad=True)
    function = pair_output_type()()
    result, other = function(value)
    result_ref = weakref.ref(result)
    other_ref = weakref.ref(other)

    del result, other
    gc.collect()

    assert result_ref() is None
    assert other_ref() is None
    assert all(output_ref() is None for output_ref in function.outputs)
    assert function.inputs == (value,)


def test_function_retains_input_after_call() -> None:
    value = Tensor([1.0], requires_grad=True)
    value_ref = weakref.ref(value)
    function = pair_output_type()()
    result, other = function(value)

    del value
    gc.collect()

    assert value_ref() is function.inputs[0]
    del result, other, function
    gc.collect()
    assert value_ref() is None


def test_creator_is_collectable_after_output_is_deleted() -> None:
    value = Tensor([1.0], requires_grad=True)
    outputs = pair_output_type()()(value)
    result = outputs[0]
    creator_ref = weakref.ref(result.creator)

    del outputs, result
    gc.collect()

    assert creator_ref() is None


def test_function_does_not_attach_creator_when_inputs_do_not_track_grad() -> None:
    result, other = pair_output_type()()(Tensor([1.0]))

    assert result.requires_grad is False
    assert result.creator is None
    assert result.grad_fn is None
    assert result.is_leaf is True
    assert other.creator is None


def test_function_respects_gradient_enabled_flag() -> None:
    output_type = pair_output_type()
    previous = grad_mode_module.is_grad_enabled()
    try:
        grad_mode_module.set_grad_enabled(False)
        result, _ = output_type()(Tensor([1.0], requires_grad=True))

        assert result.requires_grad is False
        assert result.creator is None
    finally:
        grad_mode_module.set_grad_enabled(previous)


def test_set_grad_enabled_returns_previous_state() -> None:
    assert hasattr(grad_mode_module, "is_grad_enabled")
    assert hasattr(grad_mode_module, "set_grad_enabled")
    previous = grad_mode_module.is_grad_enabled()
    try:
        assert grad_mode_module.set_grad_enabled(not previous) is previous
        assert grad_mode_module.is_grad_enabled() is (not previous)
    finally:
        grad_mode_module.set_grad_enabled(previous)


def test_autograd_package_exports_function_and_grad_mode() -> None:
    from KenanMiniNN import autograd

    assert autograd.Function is function_module.Function
    assert callable(autograd.is_grad_enabled)
    assert callable(autograd.set_grad_enabled)


def test_backward_contract_returns_tensor_gradients() -> None:
    value = Tensor([1.0], requires_grad=True)
    function = pair_output_type()()
    function(value)
    grad_a = Tensor([2.0])
    grad_b = Tensor([3.0])

    (input_grad,) = function.backward(grad_a, grad_b)

    assert isinstance(input_grad, Tensor)
    np.testing.assert_array_equal(input_grad.data, [5.0])


def test_backward_accumulates_gradients_from_multiple_function_outputs() -> None:
    from KenanMiniNN.ops.arithmetic import Add

    value = Tensor([2.0], requires_grad=True)
    first, second = pair_output_type()()(value)
    result = Add()(first, second)

    result.backward()

    assert value.grad is not None
    np.testing.assert_array_equal(value.grad.data, [2.0])


def test_backward_passes_none_for_unused_function_output() -> None:
    value = Tensor([2.0], requires_grad=True)
    first, _ = pair_output_type()()(value)

    first.backward()

    assert value.grad is not None
    np.testing.assert_array_equal(value.grad.data, [1.0])


def test_function_instance_cannot_be_reused() -> None:
    operation = pair_output_type()()
    operation(Tensor([1.0], requires_grad=True))

    with np.testing.assert_raises(RuntimeError):
        operation(Tensor([2.0], requires_grad=True))