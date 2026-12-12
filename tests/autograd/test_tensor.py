import numpy as np

import KenanMiniNN
from KenanMiniNN import _dtype
from KenanMiniNN import factory as factory_module
from KenanMiniNN.autograd import tensor as tensor_module


def test_float_inputs_default_to_float32() -> None:
    assert _dtype.resolve_dtype([1.0, 2.0]) == np.dtype(np.float32)
    assert _dtype.resolve_dtype(np.array([1.0], dtype=np.float64)) == np.dtype(
        np.float32
    )


def test_integer_inputs_default_to_int64() -> None:
    assert _dtype.resolve_dtype([1, 2]) == np.dtype(np.int64)
    assert _dtype.resolve_dtype(np.array([1], dtype=np.int32)) == np.dtype(np.int64)


def test_other_input_dtypes_are_preserved() -> None:
    assert _dtype.resolve_dtype(np.array([True], dtype=np.bool_)) == np.dtype(
        np.bool_
    )
    assert _dtype.resolve_dtype(np.array([1 + 2j], dtype=np.complex64)) == np.dtype(
        np.complex64
    )


def test_explicit_dtype_is_respected() -> None:
    assert _dtype.resolve_dtype([1, 2], dtype=np.float64) == np.dtype(np.float64)
    assert _dtype.resolve_dtype([1.0], dtype="float16") == np.dtype(np.float16)


def test_tensor_constructs_from_list_array_and_scalar() -> None:
    tensor_type = tensor_module.Tensor
    from_list = tensor_type([1.0, 2.0])
    from_array = tensor_type(np.array([[3.0, 4.0]], dtype=np.float32))
    from_scalar = tensor_type(5.0)

    np.testing.assert_array_equal(from_list.data, [1.0, 2.0])
    np.testing.assert_array_equal(from_array.data, [[3.0, 4.0]])
    assert from_scalar.data.shape == ()
    assert from_scalar.data.item() == 5.0


def test_tensor_uses_dtype_policy() -> None:
    tensor_type = tensor_module.Tensor
    assert tensor_type([1.0]).data.dtype == np.dtype(np.float32)
    assert tensor_type([1]).data.dtype == np.dtype(np.int64)
    assert tensor_type([1.0], dtype=np.float64).data.dtype == np.dtype(np.float64)


def test_tensor_copies_input_array() -> None:
    source = np.array([1.0, 2.0], dtype=np.float32)
    tensor = tensor_module.Tensor(source)

    assert not np.shares_memory(tensor.data, source)
    source[0] = 9.0
    assert tensor.data[0] == 1.0


def test_tensor_preserves_empty_shape() -> None:
    tensor = tensor_module.Tensor([])

    assert tensor.data.shape == (0,)
    assert tensor.data.dtype == np.dtype(np.float32)


def test_tensor_initializes_leaf_metadata() -> None:
    tensor = tensor_module.Tensor([1.0], requires_grad=True)
    creator = object()

    assert tensor.grad is None
    assert tensor.creator is None
    assert tensor.grad_fn is None
    assert tensor.requires_grad is True
    assert tensor.is_leaf is True

    tensor.creator = creator
    assert tensor.grad_fn is creator
    assert tensor.is_leaf is False


def test_grad_accepts_only_tensor_or_none() -> None:
    tensor = tensor_module.Tensor([1.0], requires_grad=True)
    gradient = tensor_module.Tensor([2.0])

    tensor.grad = gradient
    assert tensor.grad is gradient

    with np.testing.assert_raises(TypeError):
        tensor.grad = np.array([3.0])


def test_tensor_rejects_grad_for_non_float_data() -> None:
    with np.testing.assert_raises(ValueError):
        tensor_module.Tensor([1], requires_grad=True)


def test_shape_ndim_and_size() -> None:
    tensor = tensor_module.Tensor([[1.0, 2.0], [3.0, 4.0]])

    assert tensor.shape == (2, 2)
    assert tensor.ndim == 2
    assert tensor.size() == (2, 2)


def test_transpose_property() -> None:
    tensor = tensor_module.Tensor([[1.0, 2.0], [3.0, 4.0]])
    transposed = tensor.T

    assert isinstance(transposed, tensor_module.Tensor)
    np.testing.assert_array_equal(transposed.data, [[1.0, 3.0], [2.0, 4.0]])
    assert transposed.shape == (2, 2)
    assert transposed.requires_grad is False


def test_transpose_preserves_explicit_dtype() -> None:
    tensor = tensor_module.Tensor(
        np.array([[1.123456789]], dtype=np.float64),
        dtype=np.float64,
    )

    assert tensor.T.data.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(tensor.T.data, tensor.data.T)


def test_transpose_does_not_claim_gradient_tracking() -> None:
    tensor = tensor_module.Tensor([[1.0, 2.0]], requires_grad=True)

    assert tensor.T.requires_grad is False


def test_item_for_single_value() -> None:
    assert tensor_module.Tensor(3.5).item() == 3.5


def test_numpy_returns_array() -> None:
    tensor = tensor_module.Tensor([1.0, 2.0])
    result = tensor.numpy()

    assert isinstance(result, np.ndarray)
    assert result is tensor.data
    np.testing.assert_array_equal(result, tensor.data)


def test_detach_clears_gradient_tracking() -> None:
    tensor = tensor_module.Tensor(
        np.array([1.123456789, 2.0], dtype=np.float64),
        requires_grad=True,
        dtype=np.float64,
    )
    detached = tensor.detach()

    assert detached is not tensor
    assert detached.requires_grad is False
    assert detached.creator is None
    assert not np.shares_memory(detached.data, tensor.data)
    assert detached.data.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(detached.data, tensor.data)


def test_requires_grad_mutator_returns_self() -> None:
    tensor = tensor_module.Tensor([1.0])

    result = tensor.requires_grad_()

    assert result is tensor
    assert tensor.requires_grad is True


def test_requires_grad_mutator_rejects_non_float_data() -> None:
    tensor = tensor_module.Tensor([1])

    with np.testing.assert_raises(ValueError):
        tensor.requires_grad_()


def test_repr_includes_tensor_state() -> None:
    tensor = tensor_module.Tensor([1.0], requires_grad=True)
    representation = repr(tensor)

    assert "Tensor" in representation
    assert "requires_grad=True" in representation
    assert "data=" in representation


def test_array_priority_and_identity_hash() -> None:
    tensor = tensor_module.Tensor([1.0])

    assert tensor_module.Tensor.__array_priority__ == 1000
    assert isinstance(hash(tensor), int)


def test_tensor_has_no_forward_method() -> None:
    assert not hasattr(tensor_module.Tensor, "forward")


def test_tensor_factory() -> None:
    tensor = factory_module.tensor([1.0, 2.0], dtype=np.float64, requires_grad=True)

    assert isinstance(tensor, tensor_module.Tensor)
    assert tensor.data.dtype == np.dtype(np.float64)
    assert tensor.requires_grad is True


def test_zeros_and_ones_factories() -> None:
    zeros = factory_module.zeros((2, 3))
    ones = factory_module.ones((2, 3), dtype=np.int64)

    assert zeros.shape == (2, 3)
    assert zeros.data.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(zeros.data, np.zeros((2, 3), dtype=np.float32))
    assert ones.data.dtype == np.dtype(np.int64)
    np.testing.assert_array_equal(ones.data, np.ones((2, 3), dtype=np.int64))


def test_randn_factory_shape_and_dtype() -> None:
    tensor = factory_module.randn((2, 3), requires_grad=True)

    assert tensor.shape == (2, 3)
    assert tensor.data.dtype == np.dtype(np.float32)
    assert tensor.requires_grad is True
    assert np.all(np.isfinite(tensor.data))


def test_randn_rejects_non_float_dtype() -> None:
    with np.testing.assert_raises(TypeError):
        factory_module.randn((2, 2), dtype=np.int64)


def test_manual_seed_reproduces_randn() -> None:
    factory_module.manual_seed(123)
    first = factory_module.randn((2, 2)).data
    factory_module.manual_seed(123)
    second = factory_module.randn((2, 2)).data

    np.testing.assert_array_equal(first, second)


def test_root_exports_step_three_api() -> None:
    assert KenanMiniNN.Tensor is tensor_module.Tensor
    assert callable(KenanMiniNN.tensor)
    assert callable(KenanMiniNN.zeros)
    assert callable(KenanMiniNN.ones)
    assert callable(KenanMiniNN.randn)
    assert callable(KenanMiniNN.manual_seed)
