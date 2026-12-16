import numpy as np

from KenanMiniNN.autograd.tensor import Tensor


def test_reshape_transpose_and_getitem_backward() -> None:
    value = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)

    reshaped = value.reshape((4,))
    reshaped.backward(Tensor([1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_array_equal(value.grad.data, [[1.0, 2.0], [3.0, 4.0]])

    value.grad = None
    transposed = value.transpose(0, 1)
    transposed.backward(Tensor([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_array_equal(value.grad.data, [[1.0, 2.0], [3.0, 4.0]])

    value.grad = None
    selected = value[0, :]
    selected.backward(Tensor([2.0, 5.0]))
    np.testing.assert_array_equal(value.grad.data, [[2.0, 5.0], [0.0, 0.0]])


def test_concat_stack_broadcast_and_squeeze_unsqueeze() -> None:
    left = Tensor([1.0, 2.0], requires_grad=True)
    right = Tensor([3.0, 4.0], requires_grad=True)

    concatenated = left.concat(right)
    concatenated.backward(Tensor([1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_array_equal(left.grad.data, [1.0, 2.0])
    np.testing.assert_array_equal(right.grad.data, [3.0, 4.0])

    left.grad = None
    right.grad = None
    stacked = left.stack(right, axis=0)
    stacked.backward(Tensor([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_array_equal(left.grad.data, [1.0, 2.0])
    np.testing.assert_array_equal(right.grad.data, [3.0, 4.0])

    left.grad = None
    expanded = left.unsqueeze(0)
    assert expanded.shape == (1, 2)
    expanded.backward(Tensor([[2.0, 3.0]]))
    np.testing.assert_array_equal(left.grad.data, [2.0, 3.0])