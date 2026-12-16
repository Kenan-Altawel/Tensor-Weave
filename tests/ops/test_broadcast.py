import numpy as np

from KenanMiniNN.autograd.tensor import Tensor


def test_add_broadcast_gradients_match_input_shapes() -> None:
    left = Tensor(np.ones((3, 1)), requires_grad=True)
    right = Tensor(np.ones((1, 4)), requires_grad=True)

    result = left + right
    result.backward(Tensor(np.ones((3, 4))))

    assert left.grad is not None
    assert right.grad is not None
    assert left.grad.shape == left.shape
    assert right.grad.shape == right.shape
    np.testing.assert_array_equal(left.grad.data, np.full((3, 1), 4.0))
    np.testing.assert_array_equal(right.grad.data, np.full((1, 4), 3.0))


def test_scalar_and_matrix_broadcast_gradients() -> None:
    scalar = Tensor(2.0, requires_grad=True)
    matrix = Tensor(np.ones((3, 4)), requires_grad=True)

    result = scalar + matrix
    result.backward(Tensor(np.ones((3, 4))))

    assert scalar.grad is not None
    assert matrix.grad is not None
    assert scalar.grad.shape == ()
    assert matrix.grad.shape == (3, 4)
    np.testing.assert_array_equal(scalar.grad.data, np.full((), 12.0))


def test_vector_matrix_broadcast_mul_gradients() -> None:
    vector = Tensor([2.0, 3.0, 4.0], requires_grad=True)
    matrix = Tensor(np.ones((3, 3)), requires_grad=True)

    result = vector * matrix
    result.backward(Tensor(np.ones((3, 3))))

    assert vector.grad is not None
    assert matrix.grad is not None
    assert vector.grad.shape == (3,)
    assert matrix.grad.shape == (3, 3)
    np.testing.assert_array_equal(vector.grad.data, [3.0, 3.0, 3.0])