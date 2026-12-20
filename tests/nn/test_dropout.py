import numpy as np

from KenanMiniNN import manual_seed
from KenanMiniNN.autograd.gradcheck import gradcheck
from KenanMiniNN.nn.modules.dropout import Dropout
from KenanMiniNN.autograd.tensor import Tensor


def test_dropout_eval_is_identity() -> None:
    dropout = Dropout(p=0.5)
    dropout.eval()
    value = Tensor([1.0, 2.0, 3.0])

    np.testing.assert_array_equal(dropout(value).data, value.data)


def test_dropout_training_is_inverted() -> None:
    manual_seed(123)
    dropout = Dropout(p=0.5)
    dropout.train()
    value = Tensor(np.ones((1, 100)), requires_grad=True)

    output = dropout(value)

    kept = np.count_nonzero(output.data)
    assert 20 <= kept <= 80
    np.testing.assert_allclose(np.mean(output.data), np.mean(value.data), rtol=0.25)
    assert np.isfinite(output.data).all()


def test_dropout_rejects_invalid_probability() -> None:
    import pytest

    with pytest.raises(ValueError, match="probability"):
        Dropout(p=-0.1)
    with pytest.raises(ValueError, match="probability"):
        Dropout(p=1.1)


def test_dropout_probability_one_drops_every_element_in_train() -> None:
    dropout = Dropout(p=1.0)
    dropout.train()

    output = dropout(Tensor([1.0, 2.0, 3.0], requires_grad=True))

    np.testing.assert_array_equal(output.data, [0.0, 0.0, 0.0])


def test_dropout_gradcheck_with_fixed_training_mask() -> None:
    value = Tensor(
        np.linspace(0.5, 2.0, 12, dtype=np.float64).reshape(3, 4),
        dtype=np.float64,
        requires_grad=True,
    )
    dropout = Dropout(p=0.25)
    dropout.train()

    def apply_fixed_mask(input_value: Tensor) -> Tensor:
        manual_seed(1701)
        return dropout(input_value)

    output = apply_fixed_mask(value)
    mask = output.data != 0.0
    assert mask.any()
    assert np.logical_not(mask).any()

    upstream = Tensor(
        np.arange(1.0, 13.0, dtype=np.float64).reshape(3, 4),
        dtype=np.float64,
    )
    output.backward(upstream)

    assert value.grad is not None
    np.testing.assert_allclose(
        value.grad.data,
        upstream.data * mask / (1.0 - dropout.p),
    )
    assert gradcheck(apply_fixed_mask, [value])


def test_dropout_eval_gradient_is_identity() -> None:
    dropout = Dropout(p=0.25)
    dropout.eval()
    value = Tensor([0.5, 1.5, 2.5], dtype=np.float64, requires_grad=True)
    upstream = Tensor([3.0, -2.0, 0.25], dtype=np.float64)

    output = dropout(value)
    output.backward(upstream)

    assert value.grad is not None
    np.testing.assert_array_equal(value.grad.data, upstream.data)