import numpy as np
import pytest

from KenanMiniNN.autograd.gradcheck import gradcheck
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn.modules.loss import CrossEntropyLoss, MSELoss


def test_mse_forward_reduction_modes() -> None:
    predictions = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    targets = Tensor([[1.0, 0.0], [3.0, 2.0]])

    mean_loss = MSELoss()(predictions, targets)
    sum_loss = MSELoss(reduction="sum")(predictions, targets)
    none_loss = MSELoss(reduction="none")(predictions, targets)

    assert mean_loss.item() == 2.0
    assert sum_loss.item() == 8.0
    np.testing.assert_array_equal(none_loss.data, [[0.0, 4.0], [0.0, 4.0]])


def test_mse_backward_gradcheck() -> None:
    predictions = Tensor([[1.0, 2.0]], dtype=np.float64, requires_grad=True)
    targets = Tensor([[0.5, 1.5]], dtype=np.float64)

    loss = MSELoss()(predictions, targets)
    loss.backward()

    np.testing.assert_allclose(predictions.grad.data, [[0.5, 0.5]])
    assert gradcheck(
        lambda prediction: MSELoss()(prediction, targets),
        [predictions.detach().requires_grad_(True)],
    )


def test_cross_entropy_value_and_gradient_2x3() -> None:
    logits = Tensor(
        [[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]],
        dtype=np.float64,
        requires_grad=True,
    )
    labels = Tensor([2, 1], dtype=np.int64)

    loss = CrossEntropyLoss()(logits, labels)
    loss.backward()

    shifted = logits.data - np.max(logits.data, axis=1, keepdims=True)
    probabilities = np.exp(shifted) / np.sum(
        np.exp(shifted),
        axis=1,
        keepdims=True,
    )
    expected = np.mean(
        np.max(logits.data, axis=1)
        + np.log(np.sum(np.exp(shifted), axis=1))
        - logits.data[np.arange(2), labels.data.astype(np.int64)]
    )
    np.testing.assert_allclose(loss.item(), expected)

    expected_gradient = probabilities
    expected_gradient[np.arange(2), labels.data] -= 1.0
    expected_gradient /= 2.0
    np.testing.assert_allclose(logits.grad.data, expected_gradient)


def test_cross_entropy_large_logits_and_reduction_modes() -> None:
    logits = Tensor([[1000.0, 1001.0, 999.0], [1000.0, 998.0, 997.0]])
    labels = Tensor([1, 0], dtype=np.int64)

    mean_loss = CrossEntropyLoss()(logits, labels)
    sum_loss = CrossEntropyLoss(reduction="sum")(logits, labels)
    none_loss = CrossEntropyLoss(reduction="none")(logits, labels)

    assert np.isfinite(mean_loss.item())
    assert np.isfinite(sum_loss.item())
    assert none_loss.shape == (2,)


def test_loss_input_validation() -> None:
    logits = Tensor([[1.0, 2.0]])

    with pytest.raises(ValueError, match="reduction"):
        MSELoss(reduction="invalid")
    with pytest.raises(ValueError, match="labels"):
        CrossEntropyLoss()(logits, Tensor([0.0]))
    with pytest.raises(ValueError, match="shape"):
        CrossEntropyLoss()(logits, Tensor([0, 1], dtype=np.int64))