import numpy as np

from KenanMiniNN.autograd.gradcheck import gradcheck
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn.modules.normalization import BatchNorm2d


def test_batchnorm_train_normalizes_each_channel() -> None:
    batchnorm = BatchNorm2d(2)
    value = Tensor(
        np.arange(16, dtype=np.float32).reshape(2, 2, 2, 2),
        requires_grad=True,
    )

    output = batchnorm(value)

    assert output.shape == value.shape
    assert batchnorm.running_mean.shape == (2,)
    assert batchnorm.running_var.shape == (2,)
    np.testing.assert_allclose(
        output.data.mean(axis=(0, 2, 3)),
        np.zeros(2),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        output.data.var(axis=(0, 2, 3)),
        np.ones(2),
        atol=1e-6,
    )


def test_batchnorm_eval_uses_running_stats_and_no_update() -> None:
    batchnorm = BatchNorm2d(2)
    batchnorm.train()
    batchnorm(Tensor(np.arange(16, dtype=np.float32).reshape(2, 2, 2, 2)))

    running_mean = batchnorm.running_mean.data.copy()
    running_var = batchnorm.running_var.data.copy()

    batchnorm.eval()
    output = batchnorm(Tensor(np.ones((1, 2, 2, 2))))

    assert output.shape == (1, 2, 2, 2)
    np.testing.assert_array_equal(batchnorm.running_mean.data, running_mean)
    np.testing.assert_array_equal(batchnorm.running_var.data, running_var)


def test_batchnorm_running_stats_update_only_in_training() -> None:
    batchnorm = BatchNorm2d(1)
    batchnorm.train()
    batchnorm(Tensor([[[[1.0, 3.0], [5.0, 7.0]]]]))

    mean = batchnorm.running_mean.item()
    var = batchnorm.running_var.item()
    assert mean != 0.0
    assert var != 1.0

    batchnorm.eval()
    batchnorm(Tensor([[[[100.0, 100.0], [100.0, 100.0]]]]))
    assert batchnorm.running_mean.item() == mean
    assert batchnorm.running_var.item() == var


def test_batchnorm_gradcheck_train_mode() -> None:
    gamma = Tensor([1.0, 1.2], dtype=np.float64, requires_grad=True)
    beta = Tensor([0.1, -0.2], dtype=np.float64, requires_grad=True)
    value = Tensor(
        np.arange(16, dtype=np.float64).reshape(2, 2, 2, 2),
        dtype=np.float64,
        requires_grad=True,
    )

    batchnorm = BatchNorm2d(2)
    batchnorm.gamma = gamma
    batchnorm.beta = beta

    assert gradcheck(
        lambda x, g, b: BatchNorm2d(2, gamma=g, beta=b)(x),
        [value, gamma, beta],
    )


def test_batchnorm_custom_gamma_beta_are_parameters() -> None:
    gamma = Tensor([1.0, 1.2], dtype=np.float32)
    beta = Tensor([0.1, -0.2], dtype=np.float32)
    batchnorm = BatchNorm2d(2, gamma=gamma, beta=beta)

    assert isinstance(batchnorm.gamma, Tensor)
    assert batchnorm.gamma.requires_grad is True
    assert isinstance(batchnorm.beta, Tensor)
    assert batchnorm.beta.requires_grad is True
    assert dict(batchnorm.named_parameters()).keys() >= {"gamma", "beta"}