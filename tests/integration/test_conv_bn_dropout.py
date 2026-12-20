import numpy as np

from KenanMiniNN import Tensor, manual_seed
from KenanMiniNN.nn import (
    BatchNorm2d,
    Conv2d,
    Dropout,
    Flatten,
    Linear,
    ReLU,
    Sequential,
)


def _make_model() -> tuple[Sequential, Conv2d, BatchNorm2d, Dropout, Linear]:
    np.random.seed(123)
    convolution = Conv2d(1, 2, kernel_size=3, padding=1)
    normalization = BatchNorm2d(2)
    dropout = Dropout(p=0.5)
    linear = Linear(2 * 4 * 4, 3)
    model = Sequential(
        convolution,
        normalization,
        ReLU(),
        dropout,
        Flatten(start_dim=1),
        linear,
    )
    return model, convolution, normalization, dropout, linear


def _input() -> Tensor:
    return Tensor(
        np.linspace(-1.0, 1.0, 4 * 4 * 4, dtype=np.float32).reshape(4, 1, 4, 4)
    )


def test_conv_batchnorm_dropout_train_eval_behavior() -> None:
    model, _, normalization, dropout, _ = _make_model()
    value = _input()

    model.eval()
    assert all(not module.training for module in model.modules())

    model.train()
    assert all(module.training for module in model.modules())
    initial_mean = normalization.running_mean.data.copy()
    initial_var = normalization.running_var.data.copy()

    manual_seed(111)
    train_output_first = model(value)
    np.testing.assert_equal(normalization.running_mean.data != initial_mean, [True, True])
    np.testing.assert_equal(normalization.running_var.data != initial_var, [True, True])

    manual_seed(222)
    train_output_second = model(value)
    assert not np.array_equal(train_output_first.data, train_output_second.data)

    trained_mean = normalization.running_mean.data.copy()
    trained_var = normalization.running_var.data.copy()
    model.eval()
    assert all(not module.training for module in model.modules())

    eval_output_first = model(value)
    eval_output_second = model(value)

    np.testing.assert_array_equal(eval_output_first.data, eval_output_second.data)
    np.testing.assert_array_equal(normalization.running_mean.data, trained_mean)
    np.testing.assert_array_equal(normalization.running_var.data, trained_var)
    assert dropout.training is False


def test_conv_batchnorm_dropout_backward_reaches_all_trainable_layers() -> None:
    model, convolution, normalization, _, linear = _make_model()
    value = _input().requires_grad_()
    model.train()
    manual_seed(333)

    model(value).sum().backward()

    assert value.grad is not None
    assert np.isfinite(value.grad.data).all()
    for parameter in (
        convolution.weight,
        convolution.bias,
        normalization.gamma,
        normalization.beta,
        linear.weight,
        linear.bias,
    ):
        assert parameter.grad is not None
        assert np.isfinite(parameter.grad.data).all()
