import numpy as np

from KenanMiniNN.autograd.gradcheck import gradcheck
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn import Module
from KenanMiniNN.nn.modules.activation import ReLU, Sigmoid, Softmax, Tanh
from KenanMiniNN.nn.modules.linear import Linear


def test_linear_forward_shape_parameters_and_bias() -> None:
    layer = Linear(3, 2)
    value = Tensor([[1.0, 2.0, 3.0]])

    result = layer(value)

    assert result.shape == (1, 2)
    assert layer.weight.shape == (2, 3)
    assert layer.bias is not None
    assert layer.bias.shape == (2,)
    assert len(list(layer.parameters())) == 2


def test_linear_without_bias() -> None:
    layer = Linear(2, 1, bias=False)
    assert layer.bias is None
    assert len(list(layer.parameters())) == 1


def test_linear_gradcheck() -> None:
    value = Tensor([[0.2, -0.3]], dtype=np.float64, requires_grad=True)
    weight = Tensor([[0.5, -0.1], [0.2, 0.4]], dtype=np.float64, requires_grad=True)
    bias = Tensor([0.1, -0.2], dtype=np.float64, requires_grad=True)

    assert gradcheck(
        lambda x, w, b: x @ w.transpose(1, 0) + b,
        [value, weight, bias],
    )


def test_activation_modules_and_stability() -> None:
    relu = ReLU()
    sigmoid = Sigmoid()
    tanh = Tanh()
    softmax = Softmax(dim=-1)

    assert relu(Tensor([-2.0, 0.0, 3.0])).data.tolist() == [0.0, 0.0, 3.0]

    sigmoid_result = sigmoid(Tensor([1000.0, -1000.0]))
    np.testing.assert_array_equal(sigmoid_result.data, [1.0, 0.0])
    assert np.all(np.isfinite(sigmoid_result.data))

    tanh_result = tanh(Tensor([0.0, 1.0]))
    np.testing.assert_allclose(tanh_result.data, [0.0, np.tanh(1.0)])

    logits = Tensor([[1000.0, 1001.0], [-1000.0, -999.0]])
    probabilities = softmax(logits)
    np.testing.assert_allclose(
        probabilities.sum(axis=-1).data,
        [1.0, 1.0],
    )
    assert np.all(np.isfinite(probabilities.data))


def test_relu_gradient_at_positive_negative_and_zero() -> None:
    value = Tensor([-1.0, 0.0, 1.0], dtype=np.float64, requires_grad=True)
    ReLU()(value).backward(Tensor([1.0, 1.0, 1.0], dtype=np.float64))

    np.testing.assert_array_equal(value.grad.data, [0.0, 0.0, 1.0])


def test_sequential_linear_relu_linear_builds_parameters() -> None:
    from KenanMiniNN.nn.modules.container import Sequential

    model = Sequential(
        Linear(2, 3),
        ReLU(),
        Linear(3, 1),
    )
    parameters = list(model.parameters())

    assert len(parameters) == 4
    assert isinstance(model, Module)


def test_linear_backward_accumulates_input_weight_and_bias_gradients() -> None:
    layer = Linear(2, 1)
    layer.weight.data[...] = [[2.0, 3.0]]
    layer.bias.data[...] = [0.5]
    value = Tensor([[4.0, 5.0]], dtype=np.float64, requires_grad=True)

    result = layer(value)
    result.backward(Tensor([[1.0]], dtype=np.float64))

    assert value.grad is not None
    assert layer.weight.grad is not None
    assert layer.bias is not None
    assert layer.bias.grad is not None
    np.testing.assert_array_equal(value.grad.data, [[2.0, 3.0]])