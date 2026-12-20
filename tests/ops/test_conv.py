import numpy as np

from KenanMiniNN.autograd.gradcheck import gradcheck
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn.modules.conv import Conv2d


def test_conv2d_forward_shape() -> None:
    conv = Conv2d(1, 2, kernel_size=3, padding=1)
    conv.weight.data[...] = np.arange(18, dtype=np.float32).reshape(2, 1, 3, 3)
    conv.bias.data[...] = [1.0, 2.0]

    output = conv(Tensor(np.ones((1, 1, 4, 4))))

    assert output.shape == (1, 2, 4, 4)
    assert conv.weight.shape == (2, 1, 3, 3)
    assert conv.bias is not None


def test_conv2d_stride_padding_output_shape() -> None:
    conv = Conv2d(
        3,
        2,
        kernel_size=(3, 2),
        stride=(2, 1),
        padding=(1, 0),
    )
    output = conv(Tensor(np.ones((2, 3, 8, 7))))

    assert output.shape == (2, 2, 4, 6)


def test_conv2d_gradcheck() -> None:
    input_tensor = Tensor(
        np.arange(16, dtype=np.float64).reshape(1, 1, 4, 4),
        dtype=np.float64,
        requires_grad=True,
    )
    weight = Tensor(
        np.arange(9, dtype=np.float64).reshape(1, 1, 3, 3),
        dtype=np.float64,
        requires_grad=True,
    )
    bias = Tensor([0.25], dtype=np.float64, requires_grad=True)

    def function(x, w, b):
        from KenanMiniNN.ops.conv import Conv2d as ConvFunction
        return ConvFunction(stride=(1, 1), padding=(1, 1))(x, w, b)

    assert gradcheck(function, [input_tensor, weight, bias])


def test_conv2d_parameter_grads() -> None:
    conv = Conv2d(1, 1, kernel_size=2)
    conv.weight.data[...] = 1.0
    conv.bias.data[...] = 0.5
    input_tensor = Tensor(
        np.arange(9, dtype=np.float32).reshape(1, 1, 3, 3),
        requires_grad=True,
    )

    conv(input_tensor).sum().backward()

    assert input_tensor.grad is not None
    assert conv.weight.grad is not None
    assert conv.bias is not None
    assert conv.bias.grad is not None
    assert conv.weight.grad.shape == conv.weight.shape
    assert conv.bias.grad.shape == conv.bias.shape


def test_conv2d_matches_reference_and_no_bias() -> None:
    from tests.reference import conv2d_forward_reference

    input_array = np.arange(48, dtype=np.float32).reshape(1, 3, 4, 4)
    weight = np.arange(54, dtype=np.float32).reshape(2, 3, 3, 3)
    conv = Conv2d(
        3,
        2,
        kernel_size=(3, 3),
        stride=(2, 1),
        padding=(1, 1),
        bias=False,
    )
    conv.weight.data[...] = weight

    fast = conv(Tensor(input_array)).data
    reference = conv2d_forward_reference(
        input_array,
        weight,
        stride=(2, 1),
        padding=(1, 1),
    )

    np.testing.assert_allclose(fast, reference)