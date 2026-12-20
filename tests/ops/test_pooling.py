import numpy as np

from KenanMiniNN.autograd.gradcheck import gradcheck
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.nn.modules.flatten import Flatten
from KenanMiniNN.nn.modules.pooling import AvgPool2d, MaxPool2d


def test_maxpool_forward_shape_and_first_equal_value() -> None:
    pool = MaxPool2d(kernel_size=2, stride=2)
    value = Tensor(
        [
            [
                [[1.0, 1.0, 3.0, 0.0],
                 [2.0, 0.0, 4.0, 5.0],
                 [0.0, 1.0, 2.0, 2.0],
                 [2.0, 3.0, 1.0, 0.0]],
            ]
        ],
        requires_grad=True,
    )

    output = pool(value)

    assert output.shape == (1, 1, 2, 2)
    np.testing.assert_array_equal(output.data, [[[[2.0, 5.0], [3.0, 2.0]]]])

    output.backward(Tensor(np.ones((1, 1, 2, 2))))
    assert value.grad is not None
    assert value.grad.shape == value.shape

    mask = value.grad.data
    assert mask[0, 0, 0, 0] == 0.0
    assert mask[0, 0, 0, 1] == 0.0
    assert mask[0, 0, 1, 0] == 1.0


def test_maxpool_overlap_accumulates_gradient() -> None:
    pool = MaxPool2d(kernel_size=3, stride=1)
    value = Tensor([[[[5.0, 4.0, 3.0], [2.0, 1.0, 0.0], [1.0, 0.0, 2.0]]]], requires_grad=True)

    output = pool(value)
    output.backward(Tensor(np.ones(output.shape)))

    assert value.grad is not None
    np.testing.assert_array_equal(
        value.grad.data,
        [[[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]],
    )


def test_maxpool_gradcheck() -> None:
    value = Tensor(
        np.array([[[[1.2, 0.7, 2.1], [0.4, 1.5, 0.8], [2.4, 0.3, 1.1]]]], dtype=np.float64),
        dtype=np.float64,
        requires_grad=True,
    )

    assert gradcheck(lambda x: MaxPool2d(2, 1)(x), [value])


def test_flatten_start_dim() -> None:
    value = Tensor(np.ones((2, 3, 4, 5)), requires_grad=True)

    flat = Flatten(start_dim=1)(value)

    assert flat.shape == (2, 60)
    flat.backward(Tensor(np.ones((2, 60))))
    assert value.grad is not None
    assert value.grad.shape == value.shape


def test_avgpool_forward_reference_and_padding() -> None:
    value = Tensor(
        np.arange(1, 17, dtype=np.float32).reshape(1, 1, 4, 4),
        requires_grad=True,
    )
    pool = AvgPool2d(kernel_size=2, stride=2, padding=1)

    output = pool(value)
    padded = np.pad(
        value.data,
        ((0, 0), (0, 0), (1, 1), (1, 1)),
    )
    reference = np.array(
        [
            [
                [
                    padded[
                        batch,
                        channel,
                        row * 2:row * 2 + 2,
                        column * 2:column * 2 + 2,
                    ].mean()
                    for column in range(3)
                ]
                for row in range(3)
            ]
            for batch in range(1)
            for channel in range(1)
        ],
        dtype=np.float32,
    ).reshape(output.shape)

    np.testing.assert_allclose(output.data, reference)


def test_avgpool_backward_distributes_gradient_and_padded_cells() -> None:
    value = Tensor(np.ones((1, 1, 2, 2)), requires_grad=True)
    pool = AvgPool2d(kernel_size=2, stride=1, padding=1)

    output = pool(value)
    output.backward(Tensor(np.ones(output.shape)))

    assert value.grad is not None
    np.testing.assert_allclose(
        value.grad.data,
        [[[[1.0, 1.0], [1.0, 1.0]]]],
        rtol=1e-5,
    )


def test_avgpool_gradcheck() -> None:
    value = Tensor(
        np.arange(16, dtype=np.float64).reshape(1, 1, 4, 4),
        dtype=np.float64,
        requires_grad=True,
    )

    assert gradcheck(
        lambda x: AvgPool2d(
            kernel_size=(2, 2),
            stride=(2, 2),
            padding=(1, 1),
        )(x),
        [value],
    )


def test_avgpool_tuple_kernel_and_stride_exports() -> None:
    from KenanMiniNN import AvgPool2d as RootAvgPool
    from KenanMiniNN.nn import AvgPool2d as NNAvgPool
    from KenanMiniNN.ops import AvgPool2d as OpsAvgPool

    assert RootAvgPool is NNAvgPool
    assert OpsAvgPool is not NNAvgPool