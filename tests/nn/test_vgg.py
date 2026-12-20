import numpy as np
import pytest

from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.models import VGG, VGGBlock
from KenanMiniNN.nn import BatchNorm2d, Dropout


def test_vgg_output_shapes_for_max_and_average_pool_configs() -> None:
    max_model = VGG(
        config=[4, 4, "M"],
        in_channels=1,
        num_classes=3,
        input_size=(8, 8),
        dropout_p=0.0,
    )
    max_output = max_model(Tensor(np.ones((2, 1, 8, 8), dtype=np.float32)))
    assert max_output.shape == (2, 3)

    average_model = VGG(
        config=[4, "A"],
        in_channels=1,
        num_classes=2,
        input_size=(6, 8),
        batch_norm=False,
        dropout_p=0.0,
    )
    average_output = average_model(
        Tensor(np.ones((1, 1, 6, 8), dtype=np.float32))
    )
    assert average_output.shape == (1, 2)


def test_vgg_registers_nested_parameters_and_batchnorm_buffers() -> None:
    model = VGG(
        config=[4, "M"],
        in_channels=1,
        num_classes=2,
        input_size=8,
    )

    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())

    assert {
        "features.0.conv.weight",
        "features.0.norm.gamma",
        "features.0.norm.beta",
        "classifier.2.weight",
    } <= parameters.keys()
    assert {
        "features.0.norm.running_mean",
        "features.0.norm.running_var",
    } <= buffers.keys()
    assert not ({"features.0.norm.running_mean", "features.0.norm.running_var"} & parameters.keys())


def test_vgg_train_eval_propagates_to_nested_modules() -> None:
    model = VGG(
        config=[4, "M", 8, "A"],
        in_channels=1,
        num_classes=2,
        input_size=(8, 8),
    )
    modules = list(model.modules())

    assert any(isinstance(module, VGGBlock) for module in modules)
    assert any(isinstance(module, BatchNorm2d) for module in modules)
    assert any(isinstance(module, Dropout) for module in modules)

    model.train()
    assert all(module.training for module in modules)

    model.eval()
    assert all(not module.training for module in modules)


def test_vgg_rejects_pooling_config_that_collapses_spatial_size() -> None:
    with pytest.raises(ValueError, match="spatial"):
        VGG(
            config=[4, "M", "M"],
            in_channels=1,
            num_classes=2,
            input_size=2,
        )
