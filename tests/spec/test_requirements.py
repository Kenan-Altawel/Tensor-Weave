import gc
import weakref

import numpy as np

import KenanMiniNN
from KenanMiniNN.ops.arithmetic import Mul


def test_r3_tensor_contract() -> None:
    tensor = KenanMiniNN.Tensor([1.0], requires_grad=True)

    assert isinstance(tensor.data, np.ndarray)
    assert tensor.grad is None
    assert tensor.creator is None
    assert tensor.requires_grad is True
    assert not hasattr(KenanMiniNN.Tensor, "forward")


def test_r7_function_is_weightless_and_weakly_references_outputs() -> None:
    value = KenanMiniNN.Tensor([2.0], requires_grad=True)
    output = Mul()(value, value)
    creator = output.creator
    creator_ref = weakref.ref(creator)

    assert creator.inputs == (value, value)
    assert creator.outputs[0]() is output
    assert set(vars(creator)) == {"inputs", "outputs"}

    del output, creator
    gc.collect()

    assert creator_ref() is None
