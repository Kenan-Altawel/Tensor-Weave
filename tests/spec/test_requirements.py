import numpy as np

import KenanMiniNN


def test_r3_tensor_contract() -> None:
    tensor = KenanMiniNN.Tensor([1.0], requires_grad=True)

    assert isinstance(tensor.data, np.ndarray)
    assert tensor.grad is None
    assert tensor.creator is None
    assert tensor.requires_grad is True
    assert not hasattr(KenanMiniNN.Tensor, "forward")
