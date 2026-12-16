import gc
import weakref

import numpy as np
import pytest

from KenanMiniNN.nn import Module, Parameter
from KenanMiniNN.autograd.tensor import Tensor


class Identity(Module):
    def forward(self, value):
        return value


def test_parameter_inherits_tensor_and_requires_grad() -> None:
    parameter = Parameter([1.0, 2.0])

    assert parameter.requires_grad is True
    assert parameter.is_leaf is True
    assert parameter.data.dtype == np.dtype(np.float32)


def test_module_registers_nested_parameters_once_in_order() -> None:
    class Inner(Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = Parameter([1.0])

        def forward(self, value):
            return value

    class Outer(Module):
        def __init__(self) -> None:
            super().__init__()
            self.left = Inner()
            self.shared = Parameter([2.0])
            self.right = Inner()
            self.right.weight = self.left.weight

        def forward(self, value):
            return value

    model = Outer()
    names = [name for name, _ in model.named_parameters()]
    parameters = list(model.parameters())

    assert names == ["shared", "left.weight"]
    assert len(parameters) == 2
    assert len(list(model.parameters())) == 2


def test_shared_parameter_is_not_yielded_twice() -> None:
    class Shared(Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = Parameter([1.0])
            self.child = Identity()
            self.child.weight = self.weight

        def forward(self, value):
            return value

    model = Shared()
    assert [name for name, _ in model.named_parameters()] == ["weight"]
    assert len(list(model.parameters())) == 1


def test_module_reassignment_and_none_remove_registration() -> None:
    class Layer(Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = Parameter([1.0])

        def forward(self, value):
            return value

    layer = Layer()
    replacement = Parameter([2.0])
    layer.weight = replacement
    assert dict(layer.named_parameters())["weight"] is replacement

    layer.weight = None
    assert list(layer.parameters()) == []


def test_module_deletion_removes_parameter_and_module() -> None:
    class Container(Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = Parameter([1.0])
            self.child = Identity()

        def forward(self, value):
            return value

    container = Container()
    del container.weight
    del container.child

    assert list(container.parameters()) == []
    assert list(container.children()) == []


def test_train_eval_and_zero_grad_propagate() -> None:
    class Branch(Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = Parameter([1.0])

        def forward(self, value):
            return value

    class Root(Module):
        def __init__(self) -> None:
            super().__init__()
            self.left = Branch()
            self.right = Branch()

        def forward(self, value):
            return value

    model = Root()
    model.eval()
    assert model.training is False
    assert model.left.training is False
    assert model.right.training is False

    model.zero_grad()
    assert model.left.weight.grad is None
    model.left.weight.grad = Parameter([2.0])
    model.zero_grad(set_to_none=True)
    assert model.left.weight.grad is None

    model.train()
    assert model.training is True
    assert model.left.training is True


def test_register_buffer_and_state_dict() -> None:
    class Layer(Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = Parameter([1.0])
            self.register_buffer("running", Tensor([3.0]))

        def forward(self, value):
            return value

    layer = Layer()
    state = layer.state_dict()
    assert "weight" in state
    assert "running" in state
    np.testing.assert_array_equal(state["weight"].data, [1.0])

    target = Layer()
    target.load_state_dict(state)
    np.testing.assert_array_equal(target.weight.data, [1.0])
    np.testing.assert_array_equal(target.running.data, [3.0])


def test_module_requires_initialized_parent_and_collectability() -> None:
    class MissingInit(Module):
        def __init__(self) -> None:
            pass

        def forward(self, value):
            return value

    missing = MissingInit()
    with pytest.raises(RuntimeError, match=r"super\(\).__init__\(\)"):
        list(missing.parameters())

    class Layer(Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = Parameter([1.0])

        def forward(self, value):
            return value

    layer = Layer()
    parameter_ref = weakref.ref(layer.weight)
    del layer
    gc.collect()
    assert parameter_ref() is None