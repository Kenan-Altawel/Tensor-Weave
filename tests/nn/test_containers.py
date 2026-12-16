import pytest

from KenanMiniNN.nn import Module, Parameter
from KenanMiniNN.nn.modules.container import ModuleList, Sequential


class ParameterLayer(Module):
    def __init__(self, seed: float = 1.0) -> None:
        super().__init__()
        self.weight = Parameter([float(seed)])

    def forward(self, value):
        return value


class AddOne(Module):
    def forward(self, value):
        return value + 1


class Double(Module):
    def forward(self, value):
        return value * 2


def test_plain_list_hides_modules_and_parameters() -> None:
    class PlainContainer(Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = [ParameterLayer(1), ParameterLayer(2)]

        def forward(self, value):
            for layer in self.layers:
                value = layer(value)
            return value

    model = PlainContainer()
    assert list(model.parameters()) == []


def test_sequential_forward_and_parameter_registration() -> None:
    sequential = Sequential(AddOne(), Double())
    value = Parameter([2.0])

    result = sequential(value)

    assert result.item() == 6.0
    assert len(sequential) == 2
    assert list(sequential) == [sequential[0], sequential[1]]


def test_module_list_append_extend_insert_and_indexing() -> None:
    module_list = ModuleList([ParameterLayer(1), ParameterLayer(2)])

    module_list.append(ParameterLayer(3))
    module_list.extend([ParameterLayer(4), ParameterLayer(5)])
    module_list.insert(1, ParameterLayer(6))

    assert len(module_list) == 6
    assert isinstance(module_list[0], ParameterLayer)
    assert isinstance(module_list[-1], ParameterLayer)
    assert len(module_list[:2]) == 2
    assert len(list(module_list)) == 6
    assert len(list(module_list.parameters())) == 6


def test_nested_containers_keep_parameters_visible() -> None:
    nested = Sequential(
        ModuleList([ParameterLayer(1), ParameterLayer(2)]),
        Sequential(ParameterLayer(3)),
    )

    assert len(list(nested.parameters())) == 3
    assert len(list(nested.modules())) >= 3


def test_reassigning_container_elements_updates_registration() -> None:
    module_list = ModuleList([ParameterLayer(1)])
    module_list[0] = ParameterLayer(7)

    assert len(list(module_list.parameters())) == 1
    assert module_list[0].weight.item() == 7.0


def test_container_rejects_non_modules() -> None:
    with pytest.raises(TypeError, match="Module"):
        ModuleList([object()])

    with pytest.raises(TypeError, match="Module"):
        Sequential(AddOne(), 42)