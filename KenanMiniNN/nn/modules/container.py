from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import overload

from KenanMiniNN.nn.module import Module


class ModuleList(Module):
    """A list-like container that registers every child Module."""

    def __init__(self, modules: Iterable[Module] | None = None) -> None:
        super().__init__()
        if modules is not None:
            for index, module in enumerate(modules):
                self._add_module(index, module)

    def _validate(self, module: object) -> Module:
        if not isinstance(module, Module):
            raise TypeError("ModuleList and Sequential entries must be Module instances")
        return module

    def _add_module(self, index: int, module: Module) -> None:
        module = self._validate(module)
        setattr(self, str(index), module)

    def append(self, module: Module) -> "ModuleList":
        self._add_module(len(self), module)
        return self

    def extend(self, modules: Iterable[Module]) -> "ModuleList":
        for module in modules:
            self.append(module)
        return self

    def insert(self, index: int, module: Module) -> None:
        module = self._validate(module)
        if index < 0:
            index = max(len(self) + index, 0)
        index = min(index, len(self))

        modules = list(self)
        modules.insert(index, module)
        for name in list(self._modules):
            delattr(self, name)
        for new_index, child in enumerate(modules):
            self._add_module(new_index, child)

    def pop(self, index: int = -1) -> Module:
        if not len(self):
            raise IndexError("pop from empty ModuleList")
        index = index if index >= 0 else len(self) + index
        if index < 0 or index >= len(self):
            raise IndexError("ModuleList index out of range")

        modules = list(self)
        removed = modules.pop(index)
        for name in list(self._modules):
            delattr(self, name)
        for new_index, child in enumerate(modules):
            self._add_module(new_index, child)
        return removed

    @overload
    def __getitem__(self, index: int) -> Module: ...

    @overload
    def __getitem__(self, index: slice) -> list[Module]: ...

    def __getitem__(self, index: int | slice) -> Module | list[Module]:
        modules = list(self)
        if isinstance(index, slice):
            return modules[index]
        return modules[index]

    def __setitem__(self, index: int, module: Module) -> None:
        module = self._validate(module)
        modules = list(self)
        modules[index] = module
        for name in list(self._modules):
            delattr(self, name)
        for new_index, child in enumerate(modules):
            self._add_module(new_index, child)

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[Module]:
        for index in range(len(self)):
            yield getattr(self, str(index))

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            f"{type(self).__name__} does not implement forward"
        )


class Sequential(ModuleList):
    """Execute registered child Modules in insertion order."""

    def __init__(self, *modules: Module) -> None:
        super().__init__(modules)

    def forward(self, value):
        output = value
        for module in self:
            output = module(output)
        return output