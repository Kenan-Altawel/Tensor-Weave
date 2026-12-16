import numpy as np
import pytest

from KenanMiniNN.autograd.grad_mode import (
    enable_grad,
    is_grad_enabled,
    no_grad,
    set_grad_enabled,
)
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.ops.arithmetic import Add


def test_no_grad_disables_graph_recording() -> None:
    left = Tensor([1.0], requires_grad=True)
    right = Tensor([2.0], requires_grad=True)

    with no_grad():
        result = Add()(left, right)

    assert is_grad_enabled()
    assert result.requires_grad is False
    assert result.creator is None


def test_nested_no_grad_and_enable_grad_restore_state() -> None:
    previous = is_grad_enabled()
    try:
        with no_grad():
            assert not is_grad_enabled()
            with no_grad():
                assert not is_grad_enabled()
            assert not is_grad_enabled()

        assert is_grad_enabled()
        with enable_grad():
            assert is_grad_enabled()
    finally:
        set_grad_enabled(previous)


def test_no_grad_exception_restores_previous_state() -> None:
    previous = is_grad_enabled()
    try:
        with pytest.raises(ValueError, match="failure"):
            with no_grad():
                raise ValueError("failure")
        assert is_grad_enabled()
    finally:
        set_grad_enabled(previous)


def test_no_grad_decorator_restores_state() -> None:
    @no_grad()
    def calculate() -> Tensor:
        return Tensor([1.0], requires_grad=True) + Tensor([2.0])

    result = calculate()
    assert result.requires_grad is False
    assert result.creator is None


def test_backprop_enable_alias_and_public_exports() -> None:
    from KenanMiniNN import enable_grad, no_grad
    from KenanMiniNN.autograd import backprop_enable

    previous = is_grad_enabled()
    try:
        assert backprop_enable(False) is previous
        assert callable(enable_grad)
        assert callable(no_grad)
        assert not is_grad_enabled()
    finally:
        set_grad_enabled(previous)