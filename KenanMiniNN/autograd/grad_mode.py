from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar


_grad_enabled = True
_P = ParamSpec("_P")
_R = TypeVar("_R")


class _GradMode:
    """Context manager that sets and restores the central grad-tracking flag."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self._previous: bool | None = None

    def __enter__(self) -> None:
        self._previous = set_grad_enabled(self.enabled)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: object | None,
    ) -> bool:
        if self._previous is not None:
            set_grad_enabled(self._previous)
        self._previous = None
        return False

    def __call__(self, function: Callable[_P, _R]) -> Callable[_P, _R]:
        @wraps(function)
        def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            with self:
                return function(*args, **kwargs)

        return wrapped


def no_grad() -> _GradMode:
    """Disable gradient tracking inside a context or for a decorated function."""
    return _GradMode(False)


def enable_grad() -> _GradMode:
    """Enable gradient tracking inside a context or for a decorated function."""
    return _GradMode(True)


def set_grad_enabled(enabled: bool) -> bool:
    """Set gradient tracking and return its previous state."""
    global _grad_enabled
    previous = _grad_enabled
    _grad_enabled = enabled
    return previous


def is_grad_enabled() -> bool:
    """Return whether operations should record autograd history."""
    return _grad_enabled


def grad_mode(enabled: bool) -> _GradMode:
    """Return a context manager for a requested grad-tracking state."""
    return _GradMode(enabled)


# Short compatibility alias used by the project plan.
backprop_enable = set_grad_enabled