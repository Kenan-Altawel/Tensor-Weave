_grad_enabled = True


def is_grad_enabled() -> bool:
    """Return whether operations should record autograd history."""
    return _grad_enabled


def set_grad_enabled(enabled: bool) -> bool:
    """Set gradient tracking and return its previous state."""
    global _grad_enabled
    previous = _grad_enabled
    _grad_enabled = enabled
    return previous