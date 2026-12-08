import numpy as np

_generator = np.random.default_rng()


def manual_seed(seed: int) -> None:
    """Reset the package random generator to a reproducible seed."""
    global _generator
    _generator = np.random.default_rng(seed)


def _get_rng() -> np.random.Generator:
    return _generator
