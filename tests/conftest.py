import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """مولّد أرقام عشوائية ببذرة ثابتة لضمان تكرارية الاختبارات."""
    return np.random.default_rng(42)


@pytest.fixture
def sample_batch(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """دفعة بيانات صغيرة بدقة float64 لاختبارات NumPy الأساسية."""
    x = rng.normal(size=(4, 3)).astype(np.float64)
    w = rng.normal(size=(3, 2)).astype(np.float64)
    b = rng.normal(size=(2,)).astype(np.float64)
    return x, w, b