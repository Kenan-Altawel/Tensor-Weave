import numpy as np


def resolve_dtype(
    data: object,
    dtype: np.dtype | type | str | None = None,
) -> np.dtype:
    """Resolve the default or explicitly requested NumPy dtype."""
    if dtype is not None:
        return np.dtype(dtype)

    source_dtype = np.asarray(data).dtype
    if source_dtype.kind == "f":
        return np.dtype(np.float32)
    if source_dtype.kind in "iu":
        return np.dtype(np.int64)
    return source_dtype
