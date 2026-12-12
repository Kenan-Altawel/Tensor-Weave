from collections.abc import Callable
import numpy as np


def linear_forward(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None = None,
) -> np.ndarray:
    """المرور الأمامي لطبقة خطية: y = x @ w + b."""
    out = x @ w
    if b is not None:
        out = out + b
    return out


def tanh_forward(z: np.ndarray) -> np.ndarray:
    """المرور الأمامي لدالة التفعيل tanh."""
    return np.tanh(z)


def mse_loss(pred: np.ndarray, target: np.ndarray) -> float:
    """متوسط مربع الخطأ (Mean Squared Error) كقيمة قياسية."""
    diff = pred - target
    return float(np.mean(diff**2))


def linear_tanh_sum_grad_x(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None = None,
) -> np.ndarray:
    """
    المشتقة التحليلية لـ S = sum(tanh(x @ w + b)) بالنسبة إلى x.
    الأبعاد المتوقعة: x -> (batch, in_dim)، w -> (in_dim, out_dim).
    """
    z = linear_forward(x, w, b)
    y = tanh_forward(z)
    dS_dy = np.ones_like(y)
    dy_dz = 1.0 - y**2
    dS_dz = dS_dy * dy_dz
    return dS_dz @ w.T


def finite_difference_grad(
    scalar_fn: Callable[[np.ndarray], float],
    x: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    مشتقة عددية بالفروق المركزية لدالة ترجع قيمة قياسية واحدة (float).
    """
    x_work = np.array(x, dtype=np.float64, copy=True)
    grad = np.zeros_like(x_work, dtype=np.float64)
    it = np.nditer(x_work, flags=["multi_index"], op_flags=["readwrite"])

    while not it.finished:
        idx = it.multi_index
        orig = float(x_work[idx])

        x_work[idx] = orig + eps
        val_plus = scalar_fn(x_work)

        x_work[idx] = orig - eps
        val_minus = scalar_fn(x_work)

        grad[idx] = (val_plus - val_minus) / (2.0 * eps)
        x_work[idx] = orig
        it.iternext()

    return grad