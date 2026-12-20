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


def conv2d_forward_reference(
    input_array: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Slow reference implementation for Conv2d forward checks."""
    batch, in_channels, height, width = input_array.shape
    out_channels, weight_in_channels, kernel_height, kernel_width = weight.shape
    if in_channels != weight_in_channels:
        raise ValueError("input and weight channel counts do not match")

    stride_height, stride_width = stride
    pad_height, pad_width = padding
    output_height = (
        height + 2 * pad_height - kernel_height
    ) // stride_height + 1
    output_width = (
        width + 2 * pad_width - kernel_width
    ) // stride_width + 1

    padded = np.pad(
        input_array,
        (
            (0, 0),
            (0, 0),
            (pad_height, pad_height),
            (pad_width, pad_width),
        ),
    )
    output = np.zeros(
        (batch, out_channels, output_height, output_width),
        dtype=np.result_type(input_array.dtype, weight.dtype),
    )
    for n in range(batch):
        for out_channel in range(out_channels):
            for out_row in range(output_height):
                row = out_row * stride_height
                for out_column in range(output_width):
                    column = out_column * stride_width
                    patch = padded[
                        n,
                        :,
                        row:row + kernel_height,
                        column:column + kernel_width,
                    ]
                    output[n, out_channel, out_row, out_column] = np.sum(
                        patch * weight[out_channel]
                    )
            if bias is not None:
                output[n, out_channel] += bias[out_channel]
    return output