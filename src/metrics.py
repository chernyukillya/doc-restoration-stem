import math
import numpy as np


def compute_mse(original: np.ndarray, processed: np.ndarray) -> float:
    if original.shape != processed.shape:
        raise ValueError("Розміри зображень для обчислення MSE мають збігатися.")
    diff = original.astype(np.float64) - processed.astype(np.float64)
    return float(np.mean(diff ** 2))


def compute_psnr(original: np.ndarray, processed: np.ndarray, max_val: float = 255.0) -> float:
    mse_val = compute_mse(original, processed)
    if mse_val == 0.0:
        return float("inf")
    return float(10.0 * math.log10((max_val ** 2) / mse_val))


def compute_ssim(original: np.ndarray, processed: np.ndarray, max_val: float = 255.0) -> float:
    if original.shape != processed.shape:
        raise ValueError("Розміри зображень для обчислення SSIM мають збігатися.")

    x = original.astype(np.float64)
    y = processed.astype(np.float64)

    mu_x = float(np.mean(x))
    mu_y = float(np.mean(y))
    var_x = float(np.var(x))
    var_y = float(np.var(y))
    cov_xy = float(np.mean((x - mu_x) * (y - mu_y)))

    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2

    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    return float(numerator / denominator)


def evaluate_metrics(original: np.ndarray, processed: np.ndarray) -> dict[str, float]:
    return {
        "mse": round(compute_mse(original, processed), 4),
        "psnr": round(compute_psnr(original, processed), 4),
        "ssim": round(compute_ssim(original, processed), 6),
    }