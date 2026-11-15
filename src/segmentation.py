import numpy as np

def otsu_threshold(image: np.ndarray) -> tuple[np.ndarray, int]:
    hist = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    total = float(image.size)
    if total == 0:
        return image.copy(), 0

    prob = hist / total
    levels = np.arange(256, dtype=np.float64)

    omega_0 = np.cumsum(prob)
    omega_1 = 1.0 - omega_0

    mu_cumsum = np.cumsum(prob * levels)
    mu_total = mu_cumsum[-1]

    with np.errstate(divide="ignore", invalid="ignore"):
        mu_0 = np.where(omega_0 > 0, mu_cumsum / omega_0, 0.0)
        mu_1 = np.where(omega_1 > 0, (mu_total - mu_cumsum) / omega_1, 0.0)

    between_var = omega_0 * omega_1 * ((mu_0 - mu_1) ** 2)
    best_threshold = int(np.argmax(between_var))

    binary = np.where(image > best_threshold, 255, 0).astype(np.uint8)
    return binary, best_threshold


def _integral_image(arr: np.ndarray) -> np.ndarray:
    integral = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
    integral[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)
    return integral


def sauvola_threshold(
    image: np.ndarray,
    window_size: int = 15,
    k: float = 0.2,
    r_val: float = 128.0,
) -> np.ndarray:
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("Розмір вікна Сауволи має бути непарним числом >= 3.")

    pad = window_size // 2
    padded = np.pad(image.astype(np.float64), pad_width=pad, mode="edge")

    int_img = _integral_image(padded)
    int_sq = _integral_image(padded ** 2)

    h, w = image.shape
    area = float(window_size * window_size)

    local_sum = (
        int_img[window_size : window_size + h, window_size : window_size + w]
        - int_img[0:h, window_size : window_size + w]
        - int_img[window_size : window_size + h, 0:w]
        + int_img[0:h, 0:w]
    )
    local_sq_sum = (
        int_sq[window_size : window_size + h, window_size : window_size + w]
        - int_sq[0:h, window_size : window_size + w]
        - int_sq[window_size : window_size + h, 0:w]
        + int_sq[0:h, 0:w]
    )

    mean = local_sum / area
    variance = np.maximum((local_sq_sum / area) - (mean ** 2), 0.0)
    std = np.sqrt(variance)

    thresholds = mean * (1.0 + k * ((std / r_val) - 1.0))
    return np.where(image > thresholds, 255, 0).astype(np.uint8)