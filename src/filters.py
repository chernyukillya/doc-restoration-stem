import numpy as np


def median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Розмір ядра медіанного фільтра має бути непарним числом >= 1.")
    if kernel_size == 1:
        return image.copy()

    pad = kernel_size // 2
    padded = np.pad(image, pad_width=pad, mode="edge")
    height, width = image.shape

    neighbors = []
    for dy in range(kernel_size):
        for dx in range(kernel_size):
            neighbors.append(padded[dy : dy + height, dx : dx + width])

    stacked = np.stack(neighbors, axis=0)
    return np.median(stacked, axis=0).astype(np.uint8)


def _next_power_of_two(value: int) -> int:
    return 1 if value <= 1 else 1 << (value - 1).bit_length()


def _fft_1d(signal: np.ndarray) -> np.ndarray:
    n = signal.shape[-1]
    if n <= 1:
        return signal.astype(np.complex128)
    even = _fft_1d(signal[..., 0::2])
    odd = _fft_1d(signal[..., 1::2])
    angles = -2j * np.pi * np.arange(n // 2) / n
    twiddle = np.exp(angles) * odd
    return np.concatenate([even + twiddle, even - twiddle], axis=-1)


def _ifft_1d(spectrum: np.ndarray) -> np.ndarray:
    n = spectrum.shape[-1]
    return np.conj(_fft_1d(np.conj(spectrum))) / n


def fft2_manual(image: np.ndarray) -> np.ndarray:
    rows_fft = _fft_1d(image.astype(np.complex128))
    return _fft_1d(rows_fft.T).T


def ifft2_manual(spectrum: np.ndarray) -> np.ndarray:
    rows_ifft = _ifft_1d(spectrum)
    return _ifft_1d(rows_ifft.T).T


def _fftshift_2d(matrix: np.ndarray) -> np.ndarray:
    h, w = matrix.shape
    return np.roll(np.roll(matrix, h // 2, axis=0), w // 2, axis=1)


def _ifftshift_2d(matrix: np.ndarray) -> np.ndarray:
    h, w = matrix.shape
    return np.roll(np.roll(matrix, -(h // 2), axis=0), -(w // 2), axis=1)


def frequency_filter(
    image: np.ndarray,
    cutoff: float = 35.0,
    mode: str = "lowpass",
) -> np.ndarray:
    if cutoff <= 0:
        raise ValueError("Частота зрізу cutoff має бути > 0.")

    orig_h, orig_w = image.shape
    pad_h = _next_power_of_two(orig_h)
    pad_w = _next_power_of_two(orig_w)

    padded = np.pad(
        image.astype(np.float64),
        ((0, pad_h - orig_h), (0, pad_w - orig_w)),
        mode="edge",
    )

    spectrum = _fftshift_2d(fft2_manual(padded))

    u = np.arange(pad_h) - pad_h / 2.0
    v = np.arange(pad_w) - pad_w / 2.0
    vv, uu = np.meshgrid(v, u)
    dist_sq = uu ** 2 + vv ** 2

    lowpass_mask = np.exp(-dist_sq / (2.0 * (cutoff ** 2)))

    if mode == "lowpass":
        filtered_spec = spectrum * lowpass_mask
        restored = np.real(ifft2_manual(_ifftshift_2d(filtered_spec)))[:orig_h, :orig_w]
    elif mode == "illumination":
        bg_spec = spectrum * lowpass_mask
        background = np.real(ifft2_manual(_ifftshift_2d(bg_spec)))[:orig_h, :orig_w]
        mean_bg = float(np.mean(background))
        restored = image.astype(np.float64) - background + mean_bg
    else:
        raise ValueError("Невідомий режим частотної фільтрації. Використовуйте 'lowpass' або 'illumination'.")

    return np.clip(np.rint(restored), 0, 255).astype(np.uint8)