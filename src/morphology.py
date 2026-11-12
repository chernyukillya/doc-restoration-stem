import numpy as np

def _sliding_extremum(image: np.ndarray, kernel_size: int, mode: str) -> np.ndarray:
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Розмір структурного елемента має бути непарним числом >= 1.")
    if kernel_size == 1:
        return image.copy()

    pad = kernel_size // 2
    padded = np.pad(image, pad_width=pad, mode="edge")
    height, width = image.shape

    result = padded[0:height, 0:width].copy()
    op = np.minimum if mode == "min" else np.maximum

    for dy in range(kernel_size):
        for dx in range(kernel_size):
            result = op(result, padded[dy : dy + height, dx : dx + width])
    return result.astype(np.uint8)


def erode(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    return _sliding_extremum(image, kernel_size, mode="min")


def dilate(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    return _sliding_extremum(image, kernel_size, mode="max")


def morphological_opening(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    return dilate(erode(image, kernel_size), kernel_size)


def morphological_closing(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    return erode(dilate(image, kernel_size), kernel_size)