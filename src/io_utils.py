import os
from PIL import Image, UnidentifiedImageError
import numpy as np

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp", ".npy")


def _normalize_array_to_uint8_gray(arr: np.ndarray, path: str) -> np.ndarray:
    arr = np.squeeze(arr)

    if arr.ndim == 3:
        if arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[2] >= 3:
            arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        else:
            arr = arr[..., 0]

    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Некоректна форма масиву {arr.shape} у файлі: {path}")

    arr = arr.astype(np.float64)
    if arr.max() <= 1.0 and arr.min() >= 0.0:
        arr = arr * 255.0

    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def load_grayscale_image(path: str) -> np.ndarray:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Файл не знайдено: {path}")
    if os.path.getsize(path) == 0:
        raise ValueError(f"Файл порожній: {path}")

    if path.lower().endswith(".npy"):
        try:
            arr = np.load(path, allow_pickle=False)
        except Exception as exc:
            raise ValueError(f"Пошкоджений .npy файл '{path}': {exc}") from exc
        return _normalize_array_to_uint8_gray(arr, path)

    try:
        with Image.open(path) as img:
            img.load()
            gray = img.convert("L")
            arr = np.asarray(gray, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Пошкоджений або непідтримуваний файл '{path}': {exc}") from exc

    if arr.size == 0 or arr.ndim != 2:
        raise ValueError(f"Некоректні розміри зображення: {path}")
    return arr


def save_grayscale_image(image: np.ndarray, path: str) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    clipped = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    Image.fromarray(clipped, mode="L").save(path)


def list_dataset_images(input_dir: str) -> list[str]:
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Папку вибірки не знайдено: {input_dir}")

    return [
        os.path.join(input_dir, name)
        for name in sorted(os.listdir(input_dir))
        if name.lower().endswith(SUPPORTED_EXTENSIONS)
    ]