import math
import numpy as np
import pytest

from src.filters import fft2_manual, frequency_filter, ifft2_manual, median_filter
from src.histogram import clahe
from src.io_utils import load_grayscale_image
from src.metrics import compute_mse, compute_psnr, compute_ssim
from src.morphology import dilate, erode, morphological_closing, morphological_opening
from src.segmentation import otsu_threshold, sauvola_threshold


def test_median_filter_removes_impulse_noise():
    img = np.array(
        [
            [10, 10, 10],
            [10, 255, 10],
            [10, 10, 10],
        ],
        dtype=np.uint8,
    )
    filtered = median_filter(img, kernel_size=3)
    assert filtered[1, 1] == 10
    assert np.all(filtered == 10)


def test_fft2_inverse_roundtrip():
    img = np.array(
        [
            [0, 50, 100, 150],
            [20, 70, 120, 170],
            [40, 90, 140, 190],
            [60, 110, 160, 210],
        ],
        dtype=np.uint8,
    )
    restored = np.real(ifft2_manual(fft2_manual(img)))
    assert np.allclose(restored, img, atol=1e-6)


def test_frequency_filter_constant_image():
    img = np.full((5, 5), 120, dtype=np.uint8)
    out = frequency_filter(img, cutoff=2.0, mode="lowpass")
    assert np.allclose(out, 120, atol=1)


def test_clahe_preserves_shape_and_bounds():
    img = np.array(
        [
            [50, 52, 54, 56],
            [58, 60, 62, 64],
            [66, 68, 70, 72],
            [74, 76, 78, 80],
        ],
        dtype=np.uint8,
    )
    out = clahe(img, grid_size=(2, 2), clip_limit=2.0)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert out.max() > img.max()


def test_morphology_erode_dilate_and_closing():
    img = np.array(
        [
            [255, 255, 255],
            [255, 0, 255],
            [255, 255, 255],
        ],
        dtype=np.uint8,
    )
    assert dilate(img, kernel_size=3)[1, 1] == 255
    assert erode(img, kernel_size=3)[1, 1] == 0
    assert morphological_closing(img, kernel_size=3)[1, 1] == 255
    assert morphological_opening(img, kernel_size=3)[1, 1] == 0


def test_otsu_bimodal_matrix():
    img = np.array(
        [
            [20, 20, 200, 200],
            [20, 20, 200, 200],
            [20, 20, 200, 200],
            [20, 20, 200, 200],
        ],
        dtype=np.uint8,
    )
    binary, threshold = otsu_threshold(img)
    assert 20 <= threshold < 200
    assert np.all(binary[:, :2] == 0)
    assert np.all(binary[:, 2:] == 255)


def test_sauvola_separates_dark_center():
    img = np.full((5, 5), 220, dtype=np.uint8)
    img[2, 2] = 20
    binary = sauvola_threshold(img, window_size=3, k=0.2)
    assert binary[2, 2] == 0
    assert binary[0, 0] == 255


def test_metrics_exact_values():
    orig = np.array([[100, 100], [100, 100]], dtype=np.uint8)
    proc = np.array([[110, 110], [110, 110]], dtype=np.uint8)

    assert compute_mse(orig, orig) == 0.0
    assert math.isinf(compute_psnr(orig, orig))
    assert math.isclose(compute_ssim(orig, orig), 1.0, rel_tol=1e-9)

    assert math.isclose(compute_mse(orig, proc), 100.0, rel_tol=1e-9)
    expected_psnr = 10.0 * math.log10((255.0 ** 2) / 100.0)
    assert math.isclose(compute_psnr(orig, proc), expected_psnr, rel_tol=1e-9)


def test_corrupted_and_empty_file_handling(tmp_path):
    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError):
        load_grayscale_image(str(empty_file))

    broken_file = tmp_path / "broken.png"
    broken_file.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        load_grayscale_image(str(broken_file))