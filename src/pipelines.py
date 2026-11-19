import os
import time
from typing import Any
import numpy as np

from src.filters import frequency_filter, median_filter
from src.histogram import clahe
from src.io_utils import save_grayscale_image
from src.metrics import evaluate_metrics
from src.morphology import morphological_closing, morphological_opening
from src.segmentation import otsu_threshold, sauvola_threshold

def run_pipeline_1(
    image: np.ndarray,
    params: dict[str, Any],
    save_dir: str | None = None,
    stem: str = "img",
) -> dict[str, Any]:
    start = time.perf_counter()

    stage1 = median_filter(image, kernel_size=int(params["median_kernel"]))
    grid = tuple(params["clahe_grid_size"])
    stage2 = clahe(stage1, grid_size=(int(grid[0]), int(grid[1])), clip_limit=float(params["clahe_clip_limit"]))
    stage3, threshold = otsu_threshold(stage2)

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    if save_dir:
        save_grayscale_image(stage1, os.path.join(save_dir, f"{stem}_p1_stage1_median.png"))
        save_grayscale_image(stage2, os.path.join(save_dir, f"{stem}_p1_stage2_clahe.png"))
        save_grayscale_image(stage3, os.path.join(save_dir, f"{stem}_p1_stage3_otsu.png"))

    metrics_enhanced = evaluate_metrics(image, stage2)
    metrics_final = evaluate_metrics(image, stage3)

    return {
        "pipeline": "pipeline_1",
        "result": stage3,
        "otsu_threshold": threshold,
        "elapsed_ms": elapsed_ms,
        "stage2_metrics": metrics_enhanced,
        "final_metrics": metrics_final,
    }


def run_pipeline_2(
    image: np.ndarray,
    params: dict[str, Any],
    save_dir: str | None = None,
    stem: str = "img",
) -> dict[str, Any]:
    start = time.perf_counter()

    stage1 = frequency_filter(
        image,
        cutoff=float(params["fft_cutoff"]),
        mode=str(params["fft_mode"]),
    )

    morph_op = str(params["morph_operation"]).lower()
    morph_k = int(params["morph_kernel"])
    if morph_op == "opening":
        stage2 = morphological_opening(stage1, kernel_size=morph_k)
    elif morph_op == "closing":
        stage2 = morphological_closing(stage1, kernel_size=morph_k)
    else:
        raise ValueError(f"Невідома морфологічна операція: {morph_op}")

    stage3 = sauvola_threshold(
        stage2,
        window_size=int(params["sauvola_window"]),
        k=float(params["sauvola_k"]),
    )

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    if save_dir:
        save_grayscale_image(stage1, os.path.join(save_dir, f"{stem}_p2_stage1_fft.png"))
        save_grayscale_image(stage2, os.path.join(save_dir, f"{stem}_p2_stage2_{morph_op}.png"))
        save_grayscale_image(stage3, os.path.join(save_dir, f"{stem}_p2_stage3_sauvola.png"))

    metrics_enhanced = evaluate_metrics(image, stage2)
    metrics_final = evaluate_metrics(image, stage3)

    return {
        "pipeline": "pipeline_2",
        "result": stage3,
        "elapsed_ms": elapsed_ms,
        "stage2_metrics": metrics_enhanced,
        "final_metrics": metrics_final,
    }