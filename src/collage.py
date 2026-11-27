import os
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def save_comparison_collage(
    orig: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    save_path: str,
    title_prefix: str = "",
) -> str:
    diff = np.abs(p1.astype(np.int16) - p2.astype(np.int16)).astype(np.uint8)

    fig = Figure(figsize=(14, 4), dpi=120)
    FigureCanvasAgg(fig)

    if title_prefix:
        fig.suptitle(title_prefix, fontsize=11, fontweight="bold")

    titles = [
        "Оригінал",
        "Пайплайн 1 (Медіан + CLAHE + Оцу)",
        "Пайплайн 2 (FFT + Морфологія + Саувола)",
        "Різниця (|P1 - P2|)",
    ]
    images = [orig, p1, p2, diff]

    for idx, (img, title) in enumerate(zip(images, titles), start=1):
        ax = fig.add_subplot(1, 4, idx)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=120)
    return save_path


def save_metrics_chart(records: list[dict], save_path: str) -> str | None:
    stats: dict[str, dict[str, list[float]]] = {
        "pipeline_1": {"psnr": [], "ssim": [], "time": []},
        "pipeline_2": {"psnr": [], "ssim": [], "time": []},
    }

    for row in records:
        p = row["pipeline"]
        if p not in stats:
            continue
        psnr_val = float(row["pre_seg_psnr"])
        if np.isfinite(psnr_val):
            stats[p]["psnr"].append(psnr_val)
        stats[p]["ssim"].append(float(row["pre_seg_ssim"]))
        stats[p]["time"].append(float(row["elapsed_ms"]))

    if not stats["pipeline_1"]["time"] or not stats["pipeline_2"]["time"]:
        return None

    pipelines = ["Пайплайн 1", "Пайплайн 2"]
    avg_psnr = [
        float(np.mean(stats["pipeline_1"]["psnr"])) if stats["pipeline_1"]["psnr"] else 0.0,
        float(np.mean(stats["pipeline_2"]["psnr"])) if stats["pipeline_2"]["psnr"] else 0.0,
    ]
    avg_ssim = [
        float(np.mean(stats["pipeline_1"]["ssim"])),
        float(np.mean(stats["pipeline_2"]["ssim"])),
    ]
    avg_time = [
        float(np.mean(stats["pipeline_1"]["time"])),
        float(np.mean(stats["pipeline_2"]["time"])),
    ]

    fig = Figure(figsize=(12, 4), dpi=120)
    FigureCanvasAgg(fig)

    configs = [
        (avg_psnr, "Середній PSNR (dB)", "#4C72B0"),
        (avg_ssim, "Середній SSIM", "#55A868"),
        (avg_time, "Середній час (мс)", "#C44E52"),
    ]

    for idx, (values, title, color) in enumerate(configs, start=1):
        ax = fig.add_subplot(1, 3, idx)
        bars = ax.bar(pipelines, values, color=color, width=0.5)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=120)
    return save_path