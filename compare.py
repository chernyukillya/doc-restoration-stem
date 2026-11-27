import csv
import os
import matplotlib.pyplot as plt
import numpy as np

from src.io_utils import load_grayscale_image


def make_visual_comparison(
    image_name: str,
    data_dir: str = "data",
    output_dir: str = "output",
) -> None:
    stem = os.path.splitext(image_name)[0]
    orig = load_grayscale_image(os.path.join(data_dir, image_name))
    p1 = load_grayscale_image(os.path.join(output_dir, "pipeline_1", f"{stem}_final.png"))
    p2 = load_grayscale_image(os.path.join(output_dir, "pipeline_2", f"{stem}_final.png"))
    diff = np.abs(p1.astype(np.int16) - p2.astype(np.int16)).astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    titles = [
        "Оригінал",
        "Пайплайн 1 (Медіан + CLAHE + Оцу)",
        "Пайплайн 2 (FFT + Морфологія + Саувола)",
        "Різниця (|P1 - P2|)",
    ]
    images = [orig, p1, p2, diff]

    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    save_dir = os.path.join(output_dir, "comparisons")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"compare_{stem}.png")
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Збережено колаж: {save_path}")


def plot_metrics_summary(output_dir: str = "output") -> None:
    csv_path = os.path.join(output_dir, "metrics_report.csv")
    stats: dict[str, dict[str, list[float]]] = {
        "pipeline_1": {"psnr": [], "ssim": [], "time": []},
        "pipeline_2": {"psnr": [], "ssim": [], "time": []},
    }

    with open(csv_path, "r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            p = row["pipeline"]
            psnr_val = float(row["pre_seg_psnr"])
            if np.isfinite(psnr_val):
                stats[p]["psnr"].append(psnr_val)
            stats[p]["ssim"].append(float(row["pre_seg_ssim"]))
            stats[p]["time"].append(float(row["elapsed_ms"]))

    pipelines = ["Пайплайн 1", "Пайплайн 2"]
    avg_psnr = [np.mean(stats["pipeline_1"]["psnr"]), np.mean(stats["pipeline_2"]["psnr"])]
    avg_ssim = [np.mean(stats["pipeline_1"]["ssim"]), np.mean(stats["pipeline_2"]["ssim"])]
    avg_time = [np.mean(stats["pipeline_1"]["time"]), np.mean(stats["pipeline_2"]["time"])]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    configs = [
        (avg_psnr, "Середній PSNR (dB)", "#4C72B0"),
        (avg_ssim, "Середній SSIM", "#55A868"),
        (avg_time, "Середній час (мс)", "#C44E52"),
    ]

    for ax, (values, title, color) in zip(axes, configs):
        bars = ax.bar(pipelines, values, color=color, width=0.5)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}", ha="center", va="bottom")

    plt.tight_layout()
    chart_path = os.path.join(output_dir, "metrics_comparison_chart.png")
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)
    print(f"Збережено графік метрик: {chart_path}")


if __name__ == "__main__":
    sample_files = sorted(os.listdir("data"))[:5]
    for fname in sample_files:
        make_visual_comparison(fname)
    plot_metrics_summary()