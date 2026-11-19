"""Головний скрипт запуску пайплайнів обробки та збереження метрик."""

import argparse
import csv
import json
import os
import numpy as np

from src.io_utils import list_dataset_images, load_grayscale_image, save_grayscale_image
from src.pipelines import run_pipeline_1, run_pipeline_2


def load_config(config_path: str) -> dict:
    """Завантажує JSON-конфігурацію проєкту."""
    with open(config_path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_reports(records: list[dict], output_dir: str) -> None:
    """Зберігає зведену таблицю метрик у форматах CSV та JSON."""
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "metrics_report.json")
    csv_path = os.path.join(output_dir, "metrics_report.csv")

    with open(json_path, "w", encoding="utf-8") as jfile:
        json.dump(records, jfile, ensure_ascii=False, indent=2)

    if not records:
        return

    fieldnames = list(records[0].keys())
    with open(csv_path, "w", encoding="utf-8", newline="") as cfile:
        writer = csv.DictWriter(cfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    """Парсить аргументи CLI, запускає вибрані пайплайни на вибірці та зберігає звіти."""
    parser = argparse.ArgumentParser(
        description="Реставрація та бінаризація текстових документів (STEM-проєкт)."
    )
    parser.add_argument("--config", default="config.json", help="Шлях до файлу конфігурації.")
    parser.add_argument(
        "--pipeline",
        choices=["1", "2", "all"],
        default="all",
        help="Який пайплайн запустити: 1, 2 або all.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    np.random.seed(int(config.get("seed", 42)))

    input_dir = config["input_dir"]
    output_dir = config["output_dir"]
    save_intermediate = bool(config.get("save_intermediate", True))

    image_paths = list_dataset_images(input_dir)
    if not image_paths:
        print(f"У папці '{input_dir}' не знайдено зображень.")
        return

    records: list[dict] = []

    for img_path in image_paths:
        filename = os.path.basename(img_path)
        stem = os.path.splitext(filename)[0]

        try:
            image = load_grayscale_image(img_path)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[Пропущено] {exc}")
            continue

        selected = ["1", "2"] if args.pipeline == "all" else [args.pipeline]

        for p_id in selected:
            p_dir = os.path.join(output_dir, f"pipeline_{p_id}")
            stage_dir = os.path.join(p_dir, "stages") if save_intermediate else None

            if p_id == "1":
                res = run_pipeline_1(image, config["pipeline_1"], save_dir=stage_dir, stem=stem)
            else:
                res = run_pipeline_2(image, config["pipeline_2"], save_dir=stage_dir, stem=stem)

            final_path = os.path.join(p_dir, f"{stem}_final.png")
            save_grayscale_image(res["result"], final_path)

            records.append(
                {
                    "image": filename,
                    "pipeline": res["pipeline"],
                    "elapsed_ms": res["elapsed_ms"],
                    "pre_seg_mse": res["stage2_metrics"]["mse"],
                    "pre_seg_psnr": res["stage2_metrics"]["psnr"],
                    "pre_seg_ssim": res["stage2_metrics"]["ssim"],
                    "final_mse": res["final_metrics"]["mse"],
                    "final_psnr": res["final_metrics"]["psnr"],
                    "final_ssim": res["final_metrics"]["ssim"],
                }
            )
            print(
                f"[{res['pipeline']}] {filename} | "
                f"PSNR(pre-seg)={res['stage2_metrics']['psnr']:.2f} dB | "
                f"SSIM(pre-seg)={res['stage2_metrics']['ssim']:.4f} | "
                f"Час={res['elapsed_ms']} мс"
            )

    save_reports(records, output_dir)
    print(f"\nГотово. Звіти збережено у папці '{output_dir}'.")


if __name__ == "__main__":
    main()