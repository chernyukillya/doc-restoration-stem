import os
import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from main import load_config, save_reports
from src.collage import save_comparison_collage, save_metrics_chart
from src.io_utils import list_dataset_images, load_grayscale_image, save_grayscale_image
from src.pipelines import run_pipeline_1, run_pipeline_2

RESAMPLE_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


def _array_to_photo(arr: np.ndarray, max_size: tuple[int, int]) -> ImageTk.PhotoImage:
    clipped = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(clipped, mode="L")
    pil_img.thumbnail(max_size, RESAMPLE_LANCZOS)
    return ImageTk.PhotoImage(pil_img)


def _file_to_photo(path: str, max_size: tuple[int, int]) -> ImageTk.PhotoImage:
    with Image.open(path) as img:
        img_copy = img.convert("RGB")
    img_copy.thumbnail(max_size, RESAMPLE_LANCZOS)
    return ImageTk.PhotoImage(img_copy)


class RestorationGUI:
    def __init__(self, root: tk.Tk, config_path: str = "config.json") -> None:
        self.root = root
        self.root.title("Реставрація та бінаризація документів (STEM-проєкт)")
        self.root.geometry("1160x760")
        self.root.minsize(960, 660)

        self.config_path = config_path
        self.config = load_config(config_path)

        self.event_queue: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.worker_thread: threading.Thread | None = None

        self.collage_paths: list[str] = []
        self.chart_path: str | None = None
        self.current_collage_idx: int = 0
        self.showing_chart: bool = False

        self._live_photos: dict[str, ImageTk.PhotoImage] = {}
        self._gallery_photo: ImageTk.PhotoImage | None = None

        self._build_ui()
        self.root.after(50, self._poll_queue)

    def _build_ui(self) -> None:
        top_frame = ttk.Frame(self.root, padding=10)
        top_frame.pack(fill="x")

        self.start_btn = ttk.Button(
            top_frame, text="▶ Запустити обробку", command=self.start_processing
        )
        self.start_btn.pack(side="left", padx=(0, 8))

        self.stop_btn = ttk.Button(
            top_frame, text="⏹ Зупинити", command=self.stop_processing, state="disabled"
        )
        self.stop_btn.pack(side="left", padx=(0, 16))

        self.progress = ttk.Progressbar(top_frame, mode="determinate", length=280)
        self.progress.pack(side="left", padx=(0, 12))

        self.status_var = tk.StringVar(
            value=f"Готово до запуску. Папка вибірки: {self.config['input_dir']}"
        )
        ttk.Label(top_frame, textvariable=self.status_var).pack(side="left", fill="x", expand=True)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.live_tab = ttk.Frame(self.notebook, padding=10)
        self.gallery_tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.live_tab, text="1. Обробка в реальному часі")
        self.notebook.add(self.gallery_tab, text="2. Колажі порівняння та графік")

        self._build_live_tab()
        self._build_gallery_tab()

    def _build_live_tab(self) -> None:
        self.live_info_var = tk.StringVar(value="Натисніть «Запустити обробку», щоб почати.")
        ttk.Label(
            self.live_tab, textvariable=self.live_info_var, font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", pady=(0, 8))

        grid_frame = ttk.Frame(self.live_tab)
        grid_frame.pack(fill="both", expand=True)
        for r in range(2):
            grid_frame.rowconfigure(r, weight=1)
        for c in range(2):
            grid_frame.columnconfigure(c, weight=1)

        panels = [
            ("orig", "Оригінал", 0, 0),
            ("p1", "Пайплайн 1 (Медіан + CLAHE + Оцу)", 0, 1),
            ("p2", "Пайплайн 2 (FFT + Морфологія + Саувола)", 1, 0),
            ("diff", "Різниця (|P1 - P2|)", 1, 1),
        ]
        self.live_labels: dict[str, ttk.Label] = {}
        self.live_titles: dict[str, ttk.LabelFrame] = {}

        for key, title, row, col in panels:
            frame = ttk.LabelFrame(grid_frame, text=title, padding=6)
            frame.grid(row=row, column=col, sticky="nsew", padx=5, pady=5)
            lbl = ttk.Label(frame, text="Очікування...", anchor="center")
            lbl.pack(fill="both", expand=True)
            self.live_titles[key] = frame
            self.live_labels[key] = lbl

    def _build_gallery_tab(self) -> None:
        nav_frame = ttk.Frame(self.gallery_tab)
        nav_frame.pack(fill="x", pady=(0, 8))

        self.prev_btn = ttk.Button(
            nav_frame, text="◀ Попередній", command=self.show_prev_collage, state="disabled"
        )
        self.prev_btn.pack(side="left", padx=(0, 6))

        self.next_btn = ttk.Button(
            nav_frame, text="Наступний ▶", command=self.show_next_collage, state="disabled"
        )
        self.next_btn.pack(side="left", padx=(0, 14))

        self.chart_btn = ttk.Button(
            nav_frame,
            text="Показати графік метрик",
            command=self.toggle_chart_view,
            state="disabled",
        )
        self.chart_btn.pack(side="left", padx=(0, 14))

        self.gallery_counter_var = tk.StringVar(value="Колажі з'являться після завершення обробки.")
        ttk.Label(nav_frame, textvariable=self.gallery_counter_var, font=("Segoe UI", 10)).pack(
            side="left"
        )

        self.gallery_canvas_lbl = ttk.Label(
            self.gallery_tab,
            text="Після завершення обробки тут відобразяться колажі порівняння.",
            anchor="center",
        )
        self.gallery_canvas_lbl.pack(fill="both", expand=True)

    def start_processing(self) -> None:
        self.config = load_config(self.config_path)
        input_dir = self.config["input_dir"]

        try:
            image_paths = list_dataset_images(input_dir)
        except FileNotFoundError as exc:
            messagebox.showerror("Помилка", str(exc))
            return

        if not image_paths:
            messagebox.showwarning("Порожня папка", f"У папці '{input_dir}' не знайдено зображень.")
            return

        self.stop_event.clear()
        self.collage_paths.clear()
        self.chart_path = None
        self.current_collage_idx = 0
        self.showing_chart = False

        self.progress["maximum"] = len(image_paths)
        self.progress["value"] = 0
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.prev_btn.config(state="disabled")
        self.next_btn.config(state="disabled")
        self.chart_btn.config(state="disabled")
        self.notebook.select(self.live_tab)

        self.worker_thread = threading.Thread(
            target=self._worker_loop, args=(image_paths,), daemon=True
        )
        self.worker_thread.start()

    def stop_processing(self) -> None:
        self.stop_event.set()
        self.status_var.set("Зупинка після завершення поточного зображення...")
        self.stop_btn.config(state="disabled")

    def _worker_loop(self, image_paths: list[str]) -> None:
        np.random.seed(int(self.config.get("seed", 42)))
        output_dir = self.config["output_dir"]
        save_intermediate = bool(self.config.get("save_intermediate", True))
        comparisons_dir = os.path.join(output_dir, "comparisons")

        records: list[dict] = []
        created_collages: list[str] = []
        total = len(image_paths)

        for idx, img_path in enumerate(image_paths, start=1):
            if self.stop_event.is_set():
                break

            filename = os.path.basename(img_path)
            stem = os.path.splitext(filename)[0]

            try:
                image = load_grayscale_image(img_path)
            except (FileNotFoundError, ValueError) as exc:
                self.event_queue.put(("status", f"[Пропущено] {exc}", idx))
                continue

            self.event_queue.put(("orig", filename, idx, total, image))

            p1_dir = os.path.join(output_dir, "pipeline_1")
            p2_dir = os.path.join(output_dir, "pipeline_2")
            stage1_dir = os.path.join(p1_dir, "stages") if save_intermediate else None
            stage2_dir = os.path.join(p2_dir, "stages") if save_intermediate else None

            res1 = run_pipeline_1(image, self.config["pipeline_1"], save_dir=stage1_dir, stem=stem)
            save_grayscale_image(res1["result"], os.path.join(p1_dir, f"{stem}_final.png"))

            res2 = run_pipeline_2(image, self.config["pipeline_2"], save_dir=stage2_dir, stem=stem)
            save_grayscale_image(res2["result"], os.path.join(p2_dir, f"{stem}_final.png"))

            for res in (res1, res2):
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

            collage_path = os.path.join(comparisons_dir, f"compare_{stem}.png")
            save_comparison_collage(
                image,
                res1["result"],
                res2["result"],
                collage_path,
                title_prefix=f"Файл: {filename}",
            )
            created_collages.append(collage_path)

            diff = np.abs(res1["result"].astype(np.int16) - res2["result"].astype(np.int16)).astype(
                np.uint8
            )
            self.event_queue.put(("step_done", filename, idx, total, image, res1, res2, diff))

        save_reports(records, output_dir)
        chart_path = save_metrics_chart(
            records, os.path.join(output_dir, "metrics_comparison_chart.png")
        )
        self.event_queue.put(("finished", created_collages, chart_path, self.stop_event.is_set()))

    def _poll_queue(self) -> None:
        try:
            while True:
                event = self.event_queue.get_nowait()
                kind = event[0]

                if kind == "status":
                    _, msg, idx = event
                    self.status_var.set(msg)
                    self.progress["value"] = idx

                elif kind == "orig":
                    _, filename, idx, total, orig = event
                    self.status_var.set(f"Обробка {idx}/{total}: {filename}...")
                    self.live_info_var.set(f"Поточний файл ({idx}/{total}): {filename}")
                    self._update_live_panel("orig", orig)

                elif kind == "step_done":
                    _, filename, idx, total, orig, res1, res2, diff = event
                    self.progress["value"] = idx
                    self._update_live_panel("orig", orig)
                    self._update_live_panel("p1", res1["result"])
                    self._update_live_panel("p2", res2["result"])
                    self._update_live_panel("diff", diff)

                    self.live_titles["p1"].config(
                        text=(
                            f"Пайплайн 1 | PSNR={res1['stage2_metrics']['psnr']:.2f} dB, "
                            f"SSIM={res1['stage2_metrics']['ssim']:.3f} ({res1['elapsed_ms']} мс)"
                        )
                    )
                    self.live_titles["p2"].config(
                        text=(
                            f"Пайплайн 2 | PSNR={res2['stage2_metrics']['psnr']:.2f} dB, "
                            f"SSIM={res2['stage2_metrics']['ssim']:.3f} ({res2['elapsed_ms']} мс)"
                        )
                    )

                elif kind == "finished":
                    _, collages, chart_path, was_stopped = event
                    self.collage_paths = collages
                    self.chart_path = chart_path
                    self.start_btn.config(state="normal")
                    self.stop_btn.config(state="disabled")

                    state_text = "Зупинено користувачем." if was_stopped else "Обробку завершено!"
                    self.status_var.set(f"{state_text} Створено колажів: {len(collages)}")

                    if collages:
                        self.current_collage_idx = 0
                        self.showing_chart = False
                        self.prev_btn.config(state="normal")
                        self.next_btn.config(state="normal")
                        if chart_path:
                            self.chart_btn.config(state="normal")
                        self._render_current_gallery_item()
                        self.notebook.select(self.gallery_tab)
        except queue.Empty:
            pass

        self.root.after(50, self._poll_queue)

    def _update_live_panel(self, key: str, arr: np.ndarray) -> None:
        photo = _array_to_photo(arr, max_size=(480, 260))
        self._live_photos[key] = photo
        self.live_labels[key].config(image=photo, text="")

    def _render_current_gallery_item(self) -> None:
        if self.showing_chart and self.chart_path:
            self._gallery_photo = _file_to_photo(self.chart_path, max_size=(1080, 560))
            self.gallery_canvas_lbl.config(image=self._gallery_photo, text="")
            self.gallery_counter_var.set("Підсумковий графік метрик (PSNR, SSIM, час)")
            self.chart_btn.config(text="Повернутися до колажів")
            return

        if not self.collage_paths:
            return

        path = self.collage_paths[self.current_collage_idx]
        self._gallery_photo = _file_to_photo(path, max_size=(1080, 560))
        self.gallery_canvas_lbl.config(image=self._gallery_photo, text="")
        name = os.path.basename(path)
        self.gallery_counter_var.set(
            f"Колаж {self.current_collage_idx + 1} із {len(self.collage_paths)} — {name}"
        )
        self.chart_btn.config(text="Показати графік метрик")

    def show_prev_collage(self) -> None:
        if not self.collage_paths:
            return
        self.showing_chart = False
        self.current_collage_idx = (self.current_collage_idx - 1) % len(self.collage_paths)
        self._render_current_gallery_item()

    def show_next_collage(self) -> None:
        if not self.collage_paths:
            return
        self.showing_chart = False
        self.current_collage_idx = (self.current_collage_idx + 1) % len(self.collage_paths)
        self._render_current_gallery_item()

    def toggle_chart_view(self) -> None:
        if not self.chart_path:
            return
        self.showing_chart = not self.showing_chart
        self._render_current_gallery_item()


def main() -> None:
    root = tk.Tk()
    RestorationGUI(root, config_path="config.json")
    root.mainloop()


if __name__ == "__main__":
    main()