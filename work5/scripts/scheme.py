"""Схема двухпроходной редукции вектора и двух способов редукции блока (рисунок 1 отчёта).

Запуск из корня проекта: python scripts/scheme.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from bench_data import IMAGES_DIR

ORANGE, GREEN, BLUE, GREY = "#fdd0a2", "#c7e9c0", "#c6dbef", "#f0f0f0"


def box(ax, x, y, w, h, text, color, size=9):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="black", linewidth=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                 linewidth=0.8, color="black"))


def main() -> None:
    fig, ax = plt.subplots(figsize=(11, 7.2))
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 72)
    ax.axis("off")

    # Вектор, разбитый на участки блоков.
    ax.text(1, 69, "Вектор in (n элементов), участки по chunk = ⌈n / G⌉", fontsize=10)
    for b, label in enumerate(["блок 0", "блок 1", "…", "блок G−1"]):
        box(ax, 1 + b * 27, 62, 26, 5, label, GREY)
    ax.text(1, 58.5, "Нить t блока складывает элементы участка t, t + 256, t + 512, … "
                     "(соседние нити — соседние адреса)", fontsize=9)

    # Левая колонка: kernel_vecred_nobr.
    ax.text(1, 53, "kernel_vecred_nobr: разделяемая память", fontsize=10, weight="bold")
    for i in range(6):
        box(ax, 1 + i * 6, 46, 6, 4, f"p{i}", ORANGE, 8)
    ax.text(38, 47.5, "… partial[255]", fontsize=8)
    rows = [("stride 128", 39), ("stride 64", 33), ("…", 27), ("stride 1", 21)]
    for text, y in rows:
        box(ax, 1, y, 36, 4, f"tid < stride: partial[tid] += partial[tid + stride]", ORANGE, 7)
        ax.text(38, y + 1.5, f"{text}; __syncthreads()", fontsize=8)
    arrow(ax, 19, 46, 19, 43)
    arrow(ax, 19, 39, 19, 37)
    arrow(ax, 19, 27, 19, 25)
    box(ax, 7, 13, 24, 4, "partial[0] → out[blockIdx.x]", ORANGE, 8)
    arrow(ax, 19, 21, 19, 17)
    ax.text(1, 8.5, "8 шагов, 9 барьеров, 2 обращения\nк разделяемой памяти на шаг", fontsize=8)

    # Правая колонка: kernel_vecred_br.
    ax.text(58, 53, "kernel_vecred_br: широковещание регистров", fontsize=10, weight="bold")
    for w in range(8):
        box(ax, 58 + w * 6.3, 46, 6, 4, f"warp{w}", GREEN, 7)
    box(ax, 58, 39, 50, 4, "warp_reduce: val += __shfl_down_sync(mask, val, 16, 8, 4, 2, 1)",
        GREEN, 8)
    arrow(ax, 83, 46, 83, 43)
    box(ax, 58, 32, 50, 4, "lane 0 каждого варпа: warp_sums[warp] = val;  __syncthreads()",
        BLUE, 8)
    arrow(ax, 83, 39, 83, 36)
    box(ax, 58, 25, 50, 4, "warp 0: val = warp_sums[lane] (lane < 8), warp_reduce(val)", GREEN, 8)
    arrow(ax, 83, 32, 83, 29)
    box(ax, 71, 13, 24, 4, "val нити 0 → out[blockIdx.x]", GREEN, 8)
    arrow(ax, 83, 25, 83, 17)
    ax.text(58, 8.5, "5 + 5 шагов в регистрах, 1 барьер, массив из 8 сумм варпов", fontsize=8)

    # Второй проход.
    box(ax, 30, 1, 50, 4.5, "второй проход: 1 блок сворачивает out[0..G) → out[0]", BLUE, 9)

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES_DIR / "vecred_scheme.png", dpi=200, bbox_inches="tight")
    print(f"Saved {IMAGES_DIR / 'vecred_scheme.png'}")


if __name__ == "__main__":
    main()
