"""График ускорения S(n) = T_nobr(n) / T_br(n) кёрнела с широковещанием.

Основной замер (одна пара событий на вызов) и пакетный замер (100 вызовов на пару событий).

Запуск из корня проекта: python scripts/speedup_chart.py [path/to/benchmark_results.json]
"""

import sys
from pathlib import Path

import plotly.graph_objects as go

from bench_data import (BATCHED_JSON, BR_BATCHED, BR_BYTE, BR_FLOAT, COLORS, DEFAULT_JSON,
                        NOBR_BATCHED, NOBR_BYTE, NOBR_FLOAT, SYMBOLS, load, log2_axis, save)

PAIRS = (
    (NOBR_FLOAT, BR_FLOAT, "float", COLORS[BR_FLOAT], SYMBOLS[BR_FLOAT], "solid"),
    (NOBR_BYTE, BR_BYTE, "uint8", COLORS[BR_BYTE], SYMBOLS[BR_BYTE], "solid"),
    (NOBR_BATCHED, BR_BATCHED, "float, пакет из 100 вызовов", "#e7298a", "x", "dot"),
)


def main() -> None:
    json_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_JSON
    series = load(json_path) | load(BATCHED_JSON)

    fig = go.Figure()
    for nobr, br, label, color, symbol, dash in PAIRS:
        t_nobr = dict(zip(series[nobr].sizes, series[nobr].median_s))
        t_br = dict(zip(series[br].sizes, series[br].median_s))
        sizes = sorted(t_nobr.keys() & t_br.keys())
        speedup = [t_nobr[n] / t_br[n] for n in sizes]

        fig.add_trace(go.Scatter(
            x=sizes, y=speedup, mode="lines+markers", name=label,
            line=dict(color=color, width=2, dash=dash),
            marker=dict(symbol=symbol, size=7),
        ))

        print(label)
        for n, s in zip(sizes, speedup):
            print(f"  n = {n:>10}: T_nobr = {t_nobr[n] * 1e6:9.2f} us, "
                  f"T_br = {t_br[n] * 1e6:9.2f} us, S = {s:6.3f}")

    fig.add_hline(y=1.0, line=dict(color="red", dash="dash"))  # граница S = 1

    fig.update_layout(
        title="Ускорение kernel_vecred_br относительно kernel_vecred_nobr",
        xaxis=log2_axis("Размер вектора n"),
        yaxis=dict(title="Ускорение S(n) = T_nobr / T_br, раз"),
        template="plotly_white", legend=dict(x=0.62, y=0.99),
    )
    save(fig, "speedup_chart")


if __name__ == "__main__":
    main()
