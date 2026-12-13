"""Эффективная пропускная способность B(n) = n * sizeof(atom) / T(n) и модель T = t0 + V / B.

Запуск из корня проекта: python scripts/bandwidth_chart.py [path/to/benchmark_results.json]
"""

import math
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from bench_data import (BR_BYTE, BR_FLOAT, COLORS, DEFAULT_JSON, LABELS, NOBR_BYTE, NOBR_FLOAT,
                        PEAK_BANDWIDTH, SYMBOLS, load, log2_axis, save)

ATOM_BYTES = {NOBR_FLOAT: 4, BR_FLOAT: 4, NOBR_BYTE: 1, BR_BYTE: 1}
FIT_BYTES = 2**26  # модель строится по векторам от 64 МиБ: в 32 раза больше кэша L2


def main() -> None:
    json_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_JSON
    series = load(json_path)

    fig = go.Figure()
    for family in (NOBR_FLOAT, BR_FLOAT, NOBR_BYTE, BR_BYTE):
        s = series[family]
        volume = [n * ATOM_BYTES[family] for n in s.sizes]
        fig.add_trace(go.Scatter(
            x=s.sizes, y=[v / t / 1e9 for v, t in zip(volume, s.median_s)],
            mode="lines+markers", name=LABELS[family],
            line=dict(color=COLORS[family], width=2),
            marker=dict(symbol=SYMBOLS[family], size=7),
        ))

        # T = t0 + V / B: МНК по большим векторам.
        pts = [(v, t) for v, t in zip(volume, s.median_s) if v >= FIT_BYTES]
        slope, t0 = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
        print(f"{family}: B = {1 / slope / 1e9:.1f} GB/s ({1 / slope / PEAK_BANDWIDTH:.0%} of peak), "
              f"t0 = {t0 * 1e6:.1f} us, B(max n) = {volume[-1] / s.median_s[-1] / 1e9:.1f} GB/s")

    fig.add_hline(y=PEAK_BANDWIDTH / 1e9, line=dict(color="red", dash="dash", width=1))
    fig.add_annotation(xref="paper", x=0.01, y=PEAK_BANDWIDTH / 1e9, yshift=10, showarrow=False,
                       xanchor="left", text=f"теоретический предел GDDR6: "
                                            f"{PEAK_BANDWIDTH / 1e9:.0f} ГБ/с")

    fig.update_layout(
        title="Эффективная пропускная способность суммирования",
        xaxis=log2_axis("Размер вектора n"),
        yaxis=dict(title="B(n) = V / T(n), ГБ/с", type="log", exponentformat="power",
                   range=[math.log10(1e-3), math.log10(400)]),
        template="plotly_white", legend=dict(x=0.01, y=0.85),
    )
    save(fig, "bandwidth_chart")


if __name__ == "__main__":
    main()
