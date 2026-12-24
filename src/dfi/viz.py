"""README용 정적 그림 스타일 (한글 폰트, 색상 팔레트)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# 검증된 범주형 팔레트(순서 고정). 같은 대상은 모든 그림에서 같은 색을 쓴다.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

CLASS_COLOR = {"smooth": SERIES[0], "erratic": SERIES[1], "intermittent": SERIES[2], "lumpy": SERIES[3]}
CAT_COLOR = {"FOODS": SERIES[0], "HOUSEHOLD": SERIES[1], "HOBBIES": SERIES[2]}


def setup():
    for f in font_manager.findSystemFonts():
        if "NotoSansCJK" in f and "Regular" in f:
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({
        "font.family": ["Noto Sans CJK KR", "Noto Sans CJK JP", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def note(ax, text):
    ax.text(0, -0.18, text, transform=ax.transAxes, fontsize=8.5, color=INK2, va="top")
