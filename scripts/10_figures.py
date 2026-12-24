"""README용 그림: 단계별 성능, 재고 곡선, 수요 요인, 예측 예시."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfi.backtest import load_fc  # noqa: E402
from dfi.data import FOLDS, ROOT, fold_slices, load_ca  # noqa: E402
from dfi import viz  # noqa: E402
from dfi.labels import EVENT_KO  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402

TAB = ROOT / "results/tables"
FIG = ROOT / "results/figures"
INV_ORDER = [("sNaive", viz.SERIES[1]), ("WeekdayMean4", viz.SERIES[3]), ("ETS", viz.SERIES[4]),
             ("StatPattern", viz.SERIES[2]), ("LightGBM", viz.SERIES[0]),
             ("LightGBM_drop_short", viz.SERIES[5])]


def fig_ladder():
    lad = pd.read_csv(TAB / "model_ladder.csv")
    win = pd.read_csv(TAB / "vs_m5_top.csv").iloc[0]["WRMSSE"]
    lad = lad[lad.key != "Naive"]  # 너무 커서 축을 망가뜨리므로 표에만 둔다
    fig, ax = plt.subplots(figsize=(10, 5.2))
    y = np.arange(len(lad))
    col = [viz.SERIES[0] if s.startswith("3") else "#a7aeb8" for s in lad["단계"]]
    v = lad["평가 WRMSSE(fold2·3 평균)"].values
    ax.barh(y, v, color=col, height=0.62)
    for i, (val, f) in enumerate(zip(v, lad["FVA: 지난주 같은 요일 대비 개선(%)"])):
        ax.text(val + 0.006, i, f"{val:.3f}   ({f:+.0f}%)", va="center", fontsize=9, color=viz.INK)
    ax.set_yticks(y, [f"{m}" for m in lad["모델"]])
    ax.invert_yaxis()
    ax.set_xlim(0.4, max(v) + 0.15)
    ax.set_xlabel("WRMSSE (fold2·3 평균, 낮을수록 좋음)   괄호: '지난주 같은 요일' 대비 개선")
    ax.set_title("모델을 한 단계씩 쌓았을 때 오차가 어떻게 줄었나")
    viz.note(ax, "회색: 규칙·통계 모델, 파란색: 머신러닝. '어제 판매량 그대로'(Naive)는 약 1.9로 너무 커서 그림에서 뺐다. 평균 앙상블은 평가 구간을 본 뒤 고른 것이라 참고용.")
    fig.savefig(FIG / "03_model_ladder.png")
    plt.close(fig)


def fig_inventory():
    cur = pd.read_csv(TAB / "inventory_curve.csv")
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for key, c in INV_ORDER:
        d = cur[cur.model == key].groupby("alpha")[["fill_rate", "avg_inv_value"]].mean()
        ax.plot(d.fill_rate * 100, d.avg_inv_value / 1000, marker="o", ms=4, color=c,
                lw=2.6 if key.startswith("LightGBM") else 1.8, label=cur[cur.model == key]["모델"].iloc[0])
    ax.legend(loc="upper left", fontsize=9.5)
    ax.axvline(95, color=viz.AXIS, ls=":", lw=1)
    ax.set_xlim(80, 99)
    ax.set_xlabel("채움률: 수요 중 바로 판매한 비율(%)")
    ax.set_ylabel("평균 재고 금액 (천 달러)")
    ax.set_title("같은 채움률을 맞출 때, 예측이 좋을수록 재고가 덜 필요하다")
    viz.note(ax, "점 = 목표 분위수 50~99%. 주 1회 발주, 2일 뒤 입고, 품절 시 판매 손실. fold2·3 평균, 12,196개 상품×매장 합계.")
    fig.savefig(FIG / "04_inventory_frontier.png")
    plt.close(fig)


def fig_drivers():
    sh = pd.read_csv(TAB / "shap_groups.csv", index_col=0).iloc[:, 0]
    sn = pd.read_csv(TAB / "snap_lift.csv").set_index("카테고리").iloc[:, 0]
    ev = pd.read_csv(TAB / "event_lift.csv")
    piv = ev.pivot_table(index="행사", columns="카테고리", values="판매 변화(%)")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1, 1.1]})
    a1.barh(sh.index, sh.values, color=viz.SERIES[0], height=0.6)
    for i, v in enumerate(sh.values):
        a1.text(v + 0.5, i, f"{v:.0f}%", va="center", fontsize=9)
    a1.invert_yaxis()
    a1.set_title("LightGBM이 기댄 정보 (SHAP 기여 비중)")
    a1.xaxis.set_major_formatter(mt.PercentFormatter(decimals=0))
    top = piv.reindex(piv["FOODS"].abs().sort_values(ascending=False).index)[:8]
    y = np.arange(len(top))
    for k, (c, col) in enumerate(viz.CAT_COLOR.items()):
        a2.barh(y + (k - 1) * 0.26, top[c], height=0.24, color=col, label={"FOODS": "식품", "HOUSEHOLD": "생활용품", "HOBBIES": "취미용품"}[c])
    a2.set_yticks(y, [EVENT_KO.get(k, k) for k in top.index])
    a2.invert_yaxis()
    a2.axvline(0, color=viz.AXIS, lw=1)
    a2.legend(loc="lower left", fontsize=9)
    a2.set_title("행사일 판매 변화 (평소 같은 요일 대비, 중앙값)")
    a2.xaxis.set_major_formatter(mt.PercentFormatter(decimals=0))
    viz.note(a2, f"SNAP 지급일: 식품 {sn['FOODS']:+.1f}%, 생활용품 {sn['HOUSEHOLD']:+.1f}%, 취미용품 {sn['HOBBIES']:+.1f}% (같은 달·같은 요일끼리 비교)")
    fig.tight_layout()
    fig.savefig(FIG / "05_demand_drivers.png")
    plt.close(fig)


def fig_examples():
    ca = load_ca()
    end = FOLDS["fold3"]
    tr, te = fold_slices("fold3")
    vol = ca.sales[:, end - 28:end].sum(1)
    picks = [int(np.argmax(vol))]
    from dfi.diagnostics import CLASS_KO, demand_class
    dc = demand_class(ca.sales[:, :end], 365)
    rng = np.random.default_rng(3)
    for c in ["intermittent"]:
        cc = np.where((dc.cls.values == c) & (vol > 5))[0]
        picks.append(int(rng.choice(cc)))
    lg, sp, sn = load_fc("fold3", "LightGBM"), load_fc("fold3", "StatPattern"), load_fc("fold3", "sNaive")
    dates = ca.calendar.date
    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 3.1 * len(picks)))
    for ax, i in zip(axes, picks):
        h = slice(end - 56, end)
        ax.plot(dates.iloc[h], ca.sales[i, h], color=viz.INK2, lw=1.2)
        ax.plot(dates.iloc[te], ca.sales[i, te], color=viz.INK, lw=1.8, marker="o", ms=3)
        ax.plot(dates.iloc[te], lg[i], color=viz.SERIES[0], lw=2.2)
        ax.plot(dates.iloc[te], sp[i], color=viz.SERIES[2], lw=1.8)
        ax.plot(dates.iloc[te], sn[i], color=viz.SERIES[1], lw=1.4, ls=":")
        ax.axvline(dates.iloc[end], color=viz.AXIS, ls=":", lw=1)
        ax.set_title(f"{ca.ids.item_id[i]} @ {ca.ids.store_id[i]} ({CLASS_KO[dc.cls[i]]})")
        ax.set_ylabel("일 판매량")
    axes[0].legend(["실제(이전)", "실제(예측 기간)", "LightGBM", "패턴별 선택", "지난주 같은 요일"], ncol=5, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "06_forecast_examples.png")
    plt.close(fig)


if __name__ == "__main__":
    viz.setup()
    fig_ladder()
    fig_inventory()
    fig_drivers()
    fig_examples()
    print("ok")
