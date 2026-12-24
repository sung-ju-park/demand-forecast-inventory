"""데이터 진단: 출시 전 구간, 품절 의심 구간, 수요 패턴 분류. 표와 그림을 만든다."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfi.data import FOLDS, ROOT, load_ca  # noqa: E402
from dfi.diagnostics import CLASS_KO, demand_class, prelaunch_mask, stockout_mask  # noqa: E402
from dfi import viz  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

TAB = ROOT / "results/tables"
FIG = ROOT / "results/figures"


def runs(mask_row):
    d = np.diff(np.r_[0, mask_row.astype(int), 0])
    return np.where(d == 1)[0], np.where(d == -1)[0]


def main():
    viz.setup()
    ca = load_ca()
    end = FOLDS["fold3"]
    Y = ca.sales[:, :end]
    pre = prelaunch_mask(Y)
    so = stockout_mask(Y)
    post = ~pre

    # 품절 의심 구간을 길이로 나눈다: 28일 이하 = 일시 품절 의심, 초과 = 장기 공백(진열 제외·판매 중단 의심)
    short = np.zeros_like(so)
    for i in np.where(so.any(1))[0]:
        s, e = runs(so[i])
        for a, b in zip(s, e):
            if b - a <= 28:
                short[i, a:b] = True
    long_ = so & ~short
    np.save(ROOT / "data/cache/stockout_fold3.npy", so)

    zero_post = (Y == 0) & post
    summary = pd.DataFrame([
        ("시계열 수 (상품×매장)", f"{Y.shape[0]:,}"),
        ("기간", "2011-01-29 ~ 2016-05-22 (1,941일)"),
        ("출시 전 구간 비중 (전체 칸 중)", f"{pre.mean() * 100:.1f}%"),
        ("출시 후 판매 0인 날 비중", f"{zero_post.sum() / post.sum() * 100:.1f}%"),
        ("  └ 그중 일시 품절 의심 (연속 0이 28일 이하)", f"{short.sum() / zero_post.sum() * 100:.1f}%"),
        ("  └ 그중 장기 공백 의심 (연속 0이 28일 초과)", f"{long_.sum() / zero_post.sum() * 100:.1f}%"),
        ("품절 의심 구간에도 가격표는 있었던 비율", f"{(~np.isnan(ca.price[:, :end][so])).mean() * 100:.1f}%"),
        ("일시 품절 의심이 1번 이상 있었던 시계열", f"{short.any(1).mean() * 100:.1f}%"),
    ], columns=["항목", "값"])
    summary.to_csv(TAB / "diagnostics_summary.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))

    # 수요 패턴 (최근 1년)
    dc = demand_class(Y, 365)
    dc.insert(0, "store_id", ca.ids["store_id"].values)
    dc.insert(0, "item_id", ca.ids["item_id"].values)
    dc["cat_id"] = ca.ids["cat_id"].values
    dc.to_parquet(ROOT / "data/cache/demand_class_fold3.parquet")
    vol = Y[:, -365:].sum(1)
    zero_share = [(Y[:, -365:][dc.cls.values == c] == 0).mean() * 100 for c in CLASS_KO]
    cls_tab = pd.DataFrame({
        "패턴": [CLASS_KO[c] for c in CLASS_KO],
        "시계열 비중(%)": [(dc.cls == c).mean() * 100 for c in CLASS_KO],
        "판매량 비중(%)": [vol[dc.cls.values == c].sum() / vol.sum() * 100 for c in CLASS_KO],
        "판매 0인 날(%)": zero_share,
    }).round(1)
    cls_tab.to_csv(TAB / "demand_classes.csv", index=False, encoding="utf-8-sig")
    print(cls_tab.to_string(index=False))

    # --- 그림 1: 수요 패턴 분류 ---
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
    rng = np.random.default_rng(0)
    idx = rng.choice(len(dc), 4000, replace=False)
    d = dc.iloc[idx]
    d = d[np.isfinite(d.adi) & d.cv2.notna()]
    a1.scatter(d.adi.clip(upper=30), d.cv2.clip(upper=4), s=6, color=viz.SERIES[0], alpha=0.35, linewidths=0)
    a1.axvline(1.32, color=viz.INK2, lw=1, ls="--")
    a1.axhline(0.49, color=viz.INK2, lw=1, ls="--")
    a1.set_xscale("log")
    a1.set_xlabel("ADI: 평균 몇 일에 한 번 팔리나 (로그 축)")
    a1.set_ylabel("CV²: 팔릴 때 판매량이 얼마나 들쭉날쭉한가")
    for (x, y, t) in [(1.05, 3.6, "들쭉날쭉형"), (1.05, 0.12, "꾸준형"), (8, 0.12, "간헐형"), (8, 3.6, "덩어리형")]:
        a1.text(x, y, t, fontsize=10, fontweight="bold", color=viz.INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    a1.set_title("상품×매장 12,196개를 판매 간격·변동성으로 나누면")
    x = np.arange(4)
    a2.barh(x + 0.2, cls_tab["시계열 비중(%)"], height=0.38, color=viz.SERIES[0], label="시계열 수 비중")
    a2.barh(x - 0.2, cls_tab["판매량 비중(%)"], height=0.38, color=viz.SERIES[1], label="판매량 비중")
    for i, (u, v) in enumerate(zip(cls_tab["시계열 비중(%)"], cls_tab["판매량 비중(%)"])):
        a2.text(u + 1, i + 0.2, f"{u:.0f}%", va="center", fontsize=9, color=viz.INK2)
        a2.text(v + 1, i - 0.2, f"{v:.0f}%", va="center", fontsize=9, color=viz.INK2)
    a2.set_yticks(x, cls_tab["패턴"])
    a2.invert_yaxis()
    a2.set_xlim(0, 85)
    a2.legend(loc="lower right")
    a2.set_title("상품 수는 간헐형이 대부분, 판매량은 꾸준형이 가장 많다")
    viz.note(a1, "기준: Syntetos-Boylan 분류 (ADI 1.32, CV² 0.49), 최근 365일, 출시 전 구간 제외")
    fig.tight_layout()
    fig.savefig(FIG / "01_demand_classes.png")
    plt.close(fig)

    # --- 그림 2: 품절 의심 구간 예시 ---
    # 최근 1년에 일시 품절 의심 구간이 있고 평소 판매가 많은 FOODS 상품
    last = slice(end - 365, end)
    cand = np.where((ca.ids.cat_id == "FOODS").values & (short[:, last].sum(1) >= 8)
                    & (short[:, last].sum(1) <= 30))[0]
    best = cand[np.argmax(Y[cand, last].mean(1))]
    y = Y[best, last]
    dates = ca.calendar["date"].iloc[last]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.plot(dates, y, color=viz.SERIES[0], lw=1.4)
    s, e = runs(short[best, last])
    for a, b in zip(s, e):
        ax.axvspan(dates.iloc[a], dates.iloc[b - 1], color=viz.SERIES[7], alpha=0.18, lw=0)
    ax.set_title(f"{ca.ids.item_id[best]} @ {ca.ids.store_id[best]}: 하루 평균 {y.mean():.0f}개 팔리던 상품이 며칠씩 0개")
    ax.set_ylabel("일 판매량")
    ax.text(dates.iloc[s[0]], y.max() * 0.95, "  품절 의심 구간", color=viz.INK, fontsize=9)
    viz.note(ax, "빨간 음영: 직전 56일 판매 분포로 봤을 때 '그만큼 연속으로 0일 확률'이 0.1% 미만인 구간. 이 기간 가격표는 있었다.")
    fig.savefig(FIG / "02_stockout_example.png")
    plt.close(fig)
    print("예시 상품:", ca.ids.item_id[best], ca.ids.store_id[best])


if __name__ == "__main__":
    main()
