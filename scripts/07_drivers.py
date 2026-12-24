"""수요 변동 요인 분석.

1) 행사(공휴일·스포츠·종교 행사)가 있는 날 판매가 평소보다 몇 % 달라지는가  — 데이터에서 직접 계산
2) SNAP(미국 저소득층 식료품 지원금) 지급일에 카테고리별 판매가 몇 % 늘어나는가 — 데이터에서 직접 계산
3) LightGBM이 예측할 때 어떤 정보에 기대는가 (SHAP)
4) 가격이 실제로 얼마나 자주 내려갔나, 내려간 주에 판매가 얼마나 달라졌나 — 데이터에서 직접 계산
   (처음에는 모델에 가격만 바꿔 넣는 가상 실험을 했지만, 이 데이터에는 가격 인하가 드물어서
    모델이 '10% 인하 → 판매 40% 감소'처럼 말이 안 되는 답을 냈다. 그래서 데이터로 직접 보는 방식으로 바꿨다.)
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfi.data import FOLDS, ROOT, load_ca  # noqa: E402
from dfi.diagnostics import prelaunch_mask, stockout_mask  # noqa: E402
from dfi.features import build_frame  # noqa: E402
from dfi.lgbm import BUCKETS  # noqa: E402

TAB = ROOT / "results/tables"
GROUPS = {
    "최근 판매량 (시차·이동평균)": ("lag_", "rmean_", "rstd_", "dow_mean", "nz_share", "days_since"),
    "품절 흔적": ("stockout_share",),
    "가격·할인": ("price",),
    "요일·월·날짜": ("wday", "month", "mday"),
    "행사": ("event_", "days_to_event"),
    "SNAP 지급일": ("snap",),
    "상품·매장 식별": ("item_id", "dept_id", "cat_id", "store_id"),
}


def event_lift(ca):
    cal = ca.calendar.iloc[:FOLDS["fold3"]]
    Y = ca.sales[:, :FOLDS["fold3"]].astype(np.float64)
    cats = ca.ids.cat_id.values
    daily = pd.DataFrame({c: Y[cats == c].sum(0) for c in ["FOODS", "HOUSEHOLD", "HOBBIES"]})
    daily["date"] = cal["date"].values
    daily["wday"] = cal["date"].dt.dayofweek.values
    ev = cal["event_name_1"].values
    is_ev = pd.notna(ev)
    rows = []
    for name in pd.unique(ev[is_ev]):
        idxs = np.where(ev == name)[0]
        for c in ["FOODS", "HOUSEHOLD", "HOBBIES"]:
            lifts = []
            for i in idxs:
                ref = [i + k for k in (-14, -7, 7, 14) if 0 <= i + k < len(daily) and not is_ev[i + k]]
                if len(ref) >= 2 and daily[c].iloc[ref].mean() > 0:
                    lifts.append(daily[c].iloc[i] / daily[c].iloc[ref].mean() - 1)
            if lifts:
                rows.append({"행사": name, "유형": cal.loc[idxs[0], "event_type_1"], "카테고리": c,
                             "판매 변화(%)": np.median(lifts) * 100, "횟수": len(lifts)})
    return pd.DataFrame(rows)


def snap_lift(ca):
    cal = ca.calendar.iloc[:FOLDS["fold3"]]
    Y = ca.sales[:, :FOLDS["fold3"]].astype(np.float64)
    cats = ca.ids.cat_id.values
    ym = cal["date"].dt.to_period("M").values
    wd = cal["date"].dt.dayofweek.values
    snap = cal["snap_CA"].values == 1
    out = []
    for c in ["FOODS", "HOUSEHOLD", "HOBBIES"]:
        s = Y[cats == c].sum(0)
        df = pd.DataFrame({"s": s, "ym": ym, "wd": wd, "snap": snap})
        # 같은 달·같은 요일 안에서 비교 (계절·요일 효과 제거)
        g = df.groupby(["ym", "wd", "snap"]).s.mean().unstack()
        g = g.dropna()
        out.append({"카테고리": c, "SNAP 지급일 판매 변화(%)": float((g[True] / g[False] - 1).median() * 100)})
    return pd.DataFrame(out)


def shap_and_price(ca):
    end = FOLDS["fold3"]
    so = stockout_mask(ca.sales[:, :end])
    rng = np.random.default_rng(0)
    shap_rows = []
    for min_lag, h0, h1 in BUCKETS:
        b = lgb.Booster(model_file=str(ROOT / f"results/lgbm_fold3_lag{min_lag}.txt"))
        days = np.arange(end + h0, end + h1)
        X = build_frame(ca, end, days, min_lag, so)
        feats = b.feature_name()
        live = ~prelaunch_mask(ca.sales[:, :end])[:, -1]
        live_rows = np.repeat(live, len(days))
        # SHAP: 표본 6,000행
        samp = rng.choice(np.where(live_rows)[0], 6000, replace=False)
        contrib = b.predict(X[feats].iloc[samp], pred_contrib=True)[:, :-1]
        shap_rows.append(pd.DataFrame(np.abs(contrib), columns=feats).mean())
    imp = pd.concat(shap_rows, axis=1).mean(1)
    grp = {}
    for gname, pref in GROUPS.items():
        grp[gname] = float(imp[[f for f in imp.index if f.startswith(pref)]].sum())
    gs = pd.Series(grp)
    gs = (gs / gs.sum() * 100).sort_values(ascending=False)
    return gs, imp.sort_values(ascending=False)


def price_drops(ca):
    """주 단위 가격이 직전 주보다 5% 이상 내려간 경우와, 그 주의 판매 변화(직전 4주 평균 대비, 중앙값)."""
    end = FOLDS["fold3"]
    wk = ca.calendar["wm_yr_wk"].values[:end]
    weeks = np.unique(wk)
    P = np.stack([np.nanmean(ca.price[:, :end][:, wk == w], axis=1) for w in weeks], axis=1)
    Q = np.stack([ca.sales[:, :end][:, wk == w].sum(1) for w in weeks], axis=1).astype(float)
    ratio = P[:, 1:] / P[:, :-1]
    drop = ratio <= 0.95
    rows = []
    for c in ["FOODS", "HOUSEHOLD", "HOBBIES"]:
        m = (ca.ids.cat_id == c).values
        valid = ~np.isnan(ratio[m])
        ii, jj = np.where(drop[m])
        lifts = []
        Qm = Q[m]
        for i, j in zip(ii, jj):
            k = j + 1  # 가격이 내려간 주
            if k >= 5:
                ref = Qm[i, k - 4:k].mean()
                if ref > 0:
                    lifts.append(Qm[i, k] / ref - 1)
        rows.append({"카테고리": c, "가격 5% 이상 인하된 주 비율(%)": drop[m][valid].mean() * 100,
                     "인하 횟수": int(len(ii)), "인하 주 판매 변화(%, 중앙값)": float(np.median(lifts) * 100) if lifts else np.nan})
    return pd.DataFrame(rows)


def main():
    ca = load_ca()
    ev = event_lift(ca)
    ev.round(1).to_csv(TAB / "event_lift.csv", index=False, encoding="utf-8-sig")
    piv = ev.pivot_table(index=["행사", "유형"], columns="카테고리", values="판매 변화(%)").round(1)
    print(piv.sort_values("FOODS").to_string())
    sn = snap_lift(ca)
    sn.round(1).to_csv(TAB / "snap_lift.csv", index=False, encoding="utf-8-sig")
    print(sn.round(1).to_string(index=False))
    gs, imp = shap_and_price(ca)
    pr = price_drops(ca)
    gs.round(1).rename("기여 비중(%)").to_csv(TAB / "shap_groups.csv", encoding="utf-8-sig")
    imp.round(4).rename("평균 |SHAP|").to_csv(TAB / "shap_features.csv", encoding="utf-8-sig")
    pr.round(2).to_csv(TAB / "price_drops.csv", index=False, encoding="utf-8-sig")
    print(gs.round(1).to_string())
    print(pr.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
