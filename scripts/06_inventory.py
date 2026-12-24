"""예측 → 발주 → 재고 시뮬레이션 (fold2, fold3).

안전재고에 쓰는 오차 크기는 '바로 이전 구간'의 실제 오차로 정한다 (fold2는 fold1 오차, fold3은 fold2 오차).
그래서 시뮬레이션하는 구간의 정답은 발주 계산에 전혀 쓰이지 않는다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfi.backtest import load_fc  # noqa: E402
from dfi.data import FOLDS, ROOT, fold_slices, load_ca  # noqa: E402
from dfi.diagnostics import demand_class, stockout_mask  # noqa: E402
from dfi.inventory import error_sigma, simulate  # noqa: E402

TAB = ROOT / "results/tables"
MODELS = {"sNaive": "지난주 같은 요일", "WeekdayMean4": "최근 4주 요일평균", "ETS": "ETS",
          "StatPattern": "통계모델 패턴별 선택", "LightGBM": "LightGBM",
          "LightGBM_drop_short": "LightGBM (일시 품절 구간 학습 제외)"}
ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99]
PREV = {"fold2": "fold1", "fold3": "fold2"}


def interp_inv_at(fr, inv, target):
    order = np.argsort(fr)
    fr, inv = np.asarray(fr)[order], np.asarray(inv)[order]
    if target < fr[0] or target > fr[-1]:
        return np.nan
    return float(np.interp(target, fr, inv))


def main():
    ca = load_ca()
    rows, sens = [], []
    for fold, prev in PREV.items():
        tr, te = fold_slices(fold)
        _, te_prev = fold_slices(prev)
        end = FOLDS[fold]
        demand = ca.sales[:, te].astype(np.float64)
        prev_actual = ca.sales[:, te_prev].astype(np.float64)
        price = ca.price[:, end - 1].astype(np.float64)
        price = np.where(np.isnan(price), np.nanmean(ca.price[:, :end], axis=1), price)
        price = np.nan_to_num(price, nan=0.0)
        cls = demand_class(ca.sales[:, :end], 365).cls.values
        vol = ca.sales[:, end - 28:end].mean(1)
        vbin = np.digitize(vol, np.quantile(vol, [0.25, 0.5, 0.75]))
        group = np.char.add(cls.astype(str), vbin.astype(str))
        # 시뮬레이션 구간에 품절 의심이 있었던 시계열 (사후 확인용)
        so_test = stockout_mask(ca.sales[:, :te.stop])[:, te].any(1)
        for key, label in MODELS.items():
            fc = load_fc(fold, key).astype(np.float64)
            sig = error_sigma(load_fc(prev, key), prev_actual, group)
            for a in ALPHAS:
                r = simulate(fc, demand, sig, price, a).as_dict()
                r2 = simulate(fc, demand, sig, price, a, mask=~so_test).as_dict()
                rows.append({"fold": fold, "model": key, "모델": label, "alpha": a, **r,
                             "fill_rate_no_stockout": r2["fill_rate"], "avg_inv_value_no_stockout": r2["avg_inv_value"]})
            for h in [0.15, 0.25, 0.35]:
                for mg in [0.2, 0.3, 0.5]:
                    costs = [simulate(fc, demand, sig, price, a, holding_rate=h, margin=mg).total_cost
                             for a in [0.8, 0.9, 0.95, 0.97, 0.99]]
                    sens.append({"fold": fold, "model": key, "보유비용률": h, "마진": mg, "최소 총비용": min(costs)})
            print(fold, key, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "inventory_curve.csv", index=False, encoding="utf-8-sig")
    sd = pd.DataFrame(sens)
    sd.to_csv(TAB / "inventory_sensitivity.csv", index=False, encoding="utf-8-sig")

    # 요약: 채움률 95%를 맞추는 데 필요한 평균 재고 금액, 비용 최소 지점
    summ = []
    for key, label in MODELS.items():
        rec = {"모델": label}
        for fold in PREV:
            d = df[(df.model == key) & (df.fold == fold)]
            rec[f"{fold} 채움률95% 재고금액($)"] = interp_inv_at(d.fill_rate, d.avg_inv_value, 0.95)
            rec[f"{fold} 품절의심 제외 채움률95% 재고금액($)"] = interp_inv_at(
                d.fill_rate_no_stockout, d.avg_inv_value_no_stockout, 0.95)
            rec[f"{fold} 최소 총비용($)"] = d.total_cost.min()
        summ.append(rec)
    s = pd.DataFrame(summ)
    base = s.loc[s["모델"] == MODELS["sNaive"]].iloc[0]
    for fold in PREV:
        c = f"{fold} 채움률95% 재고금액($)"
        s[f"{fold} 재고 절감(% vs 지난주 같은 요일)"] = (1 - s[c] / base[c]) * 100
    s.round(1).to_csv(TAB / "inventory_summary.csv", index=False, encoding="utf-8-sig")
    print(s.round(1).T.to_string())
    # 민감도: 비용 가정을 바꿔도 순위가 같은가
    rank = sd.groupby(["fold", "보유비용률", "마진"]).apply(
        lambda g: g.sort_values("최소 총비용").model.iloc[0], include_groups=False)
    print("비용 가정 9가지 × 2구간에서 총비용 1위 모델:", rank.value_counts().to_dict())


if __name__ == "__main__":
    main()
