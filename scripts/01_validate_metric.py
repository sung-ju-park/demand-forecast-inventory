"""WRMSSE 구현 검증: 공식 발표 점수와 비교한다.

공식 값 (M5-methods 'Scores and Ranks.xlsx', Accuracy 평가 구간):
  - 1위 YJ_STU : 0.520438
  - sNaive     : 0.847017
  - Naive      : 1.752010
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfi.data import ROOT, load_m5, fold_slices  # noqa: E402
from dfi.metrics import M5_LEVELS, WRMSSE, build_hierarchy  # noqa: E402
from dfi.submissions import load_submission  # noqa: E402

OFFICIAL = {"YJ_STU (1위)": 0.520438, "sNaive": 0.847017, "Naive": 1.752010}


def main():
    m5 = load_m5()
    tr, te = fold_slices("fold3")
    hier = build_hierarchy(m5.ids, M5_LEVELS)
    metric = WRMSSE(hier, m5.sales[:, tr], m5.price[:, tr])
    actual = m5.sales[:, te]

    # 가중치도 공식 파일과 비교
    w_off = pd.read_csv(ROOT / "data/m5/weights_evaluation.csv")
    lv12 = w_off[w_off.Level_id == "Level12"]
    key = m5.ids["item_id"] + "|" + m5.ids["store_id"]
    off = lv12.set_index(lv12.Agg_Level_1 + "|" + lv12.Agg_Level_2)["weight"].reindex(key).values
    mine = metric.weight[hier.level_of_row == 11]
    lab = hier.labels[hier.labels.level == 11]["key"].values
    mine_by_key = pd.Series(mine, index=lab).reindex(key).values
    w_err = np.abs(mine_by_key - off).max()

    last = m5.sales[:, tr][:, -7:]
    fc = {
        "Naive": np.repeat(m5.sales[:, tr][:, -1:], 28, axis=1),
        "sNaive": np.tile(last, 4),
        "YJ_STU (1위)": load_submission("0001 YJ_STU", m5.ids),
    }
    rows = []
    for name, f in fc.items():
        s = metric.score(actual, f)
        rows.append({"예측": name, "내 계산": round(s, 6), "공식 발표": OFFICIAL[name],
                     "차이": round(s - OFFICIAL[name], 6)})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"상품×매장 가중치 최대 차이(공식 파일 대비): {w_err:.2e}")
    out = ROOT / "results/tables/metric_validation.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    assert (df["차이"].abs() < 1e-4).all(), "공식 점수와 다름"
    print("검증 통과 ->", out)


if __name__ == "__main__":
    main()
