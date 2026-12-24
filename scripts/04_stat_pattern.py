"""2단계 마무리: 수요 패턴별 통계 모델 선택.

1) 간헐 모델(Croston·TSB·ADIDA)은 예측이 평평해서 요일 패턴이 없다.
   → 같은 매장·같은 부서 합계로 구한 '요일 지수'를 곱해 요일 패턴을 입힌다 (28일 합은 그대로).
2) 패턴(꾸준형/들쭉날쭉형/간헐형/덩어리형)마다 어떤 모델이 가장 잘 맞는지 fold1(튜닝 구간)에서 고르고,
   그 선택을 fold2·3에 그대로 적용한다.
   고르는 기준: 상품×매장 RMSSE를 판매 금액으로 가중 평균한 값.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfi.backtest import FoldScorer, load_fc, save_fc  # noqa: E402
from dfi.data import FOLDS, ROOT, fold_slices, load_ca  # noqa: E402
from dfi.diagnostics import CLASS_KO, demand_class  # noqa: E402
from dfi.models import reseasonalize, weekday_index  # noqa: E402

CANDIDATES = ["WeekdayMean4", "ETS", "CrostonSBA+idx", "TSB+idx", "ADIDA+idx"]


def candidates(ca, fold):
    tr, _ = fold_slices(fold)
    Y = ca.sales[:, tr]
    grp = (ca.ids.store_id + "|" + ca.ids.dept_id).values
    idx = weekday_index(Y, grp)
    c = {"WeekdayMean4": load_fc(fold, "WeekdayMean4"), "ETS": load_fc(fold, "ETS")}
    for m in ["CrostonSBA", "TSB", "ADIDA"]:
        c[f"{m}+idx"] = reseasonalize(load_fc(fold, m), idx)
        save_fc(fold, f"{m}+idx", c[f"{m}+idx"])
    return c


def dollar_weight(ca, fold):
    end = FOLDS[fold]
    return np.nansum(ca.sales[:, end - 28:end] * np.nan_to_num(ca.price[:, end - 28:end]), axis=1)


def main():
    ca = load_ca()
    # 1) fold1에서 패턴별 최적 모델 고르기
    sc = FoldScorer(ca, "fold1")
    cls1 = demand_class(ca.sales[:, :FOLDS["fold1"]], 365).cls.values
    c1 = candidates(ca, "fold1")
    w = dollar_weight(ca, "fold1")
    table, choice = [], {}
    for k in CLASS_KO:
        m = cls1 == k
        sc_k = {name: float((sc.bottom_rmsse(f)[m] * w[m]).sum() / w[m].sum()) for name, f in c1.items()}
        choice[k] = min(sc_k, key=sc_k.get)
        table.append({"패턴": CLASS_KO[k], **{n: round(v, 4) for n, v in sc_k.items()}, "선택": choice[k]})
    tab = pd.DataFrame(table)
    tab.to_csv(ROOT / "results/tables/stat_pattern_selection.csv", index=False, encoding="utf-8-sig")
    print(tab.to_string(index=False))
    (ROOT / "results/stat_pattern_choice.json").write_text(json.dumps(choice, ensure_ascii=False, indent=2))

    # 2) 모든 구간에 적용
    for fold in FOLDS:
        c = c1 if fold == "fold1" else candidates(ca, fold)
        cls = demand_class(ca.sales[:, :FOLDS[fold]], 365).cls.values
        out = np.zeros_like(c["ETS"])
        for k, name in choice.items():
            m = cls == k
            out[m] = c[name][m]
        save_fc(fold, "StatPattern", out)
        print(fold, FoldScorer(ca, fold).score(out))


if __name__ == "__main__":
    main()
