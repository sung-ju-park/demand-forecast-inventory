"""전체 채점: 단계별 성능표(FVA), 대회 상위 팀 비교, 수준별 비교, 패턴별 비교."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfi.backtest import FoldScorer, load_fc, save_fc  # noqa: E402
from dfi.data import FOLDS, ROOT, load_ca  # noqa: E402
from dfi.diagnostics import CLASS_KO, demand_class  # noqa: E402
from dfi.submissions import load_submission  # noqa: E402

TAB = ROOT / "results/tables"
LADDER = [  # (단계, 키, 이름)
    ("0. 기준선", "Naive", "어제 판매량 그대로"),
    ("0. 기준선", "sNaive", "지난주 같은 요일"),
    ("1. 현업식 규칙", "MA28", "최근 28일 평균"),
    ("1. 현업식 규칙", "WeekdayMean4", "최근 4주 같은 요일 평균"),
    ("2. 통계 모델", "ETS", "ETS (지수평활, 요일 계절성)"),
    ("2. 통계 모델", "CrostonSBA", "Croston-SBA (간헐 수요용)"),
    ("2. 통계 모델", "TSB", "TSB (간헐 수요용)"),
    ("2. 통계 모델", "TSB+idx", "TSB + 매장·부서 요일 지수"),
    ("2. 통계 모델", "StatPattern", "패턴별 모델 선택"),
    ("3. 머신러닝", "LightGBM_drop_stockout", "LightGBM (품절·장기 공백 전부 학습 제외)"),
    ("3. 머신러닝", "LightGBM_drop_short", "LightGBM (일시 품절 구간만 학습 제외)"),
    ("3. 머신러닝", "LightGBM", "LightGBM (전체 학습)"),
    ("3. 머신러닝", "Ensemble", "(참고) LightGBM + 패턴별 선택 평균"),
]
TOP = {"0001 YJ_STU": "M5 대회 1위 (YJ_STU)", "0002 Matthias": "M5 대회 2위 (Matthias)", "0003 mf": "M5 대회 3위 (mf)"}
EVAL = ["fold2", "fold3"]


def main():
    ca = load_ca()
    for fold in FOLDS:
        save_fc(fold, "Ensemble", (load_fc(fold, "LightGBM") + load_fc(fold, "StatPattern")) / 2)
    scorers = {f: FoldScorer(ca, f) for f in FOLDS}

    rows = []
    for stage, key, name in LADDER:
        r = {"단계": stage, "모델": name, "key": key}
        for f in FOLDS:
            try:
                s = scorers[f].score(load_fc(f, key))
            except FileNotFoundError:  # fold1(튜닝 구간)에서 만들지 않은 변형
                s = {"WRMSSE": np.nan, "WAPE(%)": np.nan, "편향(%)": np.nan}
            r[f"{f} WRMSSE"] = s["WRMSSE"]
            if f in EVAL:
                r[f"{f} WAPE(%)"] = s["WAPE(%)"]
                r[f"{f} 편향(%)"] = s["편향(%)"]
        rows.append(r)
    df = pd.DataFrame(rows)
    df["평가 WRMSSE(fold2·3 평균)"] = df[[f"{f} WRMSSE" for f in EVAL]].mean(1)
    df["WAPE(%) 평균"] = df[[f"{f} WAPE(%)" for f in EVAL]].mean(1)
    df["편향(%) 평균"] = df[[f"{f} 편향(%)" for f in EVAL]].mean(1)
    base = df.loc[df.key == "sNaive", "평가 WRMSSE(fold2·3 평균)"].iloc[0]
    df["FVA: 지난주 같은 요일 대비 개선(%)"] = (1 - df["평가 WRMSSE(fold2·3 평균)"] / base) * 100
    # 상품×매장 단위로 sNaive보다 나은 시계열 비율
    for f in ["fold3"]:
        sn = scorers[f].bottom_rmsse(load_fc(f, "sNaive"))
        live = ca.sales[:, :FOLDS[f]].sum(1) > 0
        df["fold3 sNaive보다 나은 시계열(%)"] = [
            float((scorers[f].bottom_rmsse(load_fc(f, k))[live] < sn[live]).mean() * 100) for k in df.key]
    df.round(6).to_csv(TAB / "model_ladder.csv", index=False, encoding="utf-8-sig")
    show = df[["단계", "모델", "fold1 WRMSSE", "fold2 WRMSSE", "fold3 WRMSSE", "평가 WRMSSE(fold2·3 평균)",
               "FVA: 지난주 같은 요일 대비 개선(%)", "WAPE(%) 평균", "편향(%) 평균", "fold3 sNaive보다 나은 시계열(%)"]]
    print(show.round(3).to_string(index=False))

    # 대회 상위 팀과 비교 (fold3, 캘리포니아 4개 매장만 잘라서 같은 기준으로 채점)
    full_ids = pd.read_parquet(ROOT / "data/cache/ids.parquet")
    ca_mask = (full_ids.state_id == "CA").values
    sc3 = scorers["fold3"]
    comp = []
    for key, name in TOP.items():
        f = load_submission(key, full_ids)[ca_mask]
        np.save(ROOT / f"results/forecasts/fold3_{key.split(' ')[1]}.npy", f)
        comp.append({"예측": name, **sc3.score(f)})
    for key in ["LightGBM", "Ensemble", "StatPattern", "WeekdayMean4", "sNaive"]:
        comp.append({"예측": dict((k, n) for _, k, n in LADDER)[key] + " (이 프로젝트)", **sc3.score(load_fc("fold3", key))})
    cp = pd.DataFrame(comp)
    w1 = cp.loc[0, "WRMSSE"]
    cp["1위 대비 차이(%)"] = (cp.WRMSSE / w1 - 1) * 100
    cp.round(6).to_csv(TAB / "vs_m5_top.csv", index=False, encoding="utf-8-sig")
    print(cp.round(4).to_string(index=False))

    # 수준별 비교 (fold3)
    act = sc3.actual
    lv = pd.DataFrame({
        "지난주 같은 요일": sc3.metric.by_level(act, load_fc("fold3", "sNaive")),
        "패턴별 선택": sc3.metric.by_level(act, load_fc("fold3", "StatPattern")),
        "LightGBM": sc3.metric.by_level(act, load_fc("fold3", "LightGBM")),
        "앙상블": sc3.metric.by_level(act, load_fc("fold3", "Ensemble")),
        "M5 1위": sc3.metric.by_level(act, np.load(ROOT / "results/forecasts/fold3_YJ_STU.npy")),
    })
    lv.round(4).to_csv(TAB / "by_level_fold3.csv", encoding="utf-8-sig")
    print(lv.round(3).to_string())

    # 수요 패턴별 상품×매장 RMSSE (금액 가중, fold2·3 평균)
    rows = []
    for f in EVAL:
        end = FOLDS[f]
        cls = demand_class(ca.sales[:, :end], 365).cls.values
        w = np.nansum(ca.sales[:, end - 28:end] * np.nan_to_num(ca.price[:, end - 28:end]), axis=1)
        for key in ["sNaive", "WeekdayMean4", "ETS", "TSB+idx", "StatPattern", "LightGBM", "Ensemble"]:
            r = scorers[f].bottom_rmsse(load_fc(f, key))
            for c in CLASS_KO:
                m = cls == c
                rows.append({"fold": f, "key": key, "패턴": CLASS_KO[c],
                             "RMSSE": float((r[m] * w[m]).sum() / max(w[m].sum(), 1e-9))})
    pc = pd.DataFrame(rows).groupby(["key", "패턴"]).RMSSE.mean().unstack()
    pc = pc[[CLASS_KO[c] for c in CLASS_KO]]
    pc.round(4).to_csv(TAB / "by_class.csv", encoding="utf-8-sig")
    print(pc.round(3).to_string())


if __name__ == "__main__":
    main()
