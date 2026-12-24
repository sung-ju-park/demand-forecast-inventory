"""LightGBM 변형: '일시 품절 의심'(연속 0이 28일 이하) 구간만 학습에서 뺀다.

05_lgbm.py의 '품절 의심 전체 제외' 버전은 장기 공백(진열 제외·판매 중단 의심)까지 빼 버려서,
모델이 '오래 안 팔린 상품은 계속 안 팔린다'를 배우지 못하고 크게 과대예측했다.
그래서 짧은 품절만 빼는 버전을 따로 비교한다. 재고 시뮬레이션에 쓰려고 fold1도 만든다.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfi.backtest import FoldScorer, save_fc  # noqa: E402
from dfi.data import FOLDS, ROOT, load_ca  # noqa: E402
from dfi.diagnostics import split_stockout, stockout_mask  # noqa: E402
from dfi.lgbm import fit_predict  # noqa: E402

cfg = json.loads((ROOT / "results/lgbm_config.json").read_text())
ca = load_ca()
for fold in FOLDS:
    if (ROOT / "results/forecasts" / f"{fold}_LightGBM_drop_short.npy").exists():
        continue
    end = FOLDS[fold]
    so = stockout_mask(ca.sales[:, :end])
    short, _ = split_stockout(so)
    t = time.time()
    fc = fit_predict(ca, end, rounds=cfg["rounds"], stockout=so, drop_mask=short, log=lambda *a: None)
    save_fc(fold, "LightGBM_drop_short", fc)
    msg = f"{fold} LightGBM_drop_short {FoldScorer(ca, fold).score(fc)} ({time.time() - t:.0f}s)"
    print(msg, flush=True)
    with open(ROOT / "results/log_lgbm.txt", "a") as f:
        f.write(msg + "\n")
