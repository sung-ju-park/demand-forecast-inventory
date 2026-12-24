"""3단계 LightGBM 학습.

fold1: 반복 횟수 후보(100~500)를 한 번에 평가해 가장 좋은 값을 고른다 (튜닝 전용 구간).
fold2·3: 고른 반복 횟수로 학습. 품절 의심 구간을 학습에서 빼는 버전도 함께 만든다(효과 비교용).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfi.backtest import FoldScorer, save_fc  # noqa: E402
from dfi.data import FOLDS, ROOT, load_ca  # noqa: E402
from dfi.diagnostics import stockout_mask  # noqa: E402
from dfi.lgbm import fit_predict  # noqa: E402

LOG = ROOT / "results" / "log_lgbm.txt"


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a") as f:
        f.write(msg + "\n")


def main():
    ca = load_ca()
    cfg_path = ROOT / "results" / "lgbm_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
    else:
        end = FOLDS["fold1"]
        so = stockout_mask(ca.sales[:, :end])
        t = time.time()
        iters = (100, 200, 300, 400, 500)
        fcs = fit_predict(ca, end, stockout=so, eval_iters=iters, log=log)
        sc = FoldScorer(ca, "fold1")
        res = {it: sc.score(f)["WRMSSE"] for it, f in fcs.items()}
        best = min(res, key=res.get)
        log("fold1 반복 횟수별 WRMSSE:", {k: round(v, 4) for k, v in res.items()}, "→", best,
            f"({time.time() - t:.0f}s)")
        save_fc("fold1", "LightGBM", fcs[best])
        cfg = {"rounds": int(best), "fold1_scores": {str(k): v for k, v in res.items()}}
        cfg_path.write_text(json.dumps(cfg, indent=2))

    for fold in ["fold2", "fold3"]:
        end = FOLDS[fold]
        so = stockout_mask(ca.sales[:, :end])
        for variant, drop in [("LightGBM", False), ("LightGBM_drop_stockout", True)]:
            if (ROOT / "results/forecasts" / f"{fold}_{variant}.npy").exists():
                continue
            t = time.time()
            out = fit_predict(ca, end, rounds=cfg["rounds"], stockout=so, drop_stockout=drop,
                              return_models=(fold == "fold3" and not drop), log=log)
            if isinstance(out, tuple):
                fc, models = out
                for lag, b in models.items():
                    b.save_model(str(ROOT / "results" / f"lgbm_fold3_lag{lag}.txt"))
            else:
                fc = out
            save_fc(fold, variant, fc)
            log(fold, variant, FoldScorer(ca, fold).score(fc), f"({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
