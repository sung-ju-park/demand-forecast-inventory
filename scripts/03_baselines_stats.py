"""0~2단계 모델(단순 예측·통계 모델)을 3개 백테스트 구간 모두에 대해 만든다."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfi.data import FOLDS, ROOT, fold_slices, load_ca  # noqa: E402
from dfi import models  # noqa: E402

OUT = ROOT / "results" / "forecasts"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    ca = load_ca()
    for fold in FOLDS:
        tr, _ = fold_slices(fold)
        Y = ca.sales[:, tr]
        simple = {
            "Naive": models.naive(Y),
            "sNaive": models.snaive(Y),
            "WeekdayMean4": models.weekday_mean(Y, 4),
            "MA28": models.moving_average(Y, 28),
        }
        for k, v in simple.items():
            np.save(OUT / f"{fold}_{k}.npy", v)
        t = time.time()
        st = models.stats_models(Y)
        for k, v in st.items():
            np.save(OUT / f"{fold}_{k}.npy", v)
        print(fold, "stats done", round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    main()
