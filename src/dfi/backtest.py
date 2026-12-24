"""백테스트 채점 도구.

구간 설계 (모두 28일 예측, 학습 데이터는 예측 시작 전날까지만 사용):
  fold1  d_1886~1913  → 튜닝 전용 (LightGBM 반복 횟수, 간헐 모델 선택). 성능 보고에는 쓰지 않는다.
  fold2  d_1914~1941  → 평가
  fold3  d_1942~1969  → 평가 (M5 대회 최종 평가 구간, 대회 1위 예측과 직접 비교 가능)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import FOLDS, ROOT, M5, fold_slices
from .metrics import STATE_LEVELS, WRMSSE, bias_pct, build_hierarchy, rmsse_scale, wape

FC_DIR = ROOT / "results" / "forecasts"


def load_fc(fold: str, name: str) -> np.ndarray:
    return np.load(FC_DIR / f"{fold}_{name}.npy")


def save_fc(fold: str, name: str, fc: np.ndarray) -> None:
    FC_DIR.mkdir(parents=True, exist_ok=True)
    np.save(FC_DIR / f"{fold}_{name}.npy", fc.astype(np.float32))


class FoldScorer:
    def __init__(self, m5: M5, fold: str):
        tr, te = fold_slices(fold)
        self.fold = fold
        self.hier = build_hierarchy(m5.ids, STATE_LEVELS)
        self.metric = WRMSSE(self.hier, m5.sales[:, tr], m5.price[:, tr])
        self.actual = m5.sales[:, te].astype(np.float32)
        # 상품×매장 수준 RMSSE용 분모 (시계열별 비교에 사용)
        self.bottom_scale = rmsse_scale(m5.sales[:, tr].astype(np.float32))

    def score(self, fc: np.ndarray) -> dict:
        return {
            "WRMSSE": self.metric.score(self.actual, fc),
            "WAPE(%)": wape(self.actual, fc),
            "편향(%)": bias_pct(self.actual, fc),
        }

    def bottom_rmsse(self, fc: np.ndarray) -> np.ndarray:
        mse = ((self.actual - fc) ** 2).mean(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.sqrt(mse / self.bottom_scale)
        return np.nan_to_num(r, nan=0.0, posinf=0.0)


def best_intermittent(scorer: FoldScorer, cls: pd.Series, fcs: dict[str, np.ndarray]) -> str:
    """간헐형·덩어리형 시계열에서 상품×매장 RMSSE 평균이 가장 낮은 간헐 모델."""
    m = cls.isin(["intermittent", "lumpy"]).values
    scores = {k: scorer.bottom_rmsse(fcs[k])[m].mean() for k in ["CrostonSBA", "TSB", "ADIDA"]}
    return min(scores, key=scores.get)
