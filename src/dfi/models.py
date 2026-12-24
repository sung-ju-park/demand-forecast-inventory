"""예측 모델 모음. 모두 (n_series, 28) 배열을 돌려준다.

단계별로 쌓는다 (FVA: 각 단계가 앞 단계보다 정말 나아졌는지 확인하기 위해).
  0단계  Naive              : 어제 판매량을 그대로
  1단계  sNaive             : 지난주 같은 요일 판매량
         요일평균(4주)       : 최근 4주 같은 요일 평균 — 현업 엑셀에서 흔히 쓰는 방식
  2단계  통계 모델           : ETS, Croston(SBA), TSB, ADIDA  (statsforecast)
         패턴별 선택         : 꾸준형·들쭉날쭉형 → ETS, 간헐형·덩어리형 → 이전 구간에서 더 잘 맞은 간헐 모델
  3단계  LightGBM 글로벌 모델 (features.py, lgbm.py)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

H = 28


def naive(train: np.ndarray) -> np.ndarray:
    return np.repeat(train[:, -1:], H, axis=1).astype(np.float32)


def snaive(train: np.ndarray) -> np.ndarray:
    return np.tile(train[:, -7:], 4).astype(np.float32)


def weekday_mean(train: np.ndarray, weeks: int = 4) -> np.ndarray:
    blk = train[:, -7 * weeks:].reshape(train.shape[0], weeks, 7).mean(1)
    return np.tile(blk, 4).astype(np.float32)


def moving_average(train: np.ndarray, window: int = 28) -> np.ndarray:
    return np.repeat(train[:, -window:].mean(1, keepdims=True), H, axis=1).astype(np.float32)


def stats_models(train: np.ndarray, history_days: int = 730, n_jobs: int = 2) -> dict[str, np.ndarray]:
    """statsforecast로 통계 모델을 한 번에 적합. 출시 전 0은 잘라 낸다."""
    from statsforecast import StatsForecast
    from statsforecast.models import ADIDA, TSB, AutoETS, CrostonSBA

    Y = train[:, -history_days:].astype(np.float32)
    nz = Y > 0
    first = np.where(nz.any(1), nz.argmax(1), Y.shape[1] - 1)
    first = np.minimum(first, Y.shape[1] - 28)  # 최소 28일은 남긴다
    uid, ds, yv = [], [], []
    for i in range(Y.shape[0]):
        y = Y[i, first[i]:]
        uid.append(np.full(len(y), i))
        ds.append(np.arange(first[i], Y.shape[1]))
        yv.append(y)
    df = pd.DataFrame({"unique_id": np.concatenate(uid), "ds": np.concatenate(ds), "y": np.concatenate(yv)})
    sf = StatsForecast(
        models=[AutoETS(season_length=7, alias="ETS"), CrostonSBA(alias="CrostonSBA"),
                TSB(alpha_d=0.1, alpha_p=0.1, alias="TSB"), ADIDA(alias="ADIDA")],
        freq=1, n_jobs=n_jobs)
    fc = sf.forecast(df=df, h=H)
    fc = fc.sort_values(["unique_id", "ds"])
    out = {}
    for name in ["ETS", "CrostonSBA", "TSB", "ADIDA"]:
        out[name] = np.clip(fc[name].values.reshape(Y.shape[0], H), 0, None).astype(np.float32)
    return out


def pattern_select(cls: pd.Series, fcs: dict[str, np.ndarray], intermittent_model: str) -> np.ndarray:
    """수요 패턴에 따라 모델을 고른다."""
    smooth_like = cls.isin(["smooth", "erratic"]).values
    return np.where(smooth_like[:, None], fcs["ETS"], fcs[intermittent_model]).astype(np.float32)


def weekday_index(train: np.ndarray, groups: np.ndarray, weeks: int = 8) -> np.ndarray:
    """매장×부서 단위로 '요일별 판매 비율'을 구한다 (평균 1). 간헐형 상품은 혼자서는 요일 패턴을
    추정할 수 없으므로, 같은 매장·같은 부서 상품을 합친 패턴을 빌려 쓴다."""
    X = train[:, -7 * weeks:].astype(np.float64)
    idx = np.ones((train.shape[0], 7))
    # 마지막 날 다음날이 예측 1일차. 예측 h일차의 요일 위치 = h % 7 (마지막 7일 블록 기준)
    for g in np.unique(groups):
        m = groups == g
        tot = X[m].sum(0).reshape(weeks, 7).sum(0)
        if tot.sum() > 0:
            idx[m] = tot / tot.mean()
    return idx


def reseasonalize(level_fc: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """평평한 예측(간헐 모델)에 요일 지수를 곱한다. 28일 합계는 그대로 유지된다."""
    return (level_fc * np.tile(idx, 4)).astype(np.float32)
