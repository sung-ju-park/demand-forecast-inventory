"""3단계: LightGBM 글로벌 모델.

- 12,196개 시계열을 모델 하나로 함께 학습한다 (상품끼리 패턴을 나눠 배운다).
- 목적함수는 Tweedie: 0이 많고 가끔 크게 팔리는 판매량 분포에 맞다.
- 예측 기간을 1~7일 / 8~14일 / 15~28일로 나눠, 구간마다 '그 구간에서 쓸 수 있는 가장 최근 판매량'까지 쓰는
  모델을 따로 학습한다 (horizon별 직접 예측). 앞쪽 날짜일수록 최근 정보를 더 쓸 수 있기 때문이다.
- 학습에서 빼는 행: 출시 전 구간, (옵션) 품절 의심 구간
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import M5
from .diagnostics import prelaunch_mask
from .features import CATEGORICAL, assert_no_future, build_frame

PARAMS = dict(
    objective="tweedie", tweedie_variance_power=1.1, learning_rate=0.08,
    num_leaves=127, min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.7,
    bagging_freq=1, lambda_l2=1.0, max_bin=127, num_threads=2, verbose=-1, seed=42,
)
BUCKETS = [(7, 0, 7), (14, 7, 14), (28, 14, 28)]   # (min_lag, h_start, h_end)


def fit_predict(m5: M5, end: int, train_days: int = 548, rounds: int = 400,
                stockout: np.ndarray | None = None, drop_stockout: bool = False,
                drop_mask: np.ndarray | None = None,
                buckets=BUCKETS, return_models: bool = False, log=print,
                eval_iters: tuple[int, ...] | None = None, params: dict | None = None):
    """eval_iters를 주면 {반복횟수: 예측} 딕셔너리를 돌려준다 (반복 횟수 튜닝용)."""
    n = m5.sales.shape[0]
    iters = eval_iters or (rounds,)
    fcs = {it: np.zeros((n, 28), dtype=np.float32) for it in iters}
    prm = {**PARAMS, **(params or {})}
    days_tr = np.arange(end - train_days, end)
    pre = prelaunch_mask(m5.sales[:, :end])[:, days_tr].ravel()
    y = m5.sales[:, days_tr].astype(np.float32).ravel()
    keep = ~pre
    if drop_stockout and stockout is not None:
        keep &= ~stockout[:, days_tr].ravel()
    if drop_mask is not None:
        keep &= ~drop_mask[:, days_tr].ravel()
    models = {}
    for min_lag, h0, h1 in buckets:
        t0 = time.time()
        X = build_frame(m5, end, days_tr, min_lag, stockout)
        feats = [c for c in X.columns if not c.startswith("_")]
        ds = lgb.Dataset(X.loc[keep, feats], label=y[keep], categorical_feature=CATEGORICAL, free_raw_data=True)
        del X
        booster = lgb.train(prm, ds, num_boost_round=max(iters))
        del ds
        days_te = np.arange(end + h0, end + h1)
        Xt = build_frame(m5, end, days_te, min_lag, stockout)
        assert_no_future(Xt)
        for it in iters:
            p = booster.predict(Xt[feats], num_iteration=it).reshape(n, len(days_te))
            fcs[it][:, h0:h1] = np.clip(p, 0, None)
        models[min_lag] = booster
        log(f"  bucket lag{min_lag}: {time.time() - t0:.0f}s")
    out = fcs if eval_iters else fcs[rounds]
    return (out, models) if return_models else out
