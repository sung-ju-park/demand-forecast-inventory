"""LightGBM용 특성(feature) 만들기.

핵심 원칙: 예측 시점에 알 수 없는 정보는 쓰지 않는다.
  - 학습 마지막 날(end) 이후의 판매량은 NaN으로 지운 배열에서만 특성을 만든다.
  - '최소 시차(min_lag)'가 L인 모델은 L일 이전 판매량만 본다. 그래서 예측 기간 앞쪽 L일만 담당한다.
    (min_lag=28 모델 하나로 28일 전체를 예측할 수도 있고, 7/14/28일 모델 세 개로 나눌 수도 있다.)
  - 가격과 달력(요일·행사·SNAP)은 미리 정해진 계획 정보로 보고 미래 값도 쓴다 (M5 대회 규칙과 같음).
  - 쓰인 특성 값에 NaN(=미래 판매량)이 섞이면 assert로 멈춘다 (tests/test_no_leakage.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import M5


def _cumsum0(Y: np.ndarray) -> np.ndarray:
    return np.concatenate([np.zeros((Y.shape[0], 1)), np.cumsum(Y, axis=1)], axis=1)


def _shift(Y: np.ndarray, L: int) -> np.ndarray:
    out = np.full(Y.shape, np.nan, dtype=np.float32)
    out[:, L:] = Y[:, :-L]
    return out


def _roll_mean_shifted(cs: np.ndarray, L: int, w: int, n: int) -> np.ndarray:
    """day t 에서 [t-L-w+1, t-L] 구간 평균. cs는 NaN 포함 누적합."""
    t = np.arange(n)
    hi = t - L + 1
    lo = hi - w
    ok = lo >= 0
    out = np.full((cs.shape[0], n), np.nan, dtype=np.float32)
    out[:, ok] = (cs[:, hi[ok]] - cs[:, lo[ok]]) / w
    return out


def calendar_features(cal: pd.DataFrame) -> pd.DataFrame:
    c = pd.DataFrame(index=cal.index)
    c["wday"] = cal["date"].dt.dayofweek
    c["month"] = cal["date"].dt.month
    c["mday"] = cal["date"].dt.day
    c["event_type"] = pd.factorize(cal["event_type_1"].fillna("none"), sort=True)[0]
    c["event_name"] = pd.factorize(cal["event_name_1"].fillna("none"), sort=True)[0]
    c["snap"] = cal["snap_CA"].astype(int)
    ev = cal["event_name_1"].notna().values
    idx = np.where(ev)[0]
    nxt = np.searchsorted(idx, np.arange(len(cal)))
    nxt_day = np.where(nxt < len(idx), idx[np.minimum(nxt, len(idx) - 1)], len(cal) + 30)
    c["days_to_event"] = np.minimum(nxt_day - np.arange(len(cal)), 30)
    return c


def build_frame(m5: M5, end: int, days: np.ndarray, min_lag: int,
                stockout: np.ndarray | None = None) -> pd.DataFrame:
    """days(0-based day index 배열) × 전체 시계열의 특성 표를 만든다.

    end: 학습 마지막 날 다음 index (= 예측 시작 index). end 이후 판매량은 보지 않는다.
    """
    n_series = m5.sales.shape[0]
    n_all = end + 28
    Y = np.full((n_series, n_all), np.nan, dtype=np.float32)
    Y[:, :end] = m5.sales[:, :end]
    cs = _cumsum0(Y)
    L = min_lag
    cols: dict[str, np.ndarray] = {}

    # --- 판매량 기반 (L일 이전만) ---
    for k in [0, 7, 14, 21, 28]:
        cols[f"lag_{L + k}"] = _shift(Y, L + k)[:, days]
    for w in [7, 14, 28, 56, 112]:
        cols[f"rmean_{w}"] = _roll_mean_shifted(cs, L, w, n_all)[:, days]
    sq = _cumsum0(Y ** 2)
    m28 = _roll_mean_shifted(cs, L, 28, n_all)
    v28 = _roll_mean_shifted(sq, L, 28, n_all) - m28 ** 2
    cols["rstd_28"] = np.sqrt(np.clip(v28, 0, None))[:, days]
    nzcs = _cumsum0((Y > 0).astype(np.float32) + np.where(np.isnan(Y), np.nan, 0))
    cols["nz_share_28"] = _roll_mean_shifted(nzcs, L, 28, n_all)[:, days]
    # 같은 요일 최근 4주 평균 (L 이상 떨어진 같은 요일만)
    base = ((L + 6) // 7) * 7
    cols["dow_mean_4w"] = np.mean(np.stack([_shift(Y, base + 7 * j)[:, days] for j in range(4)]), axis=0)
    # 마지막 판매 이후 경과일 (L일 전 기준)
    last_sale = np.full((n_series, n_all), np.nan, dtype=np.float32)
    ls = np.full(n_series, -1.0)
    for t in range(n_all):
        if t - L >= 0:
            yv = Y[:, t - L]
            ls = np.where(yv > 0, t - L, ls)
            last_sale[:, t] = np.where(ls >= 0, t - ls, 9999)
    cols["days_since_sale"] = np.minimum(last_sale[:, days], 400)
    if stockout is not None:
        so = np.zeros((n_series, n_all), dtype=np.float32)
        so[:, :end] = stockout[:, :end]
        so[:, end:] = np.nan
        socs = _cumsum0(so)
        cols["stockout_share_28"] = _roll_mean_shifted(socs, L, 28, n_all)[:, days]

    # --- 가격 (계획 정보) ---
    P = m5.price[:, :n_all]
    p = P[:, days]
    pmax = np.fmax.accumulate(np.nan_to_num(P, nan=0.0), axis=1)[:, days]
    cols["price"] = p
    cols["price_rel_max"] = p / np.where(pmax > 0, pmax, np.nan)
    pcs = _cumsum0(np.nan_to_num(P))
    pcnt = _cumsum0((~np.isnan(P)).astype(np.float32))
    t = days
    lo = np.maximum(t - 28, 0)
    pm28 = (pcs[:, t] - pcs[:, lo]) / np.maximum(pcnt[:, t] - pcnt[:, lo], 1)
    cols["price_rel_28"] = p / np.where(pm28 > 0, pm28, np.nan)
    p7 = P[:, np.maximum(days - 7, 0)]
    cols["price_chg_7"] = p / p7 - 1
    # 같은 매장·부서 안에서의 상대 가격
    grp = (m5.ids["store_id"] + "|" + m5.ids["dept_id"]).values
    dfp = pd.DataFrame(p)
    gmean = dfp.groupby(grp).transform("mean").values
    cols["price_rel_dept"] = p / gmean

    # --- 달력 ---
    cf = calendar_features(m5.calendar.iloc[:n_all])
    for c in cf.columns:
        cols[c] = np.broadcast_to(cf[c].values[days][None, :], (n_series, len(days)))

    # --- 식별자 ---
    for c in ["item_id", "dept_id", "cat_id", "store_id"]:
        codes = pd.factorize(m5.ids[c], sort=True)[0]
        cols[c] = np.broadcast_to(codes[:, None], (n_series, len(days)))

    df = pd.DataFrame({k: np.asarray(v, dtype=np.float32).ravel() for k, v in cols.items()})
    for c in ["item_id", "dept_id", "cat_id", "store_id", "event_type", "event_name", "wday", "month"]:
        df[c] = df[c].astype(np.int32)
    df["_series"] = np.repeat(np.arange(n_series), len(days)).astype(np.int32)
    df["_day"] = np.tile(days, n_series).astype(np.int32)
    return df


CATEGORICAL = ["item_id", "dept_id", "cat_id", "store_id", "event_type", "event_name"]
SALES_FEATURES_PREFIX = ("lag_", "rmean_", "rstd_", "nz_share", "dow_mean", "days_since", "stockout_share")


def assert_no_future(df: pd.DataFrame) -> None:
    """판매량 기반 특성에 NaN이 있으면, 미래 판매량(지워 둔 값)을 참조했다는 뜻."""
    cols = [c for c in df.columns if c.startswith(SALES_FEATURES_PREFIX)]
    # 학습 초반(이력이 짧은 날)에는 정상적으로 NaN이 생길 수 있으므로, 예측 행에서만 호출한다.
    bad = df[cols].isna().any()
    assert not bad.any(), f"미래 정보 참조 의심: {list(bad[bad].index)}"
