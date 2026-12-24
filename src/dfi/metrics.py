"""평가 지표.

WRMSSE는 M5 대회 공식 지표를 그대로 구현했다.
  1) 상품·매장 단위 판매량을 여러 수준(전체, 매장, 카테고리, … 상품×매장)으로 합친다.
  2) 각 합계 시계열마다 RMSSE = sqrt( 예측 기간 평균 제곱오차 / 학습 기간의 '전날 값으로 예측'한 평균 제곱오차 )
     - 분모는 첫 판매가 일어난 날부터 계산한다 (출시 전 0은 제외).
  3) 가중치 = 학습 마지막 28일의 판매 금액 비중 (수준마다 합이 1)
  4) WRMSSE = Σ(가중치 × RMSSE) / 수준 수

scripts/01_validate_metric.py 에서 공식 발표 점수(1위 0.520438, sNaive 0.847017)와 비교해 구현을 검증한다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

M5_LEVELS: list[tuple[str, ...]] = [
    (), ("state_id",), ("store_id",), ("cat_id",), ("dept_id",),
    ("state_id", "cat_id"), ("state_id", "dept_id"), ("store_id", "cat_id"), ("store_id", "dept_id"),
    ("item_id",), ("item_id", "state_id"), ("item_id", "store_id"),
]

# 한 주(state) 안에서 의미가 있는 수준만 남긴 버전 (CA 4개 매장용)
STATE_LEVELS: list[tuple[str, ...]] = [
    (), ("store_id",), ("cat_id",), ("dept_id",),
    ("store_id", "cat_id"), ("store_id", "dept_id"),
    ("item_id",), ("item_id", "store_id"),
]

LEVEL_NAMES_KO = {
    (): "전체", ("state_id",): "주", ("store_id",): "매장", ("cat_id",): "카테고리", ("dept_id",): "부서",
    ("state_id", "cat_id"): "주×카테고리", ("state_id", "dept_id"): "주×부서",
    ("store_id", "cat_id"): "매장×카테고리", ("store_id", "dept_id"): "매장×부서",
    ("item_id",): "상품", ("item_id", "state_id"): "상품×주", ("item_id", "store_id"): "상품×매장",
}


@dataclass
class Hierarchy:
    S: sp.csr_matrix              # (n_agg, n_series) 0/1 합산 행렬
    level_of_row: np.ndarray      # 각 합계 시계열이 속한 수준 번호
    labels: pd.DataFrame          # level, key
    levels: list[tuple[str, ...]]


def build_hierarchy(ids: pd.DataFrame, levels: list[tuple[str, ...]]) -> Hierarchy:
    blocks, lvl, labs = [], [], []
    n = len(ids)
    for li, cols in enumerate(levels):
        if cols:
            key = ids[list(cols)].astype(str).agg("|".join, axis=1)
        else:
            key = pd.Series(["total"] * n)
        codes, uniq = pd.factorize(key, sort=True)
        m = sp.csr_matrix((np.ones(n, dtype=np.float32), (codes, np.arange(n))), shape=(len(uniq), n))
        blocks.append(m)
        lvl.append(np.full(len(uniq), li))
        labs.append(pd.DataFrame({"level": li, "key": uniq}))
    return Hierarchy(sp.vstack(blocks).tocsr(), np.concatenate(lvl), pd.concat(labs, ignore_index=True), levels)


def rmsse_scale(train: np.ndarray) -> np.ndarray:
    """첫 판매일 이후 1일 차분 제곱의 평균. train: (n, T)"""
    nz = train != 0
    first = np.where(nz.any(1), nz.argmax(1), train.shape[1] - 1)
    d2 = np.diff(train, axis=1) ** 2
    t = np.arange(1, train.shape[1])[None, :]
    valid = t > first[:, None]
    cnt = valid.sum(1)
    scale = (d2 * valid).sum(1) / np.maximum(cnt, 1)
    return scale


class WRMSSE:
    """학습 데이터와 가격으로 분모·가중치를 미리 계산해 두고, 여러 예측을 빠르게 채점한다."""

    def __init__(self, hier: Hierarchy, train_bottom: np.ndarray, price_bottom: np.ndarray,
                 weight_window: int = 28):
        self.h = hier
        S = hier.S
        tr = train_bottom.astype(np.float32)
        agg_train = (S @ tr)
        self.scale = rmsse_scale(agg_train)
        dollars = np.nansum(tr[:, -weight_window:] * np.nan_to_num(price_bottom[:, -weight_window:]), axis=1)
        agg_d = S @ dollars
        w = np.zeros_like(agg_d)
        for li in range(len(hier.levels)):
            m = hier.level_of_row == li
            w[m] = agg_d[m] / agg_d[m].sum()
        self.weight = w
        self.n_levels = len(hier.levels)

    def rmsse(self, actual_bottom: np.ndarray, fcst_bottom: np.ndarray) -> np.ndarray:
        S = self.h.S
        err = S @ (actual_bottom.astype(np.float32) - fcst_bottom.astype(np.float32))
        mse = (err ** 2).mean(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.sqrt(mse / self.scale)
        r[~np.isfinite(r)] = 0.0
        return r

    def score(self, actual_bottom: np.ndarray, fcst_bottom: np.ndarray) -> float:
        return float((self.weight * self.rmsse(actual_bottom, fcst_bottom)).sum() / self.n_levels)

    def by_level(self, actual_bottom: np.ndarray, fcst_bottom: np.ndarray) -> pd.Series:
        r = self.rmsse(actual_bottom, fcst_bottom) * self.weight
        out = {}
        for li, cols in enumerate(self.h.levels):
            out[LEVEL_NAMES_KO.get(cols, str(cols))] = float(r[self.h.level_of_row == li].sum())
        s = pd.Series(out)
        s["평균(WRMSSE)"] = s.mean()
        return s


# ---- 현업에서 함께 보는 단순 지표 -------------------------------------------------

def bias_pct(actual: np.ndarray, fcst: np.ndarray) -> float:
    """총 예측량이 실제보다 몇 % 많은가 (+면 과대예측 → 재고 과잉 경향)."""
    return float((fcst.sum() - actual.sum()) / max(actual.sum(), 1) * 100)


def wape(actual: np.ndarray, fcst: np.ndarray) -> float:
    """절대오차 합 / 실제 합 (%). 0이 많은 데이터에서도 계산이 된다."""
    return float(np.abs(fcst - actual).sum() / max(actual.sum(), 1) * 100)


def mape_defined_share(actual: np.ndarray) -> float:
    """MAPE를 계산할 수 있는(실제값이 0이 아닌) 칸의 비율 (%)."""
    return float((actual != 0).mean() * 100)
