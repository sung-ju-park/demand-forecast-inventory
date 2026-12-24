"""M5 데이터를 불러와 분석하기 쉬운 배열 형태로 바꾼다.

- 판매량: (시계열 수, 일수) 크기의 정수 배열
- 가격: 같은 크기의 실수 배열 (판매하지 않던 기간은 NaN)
- 달력: 날짜별 요일·행사·SNAP 정보

원본 CSV는 data/m5/ 아래에 둔다 (scripts/00_get_data.py 참고).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "m5"
CACHE = ROOT / "data" / "cache"

N_DAYS = 1969          # d_1 ~ d_1969 (2011-01-29 ~ 2016-06-19)
ID_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


@dataclass
class M5:
    ids: pd.DataFrame          # 시계열별 item/dept/cat/store/state
    sales: np.ndarray          # (n_series, N_DAYS) int16
    price: np.ndarray          # (n_series, N_DAYS) float32, 판매 전 기간은 NaN
    calendar: pd.DataFrame     # 날짜별 정보, index = 0..N_DAYS-1

    def subset(self, mask: np.ndarray) -> "M5":
        return M5(self.ids[mask].reset_index(drop=True), self.sales[mask],
                  self.price[mask], self.calendar)


def _build_cache() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(RAW / "sales_train_evaluation.csv")
    te = pd.read_csv(RAW / "sales_test_evaluation.csv")
    assert (tr["item_id"].values == te["item_id"].values).all()
    assert (tr["store_id"].values == te["store_id"].values).all()
    ids = tr[ID_COLS].copy()
    day_cols_tr = [f"d_{i}" for i in range(1, 1942)]
    day_cols_te = [f"d_{i}" for i in range(1942, N_DAYS + 1)]
    sales = np.concatenate([tr[day_cols_tr].values, te[day_cols_te].values], axis=1).astype(np.int16)

    cal = pd.read_csv(RAW / "calendar.csv", parse_dates=["date"])
    cal = cal.iloc[:N_DAYS].reset_index(drop=True)

    # 주 단위 가격을 일 단위로 펼친다
    pr = pd.read_csv(RAW / "sell_prices.csv")
    key = ids["store_id"] + "|" + ids["item_id"]
    row_of = pd.Series(np.arange(len(ids)), index=key.values)
    weeks = np.sort(cal["wm_yr_wk"].unique())
    col_of = pd.Series(np.arange(len(weeks)), index=weeks)
    wk_price = np.full((len(ids), len(weeks)), np.nan, dtype=np.float32)
    r = row_of.reindex((pr["store_id"] + "|" + pr["item_id"]).values).values
    c = col_of.reindex(pr["wm_yr_wk"].values).values
    ok = ~(np.isnan(r) | np.isnan(c))
    wk_price[r[ok].astype(int), c[ok].astype(int)] = pr["sell_price"].values[ok]
    day_week_col = col_of.reindex(cal["wm_yr_wk"].values).values.astype(int)
    price = wk_price[:, day_week_col]

    ids.to_parquet(CACHE / "ids.parquet")
    cal.to_parquet(CACHE / "calendar.parquet")
    np.save(CACHE / "sales.npy", sales)
    np.save(CACHE / "price.npy", price)


def load_m5() -> M5:
    if not (CACHE / "sales.npy").exists():
        _build_cache()
    return M5(
        ids=pd.read_parquet(CACHE / "ids.parquet"),
        sales=np.load(CACHE / "sales.npy"),
        price=np.load(CACHE / "price.npy"),
        calendar=pd.read_parquet(CACHE / "calendar.parquet"),
    )


def load_ca() -> M5:
    """캘리포니아 4개 매장(CA_1~CA_4) 12,196개 시계열."""
    m5 = load_m5()
    return m5.subset((m5.ids["state_id"] == "CA").values)


# 백테스트 구간: (학습 마지막 날 index, 예측 시작 index) — index는 0부터 (d_1 = 0)
# fold3 = M5 공식 평가 구간(d_1942~d_1969)
HORIZON = 28
FOLDS = {
    "fold1": 1885,   # 학습 d_1~d_1885, 예측 d_1886~d_1913
    "fold2": 1913,   # 학습 d_1~d_1913, 예측 d_1914~d_1941 (M5 검증 구간)
    "fold3": 1941,   # 학습 d_1~d_1941, 예측 d_1942~d_1969 (M5 최종 평가 구간)
}


def fold_slices(fold: str) -> tuple[slice, slice]:
    end = FOLDS[fold]
    return slice(0, end), slice(end, end + HORIZON)
