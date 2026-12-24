"""핵심 로직 테스트: 지표, 미래 정보 차단, 품절 탐지, 재고 시뮬레이션."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfi.data import M5  # noqa: E402
from dfi.diagnostics import demand_class, stockout_mask  # noqa: E402
from dfi.features import assert_no_future, build_frame  # noqa: E402
from dfi.inventory import simulate  # noqa: E402
from dfi.metrics import STATE_LEVELS, WRMSSE, build_hierarchy, rmsse_scale  # noqa: E402


def toy_m5(n=6, T=300, seed=0):
    rng = np.random.default_rng(seed)
    ids = pd.DataFrame({
        "item_id": [f"FOODS_1_{i:03d}" for i in range(n)], "dept_id": ["FOODS_1"] * n,
        "cat_id": ["FOODS"] * n, "store_id": ["CA_1", "CA_2"] * (n // 2), "state_id": ["CA"] * n})
    sales = rng.poisson(3, size=(n, T)).astype(np.int16)
    price = np.full((n, T), 2.0, dtype=np.float32)
    dates = pd.date_range("2015-01-01", periods=T)
    cal = pd.DataFrame({"date": dates, "event_name_1": None, "event_type_1": None, "snap_CA": 0})
    cal.loc[50, ["event_name_1", "event_type_1"]] = ["Christmas", "National"]
    return M5(ids, sales, price, cal)


def test_wrmsse_perfect_forecast_is_zero():
    m = toy_m5()
    h = build_hierarchy(m.ids, STATE_LEVELS)
    met = WRMSSE(h, m.sales[:, :200], m.price[:, :200])
    act = m.sales[:, 200:228]
    assert met.score(act, act) == pytest.approx(0.0)
    assert met.score(act, act + 1) > 0


def test_scale_ignores_prelaunch_zeros():
    y = np.array([[0, 0, 0, 0, 2, 4, 2, 4]], dtype=float)
    # 첫 판매(인덱스 4) 이후 차분: 2, -2, 2 → 제곱 평균 4
    assert rmsse_scale(y)[0] == pytest.approx(4.0)


def test_features_do_not_use_future_sales():
    m = toy_m5()
    end = 250
    days = np.arange(end, end + 7)
    a = build_frame(m, end, days, min_lag=7)
    m.sales[:, end:] = 999          # 미래 판매량을 바꿔도
    b = build_frame(m, end, days, min_lag=7)
    pd.testing.assert_frame_equal(a, b)  # 특성은 똑같아야 한다
    assert_no_future(a)
    with pytest.raises(AssertionError):  # 최소 시차보다 먼 날을 예측하려 하면 막힌다
        assert_no_future(build_frame(m, end, np.arange(end + 7, end + 8), min_lag=7))


def test_stockout_detects_abnormal_zero_run_only():
    rng = np.random.default_rng(1)
    busy = rng.poisson(20, 200).astype(float)
    busy[150:160] = 0                      # 하루 20개 팔리던 상품의 10일 연속 0
    slow = rng.poisson(0.3, 200).astype(float)
    slow[150:160] = 0                      # 원래 거의 안 팔리는 상품의 10일 0
    m = stockout_mask(np.vstack([busy, slow]))
    assert m[0, 150:160].all()
    assert not m[1, 150:160].any()


def test_demand_class_labels():
    smooth = np.full((1, 365), 5)
    inter = np.zeros((1, 365))
    inter[0, ::5] = 3
    dc = demand_class(np.vstack([smooth, inter]), 365)
    assert list(dc.cls) == ["smooth", "intermittent"]


def test_inventory_perfect_forecast_and_monotone_safety_stock():
    rng = np.random.default_rng(2)
    d = rng.poisson(5, size=(50, 28)).astype(float)
    price = np.ones(50)
    perfect = simulate(d, d, np.zeros(50), price, 0.99)
    assert perfect.fill_rate > 0.99
    fc = np.full_like(d, 5.0)
    sig = np.full(50, 2.2)
    lo, hi = simulate(fc, d, sig, price, 0.6), simulate(fc, d, sig, price, 0.98)
    assert hi.fill_rate > lo.fill_rate and hi.avg_inv_value > lo.avg_inv_value
