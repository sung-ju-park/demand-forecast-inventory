"""M5 대회 상위 팀의 실제 제출 예측을 불러온다 (최종 평가 구간 d_1942~d_1969).

출처: github.com/Nixtla/m5-forecasts (대회 주최 측이 공개한 상위 50팀 제출물을 모아 둔 저장소)
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT

SUB_DIR = ROOT / "data" / "submissions"


def load_submission(name: str, ids: pd.DataFrame) -> np.ndarray:
    """ids 순서에 맞춘 (n_series, 28) 예측 배열."""
    path = SUB_DIR / f"{name}.zip"
    with zipfile.ZipFile(path) as z:
        csv = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(csv) as f:
            df = pd.read_csv(f)
    df = df[df["id"].str.endswith("_evaluation")]
    df = df.set_index("id")
    key = ids["item_id"] + "_" + ids["store_id"] + "_evaluation"
    arr = df.reindex(key.values)[[f"F{i}" for i in range(1, 29)]].values.astype(np.float32)
    assert not np.isnan(arr).any(), f"{name}: 누락된 시계열"
    return arr
