"""데이터 진단: '판매량 ≠ 수요'를 다루는 부분.

1) 출시 전 구간: 첫 판매 전의 0은 수요가 없던 게 아니라 상품이 없던 기간이다.
2) 품절 의심 구간: 평소 꾸준히 팔리던 상품이 갑자기 오래 0이면,
   '그 길이만큼 우연히 0이 이어질 확률'을 계산해 매우 낮으면 품절로 의심한다.
   - 직전 56일(이미 품절 의심으로 표시된 날 제외)의 평균 λ와 분산으로 음이항 분포를 맞춘다.
   - 하루 0일 확률 p0, k일 연속 0일 확률 p0^k < 0.001 이면 해당 구간 전체를 표시한다.
   - 포아송보다 꼬리가 두꺼운 음이항을 써서, 원래 들쭉날쭉한 상품을 품절로 잘못 잡는 일을 줄였다.
3) 수요 패턴 분류 (Syntetos-Boylan): ADI(판매 간격 평균)와 CV²(판매량 변동성)로 4가지로 나눈다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

ADI_CUT = 1.32
CV2_CUT = 0.49
CLASS_KO = {"smooth": "꾸준형", "erratic": "들쭉날쭉형", "intermittent": "간헐형", "lumpy": "덩어리형"}


@njit(cache=True)
def _stockout_mask_one(y, window, p_thresh, min_run):
    n = y.shape[0]
    mask = np.zeros(n, dtype=np.bool_)
    first = -1
    for i in range(n):
        if y[i] > 0:
            first = i
            break
    if first < 0:
        return mask
    t = first
    while t < n:
        if y[t] != 0:
            t += 1
            continue
        s = t
        while t < n and y[t] == 0:
            t += 1
        k = t - s
        if k < min_run:
            continue
        # 직전 window일 통계 (품절 표시된 날 제외)
        lo = max(first, s - window)
        cnt = 0
        sm = 0.0
        sq = 0.0
        for j in range(lo, s):
            if not mask[j]:
                cnt += 1
                sm += y[j]
                sq += y[j] * y[j]
        if cnt < 14:
            continue
        lam = sm / cnt
        if lam <= 0:
            continue
        var = sq / cnt - lam * lam
        if var > lam * 1.0001:
            r = lam * lam / (var - lam)
            p0 = (1.0 + lam / r) ** (-r)
        else:
            p0 = np.exp(-lam)
        if p0 ** k < p_thresh:
            for j in range(s, t):
                mask[j] = True
    return mask


@njit(cache=True)
def _stockout_mask_all(Y, window, p_thresh, min_run):
    out = np.zeros(Y.shape, dtype=np.bool_)
    for i in range(Y.shape[0]):
        out[i] = _stockout_mask_one(Y[i].astype(np.float64), window, p_thresh, min_run)
    return out


def stockout_mask(sales: np.ndarray, window: int = 56, p_thresh: float = 1e-3, min_run: int = 3) -> np.ndarray:
    return _stockout_mask_all(sales, window, p_thresh, min_run)


def prelaunch_mask(sales: np.ndarray) -> np.ndarray:
    """첫 판매 전 구간이면 True."""
    nz = sales > 0
    first = np.where(nz.any(1), nz.argmax(1), sales.shape[1])
    return np.arange(sales.shape[1])[None, :] < first[:, None]


def demand_class(sales: np.ndarray, last_n: int | None = 365) -> pd.DataFrame:
    """최근 last_n일(출시 후 구간만) 기준 ADI, CV², 분류."""
    Y = sales[:, -last_n:] if last_n else sales
    pre = prelaunch_mask(Y)
    rows = []
    for i in range(Y.shape[0]):
        y = Y[i][~pre[i]]
        nz = y[y > 0]
        if len(nz) < 2:
            rows.append((np.inf, np.nan, "lumpy", len(nz)))
            continue
        adi = len(y) / len(nz)
        cv2 = (nz.std() / nz.mean()) ** 2
        if adi < ADI_CUT:
            c = "smooth" if cv2 < CV2_CUT else "erratic"
        else:
            c = "intermittent" if cv2 < CV2_CUT else "lumpy"
        rows.append((adi, cv2, c, len(nz)))
    return pd.DataFrame(rows, columns=["adi", "cv2", "cls", "n_nonzero"])


def split_stockout(mask: np.ndarray, max_len: int = 28) -> tuple[np.ndarray, np.ndarray]:
    """품절 의심 구간을 길이로 나눈다: max_len일 이하 = 일시 품절 의심, 초과 = 장기 공백(진열 제외·판매 중단 의심)."""
    short = np.zeros_like(mask)
    for i in np.where(mask.any(1))[0]:
        d = np.diff(np.r_[0, mask[i].astype(np.int8), 0])
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if b - a <= max_len:
                short[i, a:b] = True
    return short, mask & ~short
