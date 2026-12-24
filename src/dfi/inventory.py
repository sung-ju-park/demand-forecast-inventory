"""예측 → 발주 → 재고 시뮬레이션.

'예측이 좋아지면 재고·품절이 실제로 얼마나 달라지는가'를 보기 위한 부분이다.

정책: 주 1회 발주(R=7일), 발주 후 L=2일 뒤 입고, 목표재고(order-up-to) 방식, 품절 시 판매 손실
  - 발주일마다 목표재고 S = '앞으로 L+R일 동안의 수요'의 α 분위수
      · 평균 = 그 기간 예측 합
      · 분산 = (이전 백테스트 구간에서 실제로 나온 일별 예측오차 분산) × (L+R)   ← 예측을 못 할수록 안전재고가 커진다
      · 판매량은 0 이상 정수이므로 음이항 분포로 분위수를 구한다
  - 발주량 = max(0, S − 재고포지션(현재고 + 입고 예정))
  - 첫날 재고는 S로 채운 상태에서 시작한다 (모든 모델에 같은 규칙)
비용 가정 (results/tables/inventory_sensitivity.csv 에서 바꿔 가며 확인):
  - 보유비용: 상품 가격 × 연 25% (하루 = 25%/365)
  - 품절 손실: 못 판 수량 × 가격 × 마진 30%
한계: 실제 판매량을 수요로 쓴다. 품절이 있던 날의 진짜 수요는 알 수 없어 과소평가될 수 있다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

R, L = 7, 2


@dataclass
class SimResult:
    fill_rate: float        # 수요 중 바로 판매한 비율
    lost_units: float
    avg_inv_value: float    # 평균 재고 금액 (달러, 일평균 합)
    holding_cost: float
    lost_margin: float
    total_cost: float
    order_lines: int        # 0이 아닌 발주 건수

    def as_dict(self):
        return self.__dict__.copy()


def error_sigma(prev_fc: np.ndarray, prev_actual: np.ndarray, group: np.ndarray, k: float = 28.0) -> np.ndarray:
    """이전 구간의 일별 예측오차 표준편차를 시계열별로 구하고, 같은 그룹 평균 쪽으로 당겨서 안정화한다."""
    e2 = ((prev_fc - prev_actual) ** 2).mean(1)
    n = prev_fc.shape[1]
    out = np.empty_like(e2)
    for g in np.unique(group):
        m = group == g
        gm = e2[m].mean()
        out[m] = (n * e2[m] + k * gm) / (n + k)
    return np.sqrt(out)


def order_up_to(mu: np.ndarray, var: np.ndarray, alpha: float) -> np.ndarray:
    mu = np.maximum(mu, 0)
    np.seterr(divide="ignore", invalid="ignore")
    var = np.maximum(var, mu * 1.0001 + 1e-9)
    r = mu ** 2 / (var - mu)
    p = r / (r + mu)
    S = np.zeros_like(mu)
    pos = mu > 1e-6
    S[pos] = stats.nbinom.ppf(alpha, r[pos], p[pos])
    return S


def simulate(fc: np.ndarray, demand: np.ndarray, sigma: np.ndarray, price: np.ndarray, alpha: float,
             holding_rate: float = 0.25, margin: float = 0.30, mask: np.ndarray | None = None) -> SimResult:
    n, T = demand.shape
    F = np.concatenate([fc, fc[:, 21:21 + (R + L)]], axis=1)  # 마지막 발주가 28일 넘어 보는 부분은 같은 요일 값 재사용
    var_unit = sigma ** 2 * (R + L)

    def target(t):
        return order_up_to(F[:, t:t + L + R].sum(1), var_unit, alpha)

    on_hand = target(0)
    pipeline = np.zeros((n, T + L + 1))
    sold = np.zeros(n)
    lost = np.zeros(n)
    inv_value = np.zeros(n)
    lines = 0
    for t in range(T):
        if t > 0 and t % R == 0:
            ip = on_hand + pipeline[:, t:].sum(1)
            q = np.maximum(0, target(t) - ip)
            pipeline[:, t + L] += q
            lines += int((q > 0).sum())
        on_hand += pipeline[:, t]
        s = np.minimum(on_hand, demand[:, t])
        sold += s
        lost += demand[:, t] - s
        on_hand -= s
        inv_value += on_hand * price
    if mask is None:
        mask = np.ones(n, dtype=bool)
    dem = demand[mask].sum()
    hold = (inv_value[mask] * holding_rate / 365).sum()
    lostm = (lost[mask] * price[mask] * margin).sum()
    return SimResult(
        fill_rate=float(sold[mask].sum() / max(dem, 1)),
        lost_units=float(lost[mask].sum()),
        avg_inv_value=float(inv_value[mask].sum() / T),
        holding_cost=float(hold), lost_margin=float(lostm), total_cost=float(hold + lostm),
        order_lines=lines,
    )
