"""docs/index.html 대시보드를 만든다 (GitHub Pages로 바로 열 수 있는 정적 파일 하나)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfi.backtest import load_fc  # noqa: E402
from dfi.data import FOLDS, ROOT, fold_slices, load_ca  # noqa: E402
from dfi.diagnostics import CLASS_KO, demand_class, stockout_mask  # noqa: E402
from dfi.inventory import L, R, error_sigma, order_up_to  # noqa: E402
from dfi.labels import EVENT_KO  # noqa: E402

TAB = ROOT / "results/tables"
DEPT_KO = {"FOODS_1": "식품 · 1부서", "FOODS_2": "식품 · 2부서", "FOODS_3": "식품 · 3부서",
           "HOBBIES_1": "취미용품 · 1부서", "HOBBIES_2": "취미용품 · 2부서",
           "HOUSEHOLD_1": "생활용품 · 1부서", "HOUSEHOLD_2": "생활용품 · 2부서"}
FC_MODELS = [
    {"key": "LightGBM", "label": "LightGBM", "color": "#257de0"},
    {"key": "StatPattern", "label": "통계모델 패턴별 선택", "color": "#00b894"},
    {"key": "sNaive", "label": "지난주 같은 요일", "color": "#f47230", "dash": "dot"},
    {"key": "YJ_STU", "label": "M5 대회 1위", "color": "#6a4ce2", "dash": "dash"},
]
INV_COLORS = {"sNaive": "#f47230", "WeekdayMean4": "#f2a600", "ETS": "#ee7fac", "StatPattern": "#00b894", "LightGBM": "#257de0",
              "LightGBM_drop_short": "#008a17"}


def spans(mask_row, offset):
    d = np.diff(np.r_[0, mask_row.astype(int), 0])
    return [[int(a + offset), int(b + offset - 1) + 1] for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0])]


def main():
    ca = load_ca()
    end = FOLDS["fold3"]
    tr, te = fold_slices("fold3")
    h0 = end - 112
    so_all = stockout_mask(ca.sales[:, :te.stop])         # 화면 표시용 (예측 기간은 사후 표시)
    so_train = np.load(ROOT / "data/cache/stockout_fold3.npy")
    dc = demand_class(ca.sales[:, :end], 365)
    fcs = {m["key"]: (np.load(ROOT / "results/forecasts/fold3_YJ_STU.npy") if m["key"] == "YJ_STU"
                      else load_fc("fold3", m["key"])) for m in FC_MODELS}

    # 상품 묶음 고르기
    vol = ca.sales[:, end - 28:end].sum(1)
    rng = np.random.default_rng(7)
    groups = {"top": list(np.argsort(-vol)[:30])}
    so_recent = so_all[:, h0:te.stop].sum(1)
    cand = np.where((so_recent >= 3) & (so_recent <= 60) & (vol > 0))[0]
    groups["stockout"] = list(cand[np.argsort(-vol[cand])][:30])
    for c in ["intermittent", "lumpy"]:
        cc = np.where((dc.cls.values == c) & (vol > 0))[0]
        groups[c] = list(rng.choice(cc, 25, replace=False))
    members = sorted(set(i for g in groups.values() for i in g))

    # 첫 발주 목표재고 (LightGBM 예측 + 이전 구간 오차)
    prev_actual = ca.sales[:, fold_slices("fold2")[1]].astype(float)
    v = ca.sales[:, end - 28:end].mean(1)
    vbin = np.digitize(v, np.quantile(v, [0.25, 0.5, 0.75]))
    grp = np.char.add(dc.cls.values.astype(str), vbin.astype(str))
    sig = error_sigma(load_fc("fold2", "LightGBM"), prev_actual, grp)
    mu = load_fc("fold3", "LightGBM")[:, :L + R].sum(1).astype(float)
    S = order_up_to(mu, sig ** 2 * (L + R), 0.95)
    price = ca.price[:, end - 1]

    series = []
    for i in members:
        series.append({
            "i": int(i), "item": ca.ids.item_id[i], "store": ca.ids.store_id[i],
            "dept_ko": DEPT_KO[ca.ids.dept_id[i]], "cls_ko": CLASS_KO[dc.cls[i]],
            "adi": None if not np.isfinite(dc.adi[i]) else round(float(dc.adi[i]), 2),
            "cv2": None if not np.isfinite(dc.cv2[i]) else round(float(dc.cv2[i]), 2),
            "price": round(float(np.nan_to_num(price[i])), 2),
            "so_days": int(so_train[i, end - 365:end].sum()),
            "h0": int(h0), "hist": ca.sales[i, h0:end].astype(int).tolist(),
            "test": ca.sales[i, te].astype(int).tolist(),
            "so": spans(so_all[i, h0:te.stop], h0),
            "fc": {k: [round(float(x), 2) for x in f[i]] for k, f in fcs.items()},
            "fc_sum": float(fcs["LightGBM"][i].sum()), "act_sum": float(ca.sales[i, te].sum()),
            "order": {"S": float(S[i]), "mu": round(float(mu[i]), 2)},
            "groups": [g for g, lst in groups.items() if i in lst],
        })

    lad = pd.read_csv(TAB / "model_ladder.csv")
    ladder = [{"stage": r["단계"], "name": r["모델"], "key": r["key"], "w1": r["fold1 WRMSSE"], "w2": r["fold2 WRMSSE"],
               "w3": r["fold3 WRMSSE"], "avg": r["평가 WRMSSE(fold2·3 평균)"],
               "fva": r["FVA: 지난주 같은 요일 대비 개선(%)"], "wape": r["WAPE(%) 평균"], "bias": r["편향(%) 평균"],
               "color": "#257de0" if r["단계"].startswith("3") else "#a7aeb8"} for _, r in lad.iterrows()]
    vt = pd.read_csv(TAB / "vs_m5_top.csv")
    vs_top = [{"name": r["예측"], "w": r["WRMSSE"], "gap": 0 if k == 0 else r["1위 대비 차이(%)"], "bias": r["편향(%)"],
               "mine": "이 프로젝트" in r["예측"]} for k, r in vt.iterrows()]
    for r in vs_top:
        if "LightGBM + " in r["name"]:
            r["name"] = r["name"].replace("(참고) ", "").replace("(이 프로젝트)", "(이 프로젝트, 참고용)")

    cur = pd.read_csv(TAB / "inventory_curve.csv")
    summ = pd.read_csv(TAB / "inventory_summary.csv")
    labels = dict(zip(cur.model, cur["모델"]))
    curves = []
    for key in INV_COLORS:
        d = cur[cur.model == key].groupby("alpha")[["fill_rate", "avg_inv_value"]].mean().reset_index()
        curves.append({"key": key, "label": labels[key], "color": INV_COLORS[key], "alpha": d.alpha.tolist(),
                       "fill": d.fill_rate.round(4).tolist(), "inv": d.avg_inv_value.round(0).tolist()})
    inv_tab = []
    for key in INV_COLORS:
        r = summ[summ["모델"] == labels[key]].iloc[0]
        inv95 = np.mean([r["fold2 채움률95% 재고금액($)"], r["fold3 채움률95% 재고금액($)"]])
        inv_tab.append({"key": key, "label": labels[key], "inv95": inv95,
                        "save": np.mean([r["fold2 재고 절감(% vs 지난주 같은 요일)"], r["fold3 재고 절감(% vs 지난주 같은 요일)"]])})
    rule = [t for t in inv_tab if t["key"] == "WeekdayMean4"][0]["inv95"]
    for t in inv_tab:
        t["vs_rule"] = (t["inv95"] / rule - 1) * 100
    best = [t for t in inv_tab if t["key"] == "LightGBM"][0]
    sr = summ.set_index("모델")
    nostock = np.mean([(1 - sr.loc[labels["LightGBM"], f"{f} 품절의심 제외 채움률95% 재고금액($)"]
                        / sr.loc[labels["WeekdayMean4"], f"{f} 품절의심 제외 채움률95% 재고금액($)"]) * 100 for f in ["fold2", "fold3"]])
    drop = [t for t in inv_tab if t["key"] == "LightGBM_drop_short"][0]
    inv = {"curves": curves, "table": inv_tab, "xmin": 80,
           "sub": f"예측 방법만 바꾸고 발주 규칙은 똑같이 두었습니다(주 1회 발주, {L}일 뒤 입고, 품절 시 판매 손실). "
                  f"목표 분위수를 50%~99%로 바꿔 가며 점을 찍었고, 아래·오른쪽에 있을수록 같은 재고로 더 많이 팔았다는 뜻입니다. "
                  f"채움률 95%를 맞출 때 LightGBM은 현업에서 흔히 쓰는 '최근 4주 같은 요일 평균'보다 평균 재고 금액이 {-best['vs_rule']:.1f}% 적었습니다. "
                  f"일시 품절 구간을 빼고 학습한 LightGBM은 판매량 기준 오차(WRMSSE)는 더 나빴는데도 재고가 {-drop['vs_rule']:.1f}% 적게 들어 가장 적었습니다. "
                  f"두 LightGBM의 차이는 1~2%로 크지 않지만, 비용 가정 9가지 × 2구간에서 한 번도 뒤집히지 않았습니다.",
           "note": "fold2·fold3 두 구간 평균, 캘리포니아 4개 매장 12,196개 상품×매장 합계. 재고 금액은 하루 평균 보유 재고 × 판매 가격. "
                   "안전재고는 바로 이전 구간에서 실제로 나온 예측오차로 정해서, 시뮬레이션 구간의 정답은 발주 계산에 쓰지 않았습니다. "
                   f"주의: 평가 기간에 품절이 의심된 상품을 빼고 다시 계산하면 LightGBM의 재고 절감은 현업식 규칙 대비 약 {nostock:.1f}%로 줄어듭니다. "
                   "실제 매장에서 품절로 판매가 멈춘 기간에도 시뮬레이션 속 매장에는 재고가 남아 있게 되는데, 판매가 멈춘 것을 빨리 알아채는 모델이 그만큼 유리해지기 때문입니다."}

    ev = pd.read_csv(TAB / "event_lift.csv")
    piv = ev.pivot_table(index="행사", columns="카테고리", values="판매 변화(%)")
    piv = piv.reindex(piv["FOODS"].abs().sort_values(ascending=False).index)[:12]
    events = [{"name": EVENT_KO.get(k, k), **{c: float(piv.loc[k, c]) for c in piv.columns}} for k in piv.index]

    shap = pd.read_csv(TAB / "shap_groups.csv", index_col=0).iloc[:, 0]
    snap = pd.read_csv(TAB / "snap_lift.csv").set_index("카테고리").iloc[:, 0]
    pdp = pd.read_csv(TAB / "price_drops.csv").set_index("카테고리")
    cat_ko = {"FOODS": "식품", "HOUSEHOLD": "생활용품", "HOBBIES": "취미용품"}
    snap_rows = [{"k": cat_ko[c], "snap": float(snap[c]), "pshare": float(pdp.loc[c, "가격 5% 이상 인하된 주 비율(%)"]),
                  "plift": float(pdp.loc[c, "인하 주 판매 변화(%, 중앙값)"])} for c in ["FOODS", "HOUSEHOLD", "HOBBIES"]]

    w = lad.set_index("key")["평가 WRMSSE(fold2·3 평균)"]
    win = vt.iloc[0]["WRMSSE"]
    mine3 = lad.set_index("key").loc["LightGBM", "fold3 WRMSSE"]
    facts = [
        {"v": "12,196개", "k": "상품×매장, 28일 예측"},
        {"v": f"{(1 - w['LightGBM'] / w['WeekdayMean4']) * 100:.0f}%", "k": "현업식 규칙(최근 4주 같은 요일 평균)보다 오차 감소"},
        {"v": f"{nostock:.1f}~{-best['vs_rule']:.1f}%", "k": "같은 채움률(95%)에 필요한 재고 감소 (현업식 규칙 대비)"},
        {"v": f"{(mine3 / win - 1) * 100:+.1f}%", "k": "M5 대회 1위 대비 오차 (같은 기준)"},
    ]
    data = {"facts": facts, "series": series, "fc_models": FC_MODELS, "fc_default": ["LightGBM", "sNaive"],
            "test0": int(end), "cover_days": L + R, "inv": inv, "ladder": ladder, "winner_w": float(win),
            "vs_top": vs_top, "events": events,
            "shap": [{"k": k, "v": float(v)} for k, v in shap.items()], "snap": snap_rows,
            "price_note": "가격이 직전 주보다 5% 이상 내려간 주는 전체의 1%도 안 됩니다. 그런 주에 판매가 오히려 줄어든 경우가 많아, "
                          "판촉 할인보다는 판매가 줄던 상품을 정리하는 가격 인하였을 가능성이 있습니다(인과 관계를 확인한 것은 아님). "
                          "그래서 이 데이터만으로는 '할인하면 얼마나 더 팔리나'를 추정하지 않았습니다."}
    html = (ROOT / "src/dfi/dashboard_template.html").read_text(encoding="utf-8")
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=float)
    (ROOT / "docs/index.html").write_text(html.replace("__DATA__", js), encoding="utf-8")
    print("docs/index.html", round(len(js) / 1e3), "KB, 상품", len(series))


if __name__ == "__main__":
    main()
