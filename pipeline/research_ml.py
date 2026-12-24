"""전환 신호의 진짜/속임수를 머신러닝으로 가를 수 있는지 (연도별 워크포워드 검증)."""
import sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import features as F, build as B, mlfeat as M
warnings.filterwarnings("ignore")

def walk(e, y, years=range(2019, 2027)):
    """매년: 그 전 해 11월까지의 사례로 학습 -> 그 해 사례를 예측."""
    out = []
    for yr in years:
        tr = e[e.date < f"{yr-1}-12-01"]; te = e[(e.date >= f"{yr}-01-01") & (e.date < f"{yr+1}-01-01")]
        if len(tr) < 3000 or len(te) < 100: continue
        m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.04, max_iter=250, min_samples_leaf=150,
                                           l2_regularization=1.0, random_state=0)
        m.fit(tr[M.FEATS], tr[y].astype(int))
        t = te[["date", "ticker", y, "fwd20"]].copy(); t["p"] = m.predict_proba(te[M.FEATS])[:, 1]
        t["rk"] = t.p.rank(pct=True)          # 그 해 안에서의 순위(참고용)
        out.append(t)
    return pd.concat(out)

def report(o, y, name):
    print(f"\n[{name}] 검증 사례 {len(o):,}건, 전체 적중 {100*o[y].mean():.1f}%")
    o = o.sort_values("p")
    o["dec"] = pd.qcut(o.p, 10, labels=False, duplicates="drop")
    for k, g in o.groupby("dec"):
        print(f"   예측확률 {g.p.min():.2f}~{g.p.max():.2f}  n={len(g):5d}  실제 적중 {100*g[y].mean():4.1f}%  평균20일 {100*g.fwd20.mean():5.2f}%")
    for th in (0.60, 0.65, 0.70):
        g = o[o.p >= th]
        if len(g) >= 50:
            yr = " ".join(f"{a}:{100*b[y].mean():.0f}%({len(b)})" for a, b in g.groupby(g.date.dt.year))
            print(f"   >> 확률 {th:.2f}+ : n={len(g)} ({100*len(g)/len(o):.1f}%) 적중 {100*g[y].mean():.1f}% 평균 {100*g.fwd20.mean():.2f}% | {yr}")

for mk in (sys.argv[1:] or ["US", "KR"]):
    f = M.add(B.add_signals(F.build(mk)))
    f = f[f.fwd20.notna() & (f.ret1.abs() < 0.4)]
    f.to_parquet(f"data/ml_{mk}.parquet", index=False)
    for y, evt, nm in (("up_real", "up_evt", "상승 전환"), ("dn_real", "dn_evt", "하락 전환")):
        e = f[f[evt]].copy(); e[y] = e[y].astype(bool)
        report(walk(e, y), y, f"{mk} {nm}")
