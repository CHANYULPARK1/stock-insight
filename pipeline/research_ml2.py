"""모든 날을 대상으로 '20거래일 뒤 상승 확률'을 예측하는 모델 (연도별 워크포워드)."""
import sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import mlfeat as M
warnings.filterwarnings("ignore")
for mk in (sys.argv[1:] or ["US", "KR"]):
    f = pd.read_parquet(f"data/ml_{mk}.parquet")
    f["y"] = (f.fwd20 > 0).astype(int)
    out = []
    for yr in range(2019, 2027):
        tr = f[(f.date < f"{yr-1}-12-01") & (f.history % 3 == 0)]
        te = f[(f.date >= f"{yr}-01-01") & (f.date < f"{yr+1}-01-01")]
        m = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=200, min_samples_leaf=500,
                                           l2_regularization=1.0, random_state=0)
        m.fit(tr[M.FEATS], tr.y)
        t = te[["date", "ticker", "y", "fwd20", "fwd_min20", "up_evt", "dn_evt", "mv_dn", "mv_up", "dip_event"]].copy()
        t["p"] = m.predict_proba(te[M.FEATS])[:, 1]; out.append(t)
    o = pd.concat(out); o.to_parquet(f"data/oos_{mk}.parquet", index=False)
    print(f"\n===== {mk} 전체 {len(o):,}일 / 실제 상승 {100*o.y.mean():.1f}%")
    bins = [0, .40, .45, .50, .55, .60, .65, .70, .75, 1]
    def tab(x, name):
        print(f" [{name}] n={len(x):,} 상승 {100*x.y.mean():.1f}%")
        for k, g in x.groupby(pd.cut(x.p, bins)):
            if len(g) < 80: continue
            yrs = " ".join(f"{a%100}:{100*b.y.mean():.0f}" for a, b in g.groupby(g.date.dt.year) if len(b) >= 40)
            print(f"   예측 {k}: n={len(g):7,} ({100*len(g)/len(x):4.1f}%) 실제 상승 {100*g.y.mean():4.1f}% 평균 {100*g.fwd20.mean():5.2f}% -5%이하 {100*(g.fwd20<-.05).mean():4.1f}% | {yrs}")
    tab(o, "모든 날"); tab(o[o.mv_dn], "급락일(-3%)"); tab(o[o.dn_evt], "20일선 하향 이탈"); tab(o[o.up_evt], "20일선 상향 돌파")
