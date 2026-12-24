"""'이 종목이 평소 얼마나 빠지면 반등했는가'로 매수 구간을 정하면 통하는지 검증한다.

눌림 깊이 = 120일 고점 대비 하락률. 종목마다 최근 3년(750일)의 눌림 깊이 분포에서
상위 20% 깊이(=q80) 이상 빠지면 '매수 구간 진입'. (그날까지의 과거만으로 계산)
"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
SPLIT = "2019-01-01"
def s(x):
    if len(x) < 30: return f"n={len(x)}"
    return (f"n={len(x):6d} 20일↑ {100*(x.f20>0).mean():4.1f}% 60일↑ {100*(x.f60>0).mean():4.1f}% 60일평균 {100*x.f60.mean():5.2f}% "
            f"| 60일내 최고 중앙 {100*x.mx60.median():5.1f}% 최저 중앙 {100*x.mn60.median():6.1f}% | 60일 -15%이하 {100*(x.f60<-.15).mean():4.1f}%")
for mk in ("US", "KR"):
    px = pd.read_parquet(f"data/prices_{mk}.parquet").sort_values(["ticker", "date"])
    out = []
    for t, d in px.groupby("ticker"):
        if len(d) < 1100: continue
        c, o = d.close, d.open
        dd = c / c.rolling(120).max() - 1
        depth = -dd
        q = {k: depth.rolling(750, min_periods=500).quantile(k).shift(1) for k in (.5, .7, .8, .9, .95)}
        e = o.shift(-1)
        f = pd.DataFrame({"date": d.date, "ticker": t, "depth": depth, "f20": c.shift(-20)/e-1, "f60": c.shift(-60)/e-1,
            "mx60": c[::-1].rolling(60).max()[::-1].shift(-1)/e-1, "mn60": c[::-1].rolling(60).min()[::-1].shift(-1)/e-1,
            "up200": c.rolling(200).mean() > c.rolling(200).mean().shift(20), "ret1": c.pct_change(),
            "ret250": c.pct_change(250), "i": np.arange(len(d))})
        for k, v in q.items(): f[f"q{int(k*100)}"] = v
        out.append(f)
    f = pd.concat(out).dropna(subset=["f60", "q80"]); f = f[f.ret1.abs() < .4]
    f.to_parquet(f"data/zone_{mk}.parquet", index=False)
    print(f"\n##### {mk} 아무 날: {s(f)}")
    def first(mask, gap=20):
        x = f.loc[mask, ["ticker", "i"]]; g = x.groupby("ticker").i.diff()
        return f.loc[x.index[g.isna() | (g > gap)]]
    zones = {"q70~q80 (얕은 눌림)": (f.depth >= f.q70) & (f.depth < f.q80), "q80~q90 (매수 구간)": (f.depth >= f.q80) & (f.depth < f.q90),
             "q90~q95 (깊은 구간)": (f.depth >= f.q90) & (f.depth < f.q95), "q95 이상 (이례적 급락)": f.depth >= f.q95}
    for name, m in zones.items():
        e = first(m)
        print(f"[{name}] 학습 {s(e[e.date < SPLIT])}\n{'':10s} 검증 {s(e[e.date >= SPLIT])}")
        for lab, c2 in (("  + 장기추세 상승", e.up200), ("  + 장기추세 하락", ~e.up200), ("  + 1년 수익률 +", e.ret250 > 0)):
            g = e[c2 & (e.date >= SPLIT)]; print(f"{lab:16s} 검증 {s(g)}")
