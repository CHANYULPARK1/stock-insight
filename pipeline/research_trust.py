"""제안한 '매수 구간 신뢰도'(높음/보통/낮음)를 합쳐서 등급별 3개월 뒤 성적을 잰다."""
import sys, warnings
import numpy as np, pandas as pd
import pit as P, build as B
warnings.filterwarnings("ignore")
for mk in (sys.argv[1:] or ["US", "KR"]):
    f = P.frame(mk)
    g = f.groupby("ticker", sort=False)
    f["ret250"] = g.close.pct_change(250)
    f["min5"] = g.ret1.transform(lambda r: r.rolling(5).min())
    f["volq"] = f.groupby("date").vol60.rank(pct=True)
    f["zshare"] = (f.bz == 3).where(f.member).groupby(f.date).transform("mean")
    a = f[f.member & (f.ret1.abs() < 0.4) & (f.bz == 3)].copy()
    if mk == "US":
        o = pd.read_parquet(P.DATA / "oos_USPIT.parquet")[["date", "ticker", "p"]]
        a = a.merge(o, on=["date", "ticker"], how="left")
    else:
        a["p"] = np.nan
    panic = a.idx_dd60 < -0.10
    veto = (a.p < 0.5).fillna(False)
    low = np.where(panic, False, (a.zshare < 0.05) | (a.min5 <= -0.08)) | veto
    high = np.where(panic, True, (a.zshare >= 0.15) & (a.volq < 0.5))
    if mk == "KR":
        low = low | (panic & (a.ret250 > 0))
        high = np.where(panic, (a.ret250 <= 0) & ((a.rsi14 < 30) | (a.volq < 0.5)), high)
    a["grade"] = np.where(low, "낮음", np.where(high, "높음", "보통"))
    a["panic"] = panic
    x = a[a.fwd60.notna()]
    def s(y):
        if len(y) < 200: return f"n={len(y)}"
        return f"n={len(y):6d} 상승 {100*(y.fwd60>0).mean():4.1f}%  평균 {100*y.fwd60.mean():5.1f}%  -15%넘는손실 {100*(y.fwd60<-.15).mean():4.1f}%  -30%넘는손실 {100*(y.fwd60<-.30).mean():4.1f}%"
    print(f"\n##### {mk}")
    print("전체(등급 없이)     ", s(x))
    for gr in ["높음", "보통", "낮음"]:
        y = x[x.grade == gr]
        print(f"[{gr}] 전체         ", s(y))
        print(f"       2018년까지   ", s(y[y.date < B.SPLIT]))
        print(f"       2019년 이후  ", s(y[y.date >= B.SPLIT]))
        print(f"       평온한 시장  ", s(y[~y.panic]))
        print(f"       시장 급락기  ", s(y[y.panic]))
        yr = y.groupby(y.date.dt.year).fwd60.agg(n="size", win=lambda v: 100 * (v > 0).mean())
        yr = yr[yr.n >= 200]
        print("       연도별 상승%:", " ".join(f"{i}:{w:.0f}" for i, w in yr.win.items()))
        print(f"       연도 {len(yr)}개 중 50% 미만 {int((yr.win<50).sum())}개, 최저 {yr.win.min():.0f}, 최고 {yr.win.max():.0f}")
    # 높음 - 낮음 차이가 해마다 유지되는지
    p = x.pivot_table(index=x.date.dt.year, columns="grade", values="fwd60", aggfunc=lambda v: 100 * (v > 0).mean() if len(v) >= 200 else np.nan)
    d = (p["높음"] - p["낮음"]).dropna()
    print(f"높음이 낮음보다 좋았던 해: {int((d>0).sum())}/{len(d)}  (평균 차이 {d.mean():.1f}%p)")
    last = a[a.date == a.date.max()]
    print("오늘 기준 등급 수:", last.grade.value_counts().to_dict(), "급락기" if last.panic.any() else "평온")
