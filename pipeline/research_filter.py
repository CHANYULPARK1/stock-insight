"""적정 매수가 아래(bz==3)였던 날에 조건을 하나씩 더하면 3개월 뒤 성적이 달라지는지. 시장 급락기/평온기 따로."""
import sys, warnings
import numpy as np, pandas as pd
import pit as P, build as B
warnings.filterwarnings("ignore")
for mk in (sys.argv[1:] or ["US", "KR"]):
    f = P.frame(mk)
    g = f.groupby("ticker", sort=False)
    f["ret250"] = g.close.pct_change(250)
    f["ret20"] = g.close.pct_change(20)
    f["min5"] = g.ret1.transform(lambda r: r.rolling(5).min())
    f["lo5"] = g.low.transform(lambda r: r.rolling(5).min().shift(1))
    f["volq"] = f.groupby("date").vol60.rank(pct=True)
    f["zshare"] = (f.bz == 3).where(f.member).groupby(f.date).transform("mean")
    x = f[f.member & f.fwd60.notna() & (f.ret1.abs() < 0.4) & (f.bz == 3)].copy()
    if mk == "US":
        o = pd.read_parquet(P.DATA / "oos_USPIT.parquet")[["date", "ticker", "p"]]
        x = x.merge(o, on=["date", "ticker"], how="left")
    else:
        x["p"] = np.nan
    panic = x.idx_dd60 < -0.10
    conds = {
        "(기준) 적정 매수가 아래 전체": np.ones(len(x), bool),
        "장기 추세 상승 (200일선 오르는 중)": x.ma200_slope > 0, "장기 추세 하락": x.ma200_slope <= 0,
        "1년 수익률 플러스": x.ret250 > 0, "1년 수익률 마이너스": x.ret250 <= 0,
        "반등 확인 (오늘 상승 + 5일선 위)": (x.ret1 > 0) & (x.close > x.ma5), "아직 하락 중 (5일간 -5% 이상)": x.ret5 < -0.05,
        "저점 안 깸 (최근 5일 저가 위에서 마감 + 양봉)": (x.low > x.lo5) & x.bull_day,
        "하루 급락 포함 (5일 내 -8% 이상 = 악재성)": x.min5 <= -0.08, "서서히 하락 (5일 내 최대 -4% 이내)": x.min5 > -0.04,
        "거래량 급증 (평소 1.5배)": x.vol_ratio3 > 1.5, "과매도 (RSI 30 미만)": x.rsi14 < 30, "RSI 30 이상": x.rsi14 >= 30,
        "변동성 낮은 종목 (하위 절반)": x.volq < 0.5, "변동성 높은 종목 (상위 절반)": x.volq >= 0.5,
        "1년 고점 대비 -40% 이상": x.dd252 < -0.40, "1년 고점 대비 -40% 미만": x.dd252 >= -0.40,
        "같은 날 전체의 15% 이상이 동시에 적정가 아래": x.zshare >= 0.15, "동시 5% 미만 (혼자 빠짐)": x.zshare < 0.05,
        "AI 확률 60% 이상": x.p >= 0.60, "AI 확률 50% 미만": x.p < 0.50,
        "추세 상승 + 반등 확인": (x.ma200_slope > 0) & (x.ret1 > 0) & (x.close > x.ma5),
        "추세 상승 + 서서히 하락 + 변동성 낮음": (x.ma200_slope > 0) & (x.min5 > -0.04) & (x.volq < 0.5),
        "추세 하락 + 악재성 급락": (x.ma200_slope <= 0) & (x.min5 <= -0.08),
    }
    def s(y):
        if len(y) < 300: return f"{'n=' + str(len(y)):>46s}"
        v = y[y.date >= B.SPLIT]
        return f"n={len(y):6d} {100*(y.fwd60>0).mean():4.1f}% {100*y.fwd60.mean():5.1f}% {100*(y.fwd60<-.30).mean():4.1f}% | 2019~ {100*(v.fwd60>0).mean():4.1f}%" if len(v) > 200 else f"n={len(y):6d} {100*(y.fwd60>0).mean():4.1f}% {100*y.fwd60.mean():5.1f}% {100*(y.fwd60<-.30).mean():4.1f}% |            "
    print(f"\n##### {mk}   각 칸: 건수 / 3개월 뒤 상승 / 평균 / 30% 넘게 손실 | 2019년 이후 상승")
    print(f"{'조건':38s} {'평온한 시장':^46s} || {'시장 급락기':^46s}")
    for name, m in conds.items():
        m = np.asarray(m.fillna(False) if hasattr(m, "fillna") else m, bool)
        print(f"{name:38s} {s(x[m & ~panic])} || {s(x[m & panic])}")
