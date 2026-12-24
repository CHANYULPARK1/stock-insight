"""하루 급락(-3% 이상)이 '하락의 시작'이었는지 '일시적'이었는지, 그날의 상태별로 본다."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
SPLIT="2019-01-01"
def s(x): return (f"n={len(x):6d} 회복(20일뒤+) {100*(x.fwd20>0).mean():4.1f}% | -5%이상 추가하락 {100*(x.fwd20<-.05).mean():4.1f}% "
                  f"| 중간에 -10% {100*(x.fwd_min20<-.10).mean():4.1f}% | 평균 {100*x.fwd20.mean():5.2f}%")
for m in ("US","KR"):
    f=pd.read_parquet(f"data/feat_{m}.parquet").dropna(subset=["fwd20","ma200","idx_rsi14","vol_ratio"])
    f=f[f.ret1.abs()<0.4].reset_index(drop=True)
    for c in ("idx_above200","idx_above50"): f[c]=f[c].astype(bool)
    prev_lo=f.groupby("ticker").close.transform(lambda c:c.rolling(20).min().shift(1))
    f["new_low20"]=f.close<prev_lo
    print(f"\n##### {m}  아무 날: {s(f)}")
    d=f[f.ret1<=-0.03].copy()
    print(f"급락일 전체: 학습 {s(d[d.date<SPLIT])}\n            검증 {s(d[d.date>=SPLIT])}")
    conds={"50일선 아래":~d.above50,"50일선 위":d.above50,"200일선 아래":~d.above200,"200일선 위":d.above200,
      "50일선 하락중":d.ma50_slope<0,"200일선 하락중":d.ma200_slope<0,"20일 신저가":d.new_low20,"신저가 아님":~d.new_low20,
      "거래량2배+":d.vol_ratio>2,"거래량 평소이하":d.vol_ratio<1,"지수200 아래":~d.idx_above200,"지수200 위":d.idx_above200,
      "지수도 급락(-1.5%↓)":d.idx_ret5<-.03,"지수 멀쩡(5일 +)":d.idx_ret5>0,"급락폭 -7%↓":d.ret1<-.07,
      "고점근처(dd60>-10%)":d.dd60>-.10,"이미 많이 빠짐(dd60<-25%)":d.dd60<-.25,"RSI<35":d.rsi14<35,"RSI>55":d.rsi14>55,
      "변동성 큰 종목(atr>4%)":d.atr_pct>.04,"변동성 작은(atr<2%)":d.atr_pct<.02}
    for k,c in conds.items():
        g=d[c]; print(f"  {k:22s} 학습 {s(g[g.date<SPLIT])}\n  {'':22s} 검증 {s(g[g.date>=SPLIT])}")
