"""급락일 판정 점수의 단계별 성적 + 급등일 조건 탐색."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
SPLIT="2019-01-01"
def s(x): return f"n={len(x):6d} 회복 {100*(x.fwd20>0).mean():4.1f}% 추가-5% {100*(x.fwd20<-.05).mean():4.1f}% 평균 {100*x.fwd20.mean():5.2f}%"
def u(x): return f"n={len(x):6d} 20일뒤+ {100*(x.fwd20>0).mean():4.1f}% +5%이상 {100*(x.fwd20>.05).mean():4.1f}% -5%이하 {100*(x.fwd20<-.05).mean():4.1f}% 평균 {100*x.fwd20.mean():5.2f}%"
for m in ("US","KR"):
    f=pd.read_parquet(f"data/feat_{m}.parquet").dropna(subset=["fwd20","ma200","idx_rsi14","vol_ratio"])
    f=f[f.ret1.abs()<0.4].reset_index(drop=True)
    d=f[f.ret1<=-0.03].copy()
    T=(d.idx_ret5<-.03).astype(int)+(d.dd60<-.25)+(d.rsi14<35)+(~d.above50)
    S=(d.idx_ret5>0).astype(int)+(d.rsi14>55)+(d.dd60>-.10)
    d["net"]=(T-S).clip(-2,3)
    print(f"\n##### {m} 급락일 판정 점수")
    for k,g in d.groupby("net"): print(f"  net{k:+d}: 학습 {s(g[g.date<SPLIT])} | 검증 {s(g[g.date>=SPLIT])}")
    e=f[f.ret1>=0.03].copy()
    prev_hi=f.groupby("ticker").close.transform(lambda c:c.rolling(20).max().shift(1))
    e["new_hi20"]=e.close>prev_hi[e.index]
    print(f"  급등일 전체: 학습 {u(e[e.date<SPLIT])} | 검증 {u(e[e.date>=SPLIT])}")
    conds={"20일 신고가":e.new_hi20,"신고가 아님":~e.new_hi20,"50일선 위":e.above50,"50일선 아래":~e.above50,"200일선 위":e.above200,
      "200일선 아래":~e.above200,"지수도 상승(5일+3%)":e.idx_ret5>.03,"지수 하락중(5일-)":e.idx_ret5<0,"거래량2배+":e.vol_ratio>2,
      "RSI>65":e.rsi14>65,"RSI<45":e.rsi14<45,"많이 빠진 뒤(dd60<-25%)":e.dd60<-.25,"고점근처":e.dd60>-.05,"급등 +7%↑":e.ret1>.07}
    for k,c in conds.items():
        g=e[c]; print(f"  {k:20s} 학습 {u(g[g.date<SPLIT])} | 검증 {u(g[g.date>=SPLIT])}")
