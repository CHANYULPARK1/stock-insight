"""과매도 후보(RSI14<35) 안에서 어떤 추가 조건이 실제로 도움이 됐는지, 점수화하면 단조로운지 본다."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from research_dip import cooldown, SPLIT
def s(x): return f"n={len(x):5d} 20일승률 {100*(x.fwd20>0).mean():4.1f}% 평균 {100*x.fwd20.mean():5.2f}% 10일승률 {100*(x.fwd10>0).mean():4.1f}%"
for m in ("US","KR"):
    f = pd.read_parquet(f"data/feat_{m}.parquet").dropna(subset=["fwd20","rsi14","ma200","vol_ratio"])
    f = f[f.ret1.abs()<0.4].reset_index(drop=True)
    base = f.loc[cooldown(f, f.rsi14<35)].copy()
    conds = {
      "rsi14<30": base.rsi14<30, "rsi14<25": base.rsi14<25, "bb_z<-2": base.bb_z<-2, "bb_z<-2.5": base.bb_z<-2.5,
      "dd60<-15%": base.dd60<-.15, "dd60<-25%": base.dd60<-.25, "dd252<-40%": base.dd252<-.40,
      "vol3>1.5": base.vol_ratio3>1.5, "vol>2": base.vol_ratio>2,
      "ma200상승": base.ma200_slope>0, "200일선위": base.above200,
      "지수RSI<40": base.idx_rsi14<40, "지수RSI<30": base.idx_rsi14<30, "지수200위": base.idx_above200,
      "연속하락>=4": base.down_streak>=4, "rsi2<5": base.rsi2<5, "atr%>3%": base.atr_pct>.03,
      "ret5<-10%": base.ret5<-.10, "지수dd60<-10%": base.idx_dd60<-.10,
    }
    print(f"\n===== {m} 과매도 후보 전체: 학습 {s(base[base.date<SPLIT])} / 검증 {s(base[base.date>=SPLIT])}")
    for k,c in conds.items():
        a=base[c]; print(f"{k:14s} 학습 {s(a[a.date<SPLIT])} | 검증 {s(a[a.date>=SPLIT])}")
