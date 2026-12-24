"""(1) 저점 점수의 단조성 (2) 과열(매도) 후보 (3) 추세 전환이 진짜였는지 가르는 조건 검증."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from research_dip import cooldown, SPLIT

def load(m):
    f = pd.read_parquet(f"data/feat_{m}.parquet").dropna(subset=["fwd20","rsi14","ma200","vol_ratio","idx_rsi14"])
    f = f[f.ret1.abs()<0.4].reset_index(drop=True)
    for c in ("idx_above50","idx_above200","above50","above200"): f[c] = f[c].astype(bool)
    return f
def s(x): return f"n={len(x):5d} 승률 {100*(x.fwd20>0).mean():4.1f}% 평균 {100*x.fwd20.mean():5.2f}%"
def r(x,col): return f"n={len(x):5d} 진짜 {100*x[col].mean():4.1f}%"

for m in ("US","KR"):
    f = load(m)
    print(f"\n########## {m} ##########")
    # (1) 저점 점수
    dip = f.loc[cooldown(f, (f.rsi14<35)&(f.bb_z<-1.5))].copy()
    dip["score"] = (2*(dip.idx_dd60<-.10) + (dip.idx_rsi14<40).astype(int) + (dip.dd60<-.25).astype(int)
                    + (dip.ma200_slope>0).astype(int) + ((dip.rsi14<30)&(dip.bb_z<-2)).astype(int))
    print("[저점 점수별]")
    for k,g in dip.groupby(dip.score.clip(upper=4)):
        print(f"  점수{k}: 학습 {s(g[g.date<SPLIT])} | 검증 {s(g[g.date>=SPLIT])}")
    top = dip[dip.score>=3]
    print("  점수3+ 연도별:", " ".join(f"{y}:{100*(g.fwd20>0).mean():.0f}%({len(g)})" for y,g in top.groupby(top.date.dt.year)))
    # (2) 과열 후보
    print("[과열 후보: 20일 뒤 '하락' 비율]")
    hot = {"RSI14>70 & 밴드상단": (f.rsi14>70)&(f.bb_z>2), "RSI14>80": f.rsi14>80,
           "RSI>75 & 200일선 대비 +30%": (f.rsi14>75)&(f.close/f.ma200>1.3),
           "RSI>70 & 지수RSI>70": (f.rsi14>70)&(f.idx_rsi14>70)}
    for k,c in hot.items():
        g=f.loc[cooldown(f,c)]
        a,b=g[g.date<SPLIT],g[g.date>=SPLIT]
        print(f"  {k}: 학습 n={len(a)} 하락 {100*(a.fwd20<0).mean():.1f}% 평균 {100*a.fwd20.mean():.2f}% | 검증 n={len(b)} 하락 {100*(b.fwd20<0).mean():.1f}% 평균 {100*b.fwd20.mean():.2f}%")
    # (3) 전환
    pc, pm = f.groupby("ticker").close.shift(1), f.groupby("ticker").ma20.shift(1)
    up = f[(f.below20_cnt15>=10)&(f.close>f.ma20)&(pc<=pm)].copy()
    up["real"] = (up.fwd20>0)&(up.fut_min_close20>up.swing_lo10)
    dn = f[(f.above20_cnt15>=10)&(f.close<f.ma20)&(pc>=pm)].copy()
    dn["real"] = (dn.fwd20<0)&(dn.fut_max_close20<dn.swing_hi10)
    for name,e,conds in (("상승 전환",up,{
        "거래량1.5배": up.vol_ratio>1.5, "고가권마감": up.close_pos>.7, "50일선 위": up.above50, "200일선 위": up.above200,
        "50일선 상승": up.ma50_slope>0, "200일선 상승": up.ma200_slope>0, "저점 높아짐": up.higher_low,
        "MACD>0": up.macd_hist>0, "지수 50일선 위": up.idx_above50, "지수 200일선 위": up.idx_above200,
        "돌파강도>0.5ATR": (up.close-up.ma20)/up.atr>.5, "당일 +3%이상": up.ret1>.03, "RSI>50": up.rsi14>50,
        "20일선 상승": up.ma20_slope>0, "깊은낙폭후(dd60<-20%)": up.dd60<-.2, "지수RSI>50": up.idx_rsi14>50}),
      ("하락 전환",dn,{
        "거래량1.5배": dn.vol_ratio>1.5, "저가권마감": dn.close_pos<.3, "50일선 아래": ~dn.above50, "200일선 아래": ~dn.above200,
        "50일선 하락": dn.ma50_slope<0, "200일선 하락": dn.ma200_slope<0, "고점 낮아짐": dn.lower_high,
        "MACD<0": dn.macd_hist<0, "지수 50일선 아래": ~dn.idx_above50, "지수 200일선 아래": ~dn.idx_above200,
        "이탈강도>0.5ATR": (dn.ma20-dn.close)/dn.atr>.5, "당일 -3%이상": dn.ret1<-.03, "RSI<50": dn.rsi14<50,
        "20일선 하락": dn.ma20_slope<0, "급등후(200일선+30%)": dn.close/dn.ma200>1.3, "지수RSI<50": dn.idx_rsi14<50})):
        print(f"[{name}] 전체: 학습 {r(e[e.date<SPLIT],'real')} | 검증 {r(e[e.date>=SPLIT],'real')}")
        for k,c in conds.items():
            g=e[c]; print(f"  {k:16s} 학습 {r(g[g.date<SPLIT],'real')} | 검증 {r(g[g.date>=SPLIT],'real')}")
        sc = {"상승 전환": ["당일 +3%이상","돌파강도>0.5ATR","거래량1.5배","RSI>50","MACD>0"],
              "하락 전환": ["당일 -3%이상","이탈강도>0.5ATR","거래량1.5배","저가권마감","지수RSI<50"]}[name]
        e["score"] = sum(conds[k].astype(int) for k in sc)
        for k,g in e.groupby("score"):
            print(f"   >> 점수{k}: 학습 {r(g[g.date<SPLIT],'real')} 평균20일 {100*g[g.date<SPLIT].fwd20.mean():.2f}% | 검증 {r(g[g.date>=SPLIT],'real')} 평균20일 {100*g[g.date>=SPLIT].fwd20.mean():.2f}%")
