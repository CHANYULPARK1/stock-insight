"""저점 매수 후보 조건들을 과거 데이터로 비교한다 (학습기간 vs 검증기간)."""
import sys
import numpy as np, pandas as pd
SPLIT = "2019-01-01"

def cooldown(f, mask, days=10):
    """같은 종목에서 신호가 연속으로 뜨면 첫 신호만 센다."""
    s = f.loc[mask, ["ticker", "history"]]
    gap = s.groupby("ticker")["history"].diff()
    return s.index[(gap.isna()) | (gap > days)]

def stat(x):
    if len(x) == 0: return "n=0"
    return (f"n={len(x):6d} 5일 {100*(x.fwd5>0).mean():4.1f}% 10일 {100*(x.fwd10>0).mean():4.1f}% "
            f"20일 {100*(x.fwd20>0).mean():4.1f}% | 평균20일 {100*x.fwd20.mean():5.2f}% 중앙 {100*x.fwd20.median():5.2f}% "
            f"보유중최저 {100*x.fwd_min20.median():5.1f}% 하위10% {100*x.fwd20.quantile(.1):6.1f}%")

def main():
    for m in ("US", "KR"):
        f = pd.read_parquet(f"data/feat_{m}.parquet").dropna(subset=["fwd20", "rsi14", "ma200", "vol_ratio"])
        f = f[f.ret1.abs() < 0.4].reset_index(drop=True)
        tr, te = f.date < SPLIT, f.date >= SPLIT
        os_ = (f.rsi14 < 35) & (f.bb_z < -1.5)
        prev_os = os_.groupby(f.ticker).shift(1).fillna(False) | os_.groupby(f.ticker).shift(2).fillna(False)
        rules = {
            "기준선(모든 날)": pd.Series(True, index=f.index),
            "A RSI14<30": f.rsi14 < 30,
            "B RSI2<10 & 200일선 위": (f.rsi2 < 10) & f.above200,
            "C 밴드하단 & 200일선 위": (f.bb_z < -2) & f.above200,
            "D 20일고점-3ATR & 200일선 위": (f.dd20_atr >= 3) & f.above200,
            "E RSI14<30 & 밴드하단": (f.rsi14 < 30) & (f.bb_z < -2),
            "F E + 거래량1.5배": (f.rsi14 < 30) & (f.bb_z < -2) & (f.vol_ratio > 1.5),
            "G 과매도 후 양봉반등": prev_os & f.bull_day & (f.close_pos > 0.6),
            "H G + 200일선 위": prev_os & f.bull_day & (f.close_pos > 0.6) & f.above200,
            "I G + 200일선 상승중": prev_os & f.bull_day & (f.close_pos > 0.6) & (f.ma200_slope > 0),
            "J E + 지수도 급락(RSI<35)": (f.rsi14 < 30) & (f.bb_z < -2) & (f.idx_rsi14 < 35),
            "K E + 지수는 200일선 위": (f.rsi14 < 30) & (f.bb_z < -2) & f.idx_above200,
            "L 깊은낙폭 dd60<-25% & RSI<30": (f.dd60 < -0.25) & (f.rsi14 < 30),
            "M RSI14<25 & 200일선 상승중": (f.rsi14 < 25) & (f.ma200_slope > 0),
        }
        print(f"\n===== {m} =====")
        for name, mask in rules.items():
            idx = f.index if name.startswith("기준선") else cooldown(f, mask)
            sub = f.loc[idx]
            print(f"{name}\n   학습 {stat(sub[sub.date < SPLIT])}\n   검증 {stat(sub[sub.date >= SPLIT])}")


if __name__ == "__main__":
    main()
