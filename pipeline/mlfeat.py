"""머신러닝용 추가 지표. build.add_signals 결과에 덧붙인다."""
from __future__ import annotations

import numpy as np
import pandas as pd

import features as F

FEATS = ["ret1", "ret5", "ret20", "ret60", "ret120", "ret250", "rel20", "rel60", "rel120", "rel250",
         "d_ma20", "d_ma50", "d_ma200", "ma20_slope", "ma50_slope", "ma200_slope", "ma50_200",
         "rsi14", "rsi2", "bb_z", "atr_pct", "vol20", "volchg", "dd20_atr", "dd60", "dd252", "up252",
         "vol_ratio", "vol_ratio3", "close_pos", "down_streak", "macd_hist", "below20_cnt15", "above20_cnt15",
         "gap", "range_atr", "brk_atr",
         "idx_rsi14", "idx_ret5", "idx_ret20", "idx_ret60", "idx_dd60", "idx_d200", "idx_vol20",
         "breadth50", "breadth200", "breadth20", "mkt_ret5", "mkt_dip", "vix", "vix_chg5",
         "xs_ret20", "xs_ret120", "xs_ret250"]


def add(f: pd.DataFrame) -> pd.DataFrame:
    f = f.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = f.groupby("ticker", sort=False)
    for n in (20, 60, 120, 250):
        f[f"ret{n}"] = g.close.pct_change(n)
    f["d_ma20"], f["d_ma50"], f["d_ma200"] = f.close / f.ma20 - 1, f.close / f.ma50 - 1, f.close / f.ma200 - 1
    f["ma50_200"] = f.ma50 / f.ma200 - 1
    f["vol20"] = g.ret1.transform(lambda r: r.rolling(20).std())
    f["volchg"] = f.vol20 / g.ret1.transform(lambda r: r.rolling(120).std())
    f["up252"] = f.close / g.low.transform(lambda l: l.rolling(252).min()) - 1
    f["gap"] = f.open / g.close.shift(1) - 1
    f["range_atr"] = (f.high - f.low) / f.atr
    f["brk_atr"] = (f.close - f.ma20) / f.atr
    # 지수
    ix = pd.read_parquet(F.DATA / "index.parquet")
    parts = []
    for name, d in ix.groupby("ticker"):
        d = d.sort_values("date"); c = d.close
        parts.append(pd.DataFrame({"date": d.date.values, "idx": name, "idx_ret20": c.pct_change(20).values,
                                   "idx_ret60": c.pct_change(60).values, "idx_ret120": c.pct_change(120).values,
                                   "idx_ret250": c.pct_change(250).values, "idx_d200": (c / c.rolling(200).mean() - 1).values,
                                   "idx_vol20": c.pct_change().rolling(20).std().values}))
    f = f.merge(pd.concat(parts), on=["date", "idx"], how="left")
    for n in (20, 60, 120, 250):
        f[f"rel{n}"] = f[f"ret{n}"] - f[f"idx_ret{n}"]
    vix = ix[ix.ticker == "VIX"].sort_values("date")
    vix = pd.DataFrame({"date": vix.date.values, "vix": vix.close.values, "vix_chg5": vix.close.pct_change(5).values})
    f = f.merge(vix, on="date", how="left")
    f[["vix", "vix_chg5"]] = f.groupby("ticker")[["vix", "vix_chg5"]].ffill()
    # 시장 폭(그날 전체 종목 중 몇 %가 평균선 위인지) 과 종목의 상대 순위
    d = f.groupby("date")
    f["breadth50"] = d.above50.transform("mean")
    f["breadth200"] = d.above200.transform("mean")
    f["breadth20"] = (f.close > f.ma20).groupby(f.date).transform("mean")
    f["mkt_ret5"] = d.ret5.transform("median")
    f["mkt_dip"] = (f.rsi14 < 35).groupby(f.date).transform("mean")
    for n in (20, 120, 250):
        f[f"xs_ret{n}"] = d[f"ret{n}"].rank(pct=True)
    return f
