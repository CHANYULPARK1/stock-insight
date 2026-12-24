"""종목별 지표와 '그 뒤 실제로 어떻게 됐는지'(미래 수익률)를 계산한다.

원칙: 지표는 그날 종가까지의 정보만 쓴다. 매수는 '다음 거래일 시가'로 가정한다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
HORIZONS = (5, 10, 20, 60)


def rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def one_ticker(d: pd.DataFrame, with_future: bool = True) -> pd.DataFrame:
    d = d.sort_values("date").reset_index(drop=True)
    c, o, h, l, v = d["close"], d["open"], d["high"], d["low"], d["volume"]
    f = d[["date", "ticker", "open", "high", "low", "close", "volume"]].copy()

    f["ret1"] = c.pct_change()
    f["ret5"] = c.pct_change(5)
    for n in (5, 20, 50, 200):
        f[f"ma{n}"] = c.rolling(n).mean()
    f["ma20_slope"] = f["ma20"] / f["ma20"].shift(5) - 1
    f["ma50_slope"] = f["ma50"] / f["ma50"].shift(10) - 1
    f["ma200_slope"] = f["ma200"] / f["ma200"].shift(20) - 1
    f["rsi14"] = rsi(c, 14)
    f["rsi2"] = rsi(c, 2)
    f["atr"] = atr(d)
    f["atr_pct"] = f["atr"] / c
    sd20 = c.rolling(20).std()
    f["bb_z"] = (c - f["ma20"]) / sd20                      # 볼린저밴드 위치(-2 이하 = 하단 이탈)
    f["hi20"] = h.rolling(20).max()
    f["lo20"] = l.rolling(20).min()
    f["hi60"] = h.rolling(60).max()
    f["hi252"] = h.rolling(252).max()
    f["dd20_atr"] = (f["hi20"] - c) / f["atr"]              # 20일 고점 대비 하락폭(ATR 배수)
    f["dd60"] = c / f["hi60"] - 1
    f["dd252"] = c / f["hi252"] - 1
    f["vol_ratio"] = v / v.rolling(20).mean().shift(1)      # 평소 대비 거래량
    f["vol_ratio3"] = v.rolling(3).mean() / v.rolling(20).mean().shift(3)
    f["above200"] = c > f["ma200"]
    f["above50"] = c > f["ma50"]
    f["bull_day"] = (c > o) & (c > c.shift(1))              # 양봉 + 전일 대비 상승
    rng = (h - l).replace(0, np.nan)
    f["close_pos"] = (c - l) / rng                          # 당일 고저 범위 중 종가 위치(1=고가 마감)
    f["down_streak"] = (c < c.shift(1)).astype(int).groupby((c >= c.shift(1)).cumsum()).cumsum()
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    f["macd_hist_up"] = f["macd_hist"] > f["macd_hist"].shift(1)
    f["below20_cnt15"] = (c < f["ma20"]).rolling(15).sum().shift(1)   # 직전 15일 중 20일선 아래 일수
    f["above20_cnt15"] = (c > f["ma20"]).rolling(15).sum().shift(1)
    f["swing_lo10"] = l.rolling(10).min()
    f["swing_hi10"] = h.rolling(10).max()
    f["higher_low"] = l.rolling(10).min() > l.rolling(10).min().shift(10)
    f["lower_high"] = h.rolling(10).max() < h.rolling(10).max().shift(10)
    # 가격 구간: 120일 고점 대비 눌림 깊이 / 120일 저점 대비 상승폭이, 이 종목의 최근 3년 분포에서 어디쯤인지
    f["hi120"], f["lo120"] = c.rolling(120).max(), c.rolling(120).min()
    f["depth"], f["rise"] = 1 - c / f["hi120"], c / f["lo120"] - 1
    for k in (80, 90, 95):
        f[f"dq{k}"] = f["depth"].rolling(750, min_periods=500).quantile(k / 100).shift(1)
        f[f"rq{k}"] = f["rise"].rolling(750, min_periods=500).quantile(k / 100).shift(1)
    f["dmax"] = f["depth"].rolling(750, min_periods=500).max().shift(1)      # 최근 3년 중 가장 깊었던 눌림
    f["vol60"] = f["ret1"].rolling(60).std()
    f["history"] = np.arange(len(d))

    if with_future:
        entry = o.shift(-1)                                 # 다음 거래일 시가에 매수/매도
        f["entry"] = entry
        for n in HORIZONS:
            f[f"fwd{n}"] = c.shift(-n) / entry - 1
        # 보유 20일 동안 종가 기준 최저/최고 (매수가 대비)
        fut_min = c[::-1].rolling(20).min()[::-1].shift(-1)
        fut_max = c[::-1].rolling(20).max()[::-1].shift(-1)
        f["fwd_min20"] = fut_min / entry - 1
        f["fwd_max20"] = fut_max / entry - 1
        f["fwd_max60"] = c[::-1].rolling(60).max()[::-1].shift(-1) / entry - 1
        f["fwd_min60"] = c[::-1].rolling(60).min()[::-1].shift(-1) / entry - 1
        f["fut_min_close20"] = fut_min
        f["fut_max_close20"] = fut_max
    return f


def index_features() -> pd.DataFrame:
    idx = pd.read_parquet(DATA / "index.parquet")
    out = []
    for name, d in idx.groupby("ticker"):
        d = d.sort_values("date")
        c = d["close"]
        out.append(pd.DataFrame({
            "date": d["date"].values, "idx": name,
            "idx_close": c.values,
            "idx_above200": (c > c.rolling(200).mean()).values,
            "idx_above50": (c > c.rolling(50).mean()).values,
            "idx_rsi14": rsi(c, 14).values,
            "idx_ret5": c.pct_change(5).values,
            "idx_dd60": (c / c.rolling(60).max() - 1).values,
        }))
    return pd.concat(out, ignore_index=True)


def build(market: str, with_future: bool = True, min_date: str | None = None) -> pd.DataFrame:
    px = pd.read_parquet(DATA / f"prices_{market}.parquet")
    px = px[(px["close"] > 0) & (px["volume"] >= 0)]
    frames = [one_ticker(d, with_future) for _, d in px.groupby("ticker") if len(d) >= 260]
    f = pd.concat(frames, ignore_index=True)
    f = f[f["history"] >= 252]
    if min_date:
        f = f[f["date"] >= min_date]
    ix = index_features()
    if market.startswith("US"):
        f["idx"] = "SP500"
    else:
        f["idx"] = np.where(f["ticker"].str.endswith(".KQ"), "KOSDAQ", "KOSPI")
    f = f.merge(ix, on=["date", "idx"], how="left")
    f["market"] = market
    return f
