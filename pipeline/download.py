"""종목별 일봉 시세(수정주가)를 내려받아 저장한다.

결과: data/prices_US.parquet, data/prices_KR.parquet, data/index.parquet
형식: date, ticker, open, high, low, close, volume
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
START = "2010-01-01"
INDEXES = {"^GSPC": "SP500", "^IXIC": "NASDAQ", "^KS11": "KOSPI", "^KQ11": "KOSDAQ", "^VIX": "VIX"}


def fetch(tickers: list[str], start: str = START) -> pd.DataFrame:
    frames = []
    for i in range(0, len(tickers), 80):
        batch = tickers[i:i + 80]
        for attempt in range(3):
            try:
                raw = yf.download(batch, start=start, auto_adjust=True, group_by="ticker",
                                  threads=True, progress=False)
                break
            except Exception as e:  # 네트워크 일시 오류 대비
                print("retry", attempt, e, file=sys.stderr)
                time.sleep(5)
        else:
            continue
        for t in batch:
            try:
                d = raw[t].dropna(subset=["Close"]).copy()
            except KeyError:
                continue
            if d.empty:
                continue
            d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
            d["ticker"] = t
            d.index.name = "date"
            frames.append(d.reset_index())
        print(f"  {min(i + 80, len(tickers))}/{len(tickers)}", flush=True)
    got = {f["ticker"].iloc[0] for f in frames}
    for t in [t for t in tickers if t not in got]:  # 일시 오류로 빠진 종목은 하나씩 다시 받는다
        time.sleep(1)
        try:
            d = yf.Ticker(t).history(start=start, auto_adjust=True)
        except Exception as e:
            print("missing", t, e, file=sys.stderr)
            continue
        if d.empty:
            print("missing", t, file=sys.stderr)
            continue
        d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
        d["ticker"] = t
        if d.index.tz is not None:                  # 하나씩 받으면 시간대가 붙어 온다 -> 현지 날짜만 남긴다
            d.index = d.index.tz_localize(None)
        d.index = d.index.normalize()
        d.index.name = "date"
        frames.append(d.reset_index())
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out


def fetch_fx() -> None:
    """원/달러 환율과 달러인덱스 (2004년~)."""
    out = []
    for t, name in (("KRW=X", "USDKRW"), ("DX-Y.NYB", "DXY")):
        d = yf.Ticker(t).history(start="2004-01-01", auto_adjust=False)[["Close"]].dropna()
        d.index = d.index.tz_localize(None).normalize()
        d = d[~d.index.duplicated()].rename(columns={"Close": "close"})
        d["name"] = name
        d.index.name = "date"
        out.append(d.reset_index())
    fx = pd.concat(out)
    fx.to_parquet(DATA / "fx.parquet", index=False)
    print("fx last", fx.date.max().date())


def main() -> None:
    uni = pd.read_csv(DATA / "universe.csv")
    for market in ("US", "KR"):
        tickers = uni.loc[uni.market == market, "ticker"].tolist()
        print(market, len(tickers), "tickers")
        df = fetch(tickers)
        df.to_parquet(DATA / f"prices_{market}.parquet", index=False)
        print(market, "rows", len(df), "tickers ok", df.ticker.nunique(),
              "last", df.date.max().date())
    idx = fetch(list(INDEXES))
    idx["ticker"] = idx["ticker"].map(INDEXES)
    idx.to_parquet(DATA / "index.parquet", index=False)
    print("index last", idx.date.max().date())
    fetch_fx()


if __name__ == "__main__":
    main()
