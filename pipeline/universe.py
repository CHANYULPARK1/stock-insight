"""분석 대상 종목 목록을 만든다.

미국: S&P 500 (위키백과 구성종목 표) + 나스닥 100 중 S&P 500에 없는 주요 종목
한국: 코스피 시가총액 상위 200 + 코스닥 시가총액 상위 50 (네이버 증권)

결과: data/universe.csv  (ticker, name, market, sector)
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
NASDAQ_EXTRA = {
    "ARM": "Arm Holdings", "ASML": "ASML Holding", "AZN": "AstraZeneca", "CCEP": "Coca-Cola Europacific",
    "PDD": "PDD Holdings", "MELI": "MercadoLibre", "TEAM": "Atlassian", "ZS": "Zscaler",
    "MRVL": "Marvell Technology", "SHOP": "Shopify", "MSTR": "Strategy (MicroStrategy)",
}
UA = {"User-Agent": "Mozilla/5.0 (personal stock research script)"}


def _wiki_tables(url: str) -> list[pd.DataFrame]:
    html = requests.get(url, headers=UA, timeout=30).text
    return pd.read_html(io.StringIO(html))


def us_universe() -> pd.DataFrame:
    rows: dict[str, dict] = {}

    sp = _wiki_tables("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")[0]
    for _, r in sp.iterrows():
        t = str(r["Symbol"]).strip().replace(".", "-")
        rows[t] = {"ticker": t, "name": r["Security"], "market": "US",
                   "sector": r.get("GICS Sector", ""), "sub": r.get("GICS Sub-Industry", ""),
                   "index": "S&P500"}

    # 나스닥100은 대부분 S&P500과 겹친다. 겹치지 않는 주요 종목만 직접 추가한다.
    for t, name in NASDAQ_EXTRA.items():
        rows.setdefault(t, {"ticker": t, "name": name, "market": "US",
                            "sector": "", "index": "NASDAQ100"})
    return pd.DataFrame(rows.values())


def _naver_top(market: str, n: int) -> list[dict]:
    out: list[dict] = []
    page = 1
    while len(out) < n and page <= 10:
        url = f"https://m.stock.naver.com/api/stocks/marketValue/{market}?page={page}&pageSize=100"
        stocks = requests.get(url, headers=UA, timeout=30).json().get("stocks", [])
        if not stocks:
            break
        for s in stocks:
            code, name = s["itemCode"], s["stockName"]
            # 보통주만: ETF/ETN/리츠/스팩/우선주 제외
            if s.get("stockEndType") != "stock":
                continue
            if not re.fullmatch(r"\d{5}0", code):
                continue
            if re.search(r"(스팩|리츠)", name) or re.search(r"우[A-C]?$", name):
                continue
            out.append({"code": code, "name": name})
            if len(out) >= n:
                break
        page += 1
    return out


def kr_universe() -> pd.DataFrame:
    rows = []
    for s in _naver_top("KOSPI", 200):
        rows.append({"ticker": s["code"] + ".KS", "name": s["name"], "market": "KR",
                     "sector": "", "index": "KOSPI200"})
    for s in _naver_top("KOSDAQ", 50):
        rows.append({"ticker": s["code"] + ".KQ", "name": s["name"], "market": "KR",
                     "sector": "", "index": "KOSDAQ50"})
    return pd.DataFrame(rows)


def main() -> None:
    DATA.mkdir(exist_ok=True)
    df = pd.concat([us_universe(), kr_universe()], ignore_index=True)
    df.to_csv(DATA / "universe.csv", index=False, encoding="utf-8-sig")
    print(df.groupby(["market", "index"]).size())
    print("total", len(df))


if __name__ == "__main__":
    main()
