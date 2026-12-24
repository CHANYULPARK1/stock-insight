"""종목별 재무 데이터를 야후 파이낸스에서 받아 data/fund/<ticker>.json 에 저장한다.

7일 안에 받은 종목은 건너뛴다. 결과는 build.py 가 읽어 재무 등급을 매긴다.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "fund"
KEYS = ["marketCap", "trailingPE", "forwardPE", "priceToBook", "returnOnEquity", "returnOnAssets", "debtToEquity",
        "currentRatio", "quickRatio", "profitMargins", "operatingMargins", "grossMargins", "revenueGrowth",
        "earningsGrowth", "freeCashflow", "operatingCashflow", "totalCash", "totalDebt", "ebitda", "totalRevenue",
        "netIncomeToCommon", "trailingEps", "forwardEps", "dividendYield", "payoutRatio", "beta",
        "targetMeanPrice", "targetHighPrice", "targetLowPrice", "numberOfAnalystOpinions", "recommendationKey",
        "sector", "industry", "currency", "financialCurrency", "bookValue", "sharesOutstanding", "longName"]
ROWS = {"rev": ["Total Revenue", "Operating Revenue"], "op": ["Operating Income", "EBIT"],
        "ni": ["Net Income", "Net Income Common Stockholders"], "int": ["Interest Expense"]}
BS = {"equity": ["Stockholders Equity", "Common Stock Equity"], "assets": ["Total Assets"],
      "debt": ["Total Debt"], "liab": ["Total Liabilities Net Minority Interest"]}


def pick(df: pd.DataFrame, names: list[str]) -> list:
    for n in names:
        if n in df.index:
            return [None if pd.isna(v) else float(v) for v in df.loc[n].values]
    return []


def fetch(t: str) -> str:
    f = OUT / f"{t}.json"
    if f.exists():                      # 받은 날짜(파일 안의 fetched)가 7일 이내면 건너뛴다
        try:
            got = json.loads(f.read_text(encoding="utf-8")).get("fetched", "")
            if got and (pd.Timestamp.now() - pd.Timestamp(got)).days < 7:
                return "skip"
        except Exception:
            pass
    for attempt in range(3):
        try:
            tk = yf.Ticker(t)
            info = tk.info or {}
            out = {k: info.get(k) for k in KEYS}
            try:
                inc = tk.income_stmt
                out["years"] = [str(c.year) for c in inc.columns]
                for k, names in ROWS.items():
                    out[k] = pick(inc, names)
            except Exception:
                out["years"] = []
            try:
                bs = tk.balance_sheet
                for k, names in BS.items():
                    v = pick(bs, names)
                    out[k] = v[0] if v else None
            except Exception:
                pass
            out["fetched"] = time.strftime("%Y-%m-%d")
            if out.get("marketCap") or out.get("years"):
                f.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
                return "ok"
            return "empty"
        except Exception as e:
            time.sleep(3 + 5 * attempt)
            err = str(e)[:80]
    return "fail " + err


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tickers = pd.read_csv(ROOT / "data" / "universe.csv").ticker.tolist()
    if len(sys.argv) > 1:
        tickers = tickers[: int(sys.argv[1])]
    res = {}
    with ThreadPoolExecutor(4) as ex:
        for i, (t, r) in enumerate(zip(tickers, ex.map(fetch, tickers))):
            res[t] = r
            if i % 100 == 99:
                print(i + 1, "/", len(tickers), flush=True)
    c = pd.Series(res).str.split().str[0].value_counts().to_dict()
    print("result", c, "bad", [t for t, r in res.items() if r not in ("ok", "skip")][:30])


if __name__ == "__main__":
    main()
