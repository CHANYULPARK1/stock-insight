"""재무 등급 검증용: 연도별 재무제표(손익·재무상태·현금흐름)를 받아 data/fund_hist/<ticker>.json 에 저장."""
import json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, yfinance as yf
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "data" / "fund_hist"; OUT.mkdir(exist_ok=True)
ROWS = {"rev": ["Total Revenue", "Operating Revenue"], "op": ["Operating Income", "EBIT"], "ni": ["Net Income", "Net Income Common Stockholders"],
        "int": ["Interest Expense"], "equity": ["Stockholders Equity", "Common Stock Equity"], "debt": ["Total Debt"],
        "ca": ["Current Assets"], "cl": ["Current Liabilities"], "fcf": ["Free Cash Flow"]}
def fetch(t):
    f = OUT / f"{t}.json"
    if f.exists(): return "skip"
    for a in range(3):
        try:
            tk = yf.Ticker(t); out = {}
            for df in (tk.income_stmt, tk.balance_sheet, tk.cashflow):
                for c in df.columns:
                    d = out.setdefault(c.strftime("%Y-%m-%d"), {})
                    for k, names in ROWS.items():
                        for n in names:
                            if n in df.index and pd.notna(df.loc[n, c]): d.setdefault(k, float(df.loc[n, c])); break
            if out: f.write_text(json.dumps(out), encoding="utf-8"); return "ok"
            return "empty"
        except Exception as e:
            time.sleep(3 + 5 * a)
    return "fail"
tickers = pd.read_csv(ROOT / "data" / "universe.csv").ticker.tolist()
with ThreadPoolExecutor(4) as ex: res = list(ex.map(fetch, tickers))
print(pd.Series(res).value_counts().to_dict())
