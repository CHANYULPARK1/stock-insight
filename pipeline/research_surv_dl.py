"""생존 편향 점검용 자료 받기.

미국: 위키백과 S&P 500 편입/편출 이력 -> data/sp500_changes.csv, 편출 종목 중 야후에 시세가 남은 것 -> data/prices_USX.parquet
한국: 현재 상장된 코스피·코스닥 보통주 전체 -> data/prices_KRALL.parquet (그 시점의 거래대금 상위로 '당시 대형주'를 재구성하기 위함)
"""
import io, re, sys
import pandas as pd, requests
import download as D
UA = {"User-Agent": "Mozilla/5.0 (personal stock research script)"}

def us():
    html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=UA, timeout=30).text
    ch = pd.read_html(io.StringIO(html))[1]
    ch.columns = ["date", "add", "add_name", "rem", "rem_name", "reason"][:len(ch.columns)]
    ch["date"] = pd.to_datetime(ch.date, errors="coerce")
    ch = ch.dropna(subset=["date"])
    for c in ("add", "rem"):
        ch[c] = ch[c].astype(str).str.strip().str.replace(".", "-", regex=False).replace({"nan": ""})
    ch.to_csv(D.DATA / "sp500_changes.csv", index=False, encoding="utf-8-sig")
    print("changes", len(ch), ch.date.min().date(), "~", ch.date.max().date())
    have = set(pd.read_parquet(D.DATA / "prices_US.parquet", columns=["ticker"]).ticker.unique())
    rem = sorted({t for t in ch[ch.date >= "2010-01-01"].rem if t and t not in have})
    print("removed since 2010 (not in current data):", len(rem))
    px = D.fetch(rem)
    px.to_parquet(D.DATA / "prices_USX.parquet", index=False)
    print("USX got", px.ticker.nunique(), "of", len(rem))

def kr():
    rows = []
    for mk, suf in (("KOSPI", ".KS"), ("KOSDAQ", ".KQ")):
        for page in range(1, 40):
            st = requests.get(f"https://m.stock.naver.com/api/stocks/marketValue/{mk}?page={page}&pageSize=100", headers=UA, timeout=30).json().get("stocks", [])
            if not st: break
            for s in st:
                code, name = s["itemCode"], s["stockName"]
                if s.get("stockEndType") != "stock" or not re.fullmatch(r"\d{5}0", code): continue
                if re.search(r"(스팩|리츠)", name) or re.search(r"우[A-C]?$", name): continue
                rows.append({"ticker": code + suf, "name": name})
    u = pd.DataFrame(rows).drop_duplicates("ticker")
    u.to_csv(D.DATA / "universe_KRALL.csv", index=False, encoding="utf-8-sig")
    print("KR all", len(u), flush=True)
    px = D.fetch(u.ticker.tolist())
    px.to_parquet(D.DATA / "prices_KRALL.parquet", index=False)
    print("KRALL got", px.ticker.nunique(), "rows", len(px))

for a in sys.argv[1:]: {"us": us, "kr": kr}[a]()
