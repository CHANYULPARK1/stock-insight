"""생존 편향 점검 (미국): '그 당시 실제로 S&P 500에 있던 종목'만으로 성적을 다시 계산한다.

- 현재 구성 종목: 위키백과의 편입일 이후만 사용 (편입 전의 '잘나가던 시절'을 빼기 위함)
- 편출 종목: 과거 구성 이력(fja05680/sp500) 중 야후에 시세가 남아 있는 종목을 편입 기간 동안 포함
- 한계: 인수합병·상장폐지로 시세가 사라진 종목은 여전히 빠져 있다
"""
import io, sys, warnings
import numpy as np, pandas as pd, requests
from sklearn.ensemble import HistGradientBoostingClassifier
import features as F, build as B, mlfeat as M
warnings.filterwarnings("ignore")
SPLIT = np.datetime64("2019-01-01")
px = pd.read_parquet(F.DATA / "prices_US.parquet"); xx = pd.read_parquet(F.DATA / "prices_USX.parquet")
iv = pd.read_csv(F.DATA / "sp500_intervals.csv", parse_dates=["start_date", "end_date"])
iv["ticker"] = iv.ticker.str.replace(".", "-", regex=False)
html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers={"User-Agent": "Mozilla/5.0 (personal stock research script)"}, timeout=30).text
wk = pd.read_html(io.StringIO(html))[0]
added = dict(zip(wk.Symbol.str.replace(".", "-", regex=False), pd.to_datetime(wk["Date added"], errors="coerce")))
first = xx.groupby("ticker").date.min()
spans, kept = [], 0      # (ticker, start, end)
for t in px.ticker.unique():
    spans.append((t, added.get(t, pd.Timestamp("2010-01-01")) if t in added else pd.Timestamp("2010-01-01"), pd.Timestamp("2100-01-01")))
cur = set(px.ticker.unique()); ok_x = set()
for r in iv[iv.end_date >= "2011-01-01"].itertuples():
    if r.ticker in cur or r.ticker not in first.index: continue
    if first[r.ticker] > max(r.start_date, pd.Timestamp("2010-01-04")) + pd.Timedelta(days=45): continue   # 같은 기호를 다른 회사가 다시 쓰는 경우 제외
    spans.append((r.ticker, r.start_date, r.end_date)); ok_x.add(r.ticker)
gone = sorted(set(iv[iv.end_date >= "2011-01-01"].ticker) - cur - ok_x)
print(f"현재 종목 {len(cur)} | 편출 종목 중 시세 확보 {len(ok_x)} | 시세가 사라진 편출 종목 {len(gone)}")
pd.concat([px, xx[xx.ticker.isin(ok_x)]]).to_parquet(F.DATA / "prices_USPIT.parquet", index=False)
f = B.add_signals(F.build("USPIT"))
sp = pd.DataFrame(spans, columns=["ticker", "s", "e"])
f["member"] = False
for r in sp.itertuples():
    m = (f.ticker.values == r.ticker)
    f.loc[m, "member"] = f.loc[m, "member"].values | ((f.date.values[m] >= np.datetime64(r.s)) & (f.date.values[m] < np.datetime64(r.e)))
f["cur"] = f.ticker.isin(cur)
ok = f[f.fwd60.notna() & (f.ret1.abs() < 0.4)]
def line(x):
    v = x[x.date >= SPLIT]
    return (f"n={len(x):8,d} 20일↑ {100*(x.fwd20>0).mean():4.1f}% 60일↑ {100*(x.fwd60>0).mean():4.1f}% 60일평균 {100*x.fwd60.mean():5.2f}% -15%이하 {100*(x.fwd60<-.15).mean():4.1f}%"
            f" | 2019~ 60일↑ {100*(v.fwd60>0).mean():4.1f}% 평균 {100*v.fwd60.mean():5.2f}%")
A, P = ok[ok.cur], ok[ok.member]
print("        (A) 지금 방식: 현재 구성 종목의 전체 과거   vs   (B) 당시 실제 구성 종목만")
for name, fn in (("아무 날", lambda x: x), ("매수 1차 진입", lambda x: x[x.bz1_evt]), ("매수 2차 진입", lambda x: x[x.bz2_evt]), ("매수 3차 진입", lambda x: x[x.bz3_evt]),
                 ("저점 신호 강", lambda x: x[x.dip_event & (x.dip_grade == "강")]), ("저점 신호 중", lambda x: x[x.dip_event & (x.dip_grade == "중")]),
                 ("편출된 종목만(참고)", None)):
    if fn is None: print(f"[{name}] {line(ok[ok.member & ~ok.cur])}"); continue
    print(f"[{name}]\n   A {line(fn(A))}\n   B {line(fn(P))}")
# AI 모델: 당시 구성 종목만으로 학습·검증
g = M.add(f); g = g[g.fwd20.notna() & (g.ret1.abs() < 0.4) & g.member].copy(); g["y"] = (g.fwd20 > 0).astype(int)
out = []
for yr in range(2019, int(g.date.max().year) + 1):
    tr = g[(g.date < f"{yr-1}-12-01") & (g.history % 3 == 0)]; te = g[(g.date >= f"{yr}-01-01") & (g.date < f"{yr+1}-01-01")]
    if not len(te): continue
    m = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=200, min_samples_leaf=500, l2_regularization=1.0, random_state=0).fit(tr[M.FEATS], tr.y)
    t = te[["date", "ticker", "y", "fwd20", "fwd60", "fwd_min20", "bz", "cur"]].copy(); t["p"] = m.predict_proba(te[M.FEATS])[:, 1]; out.append(t)
o = pd.concat(out); o.to_parquet(F.DATA / "oos_USPIT.parquet", index=False)
print(f"[AI 모델, 당시 구성 종목만] 전체 {len(o):,} 실제 상승 {100*o.y.mean():.1f}%")
for k, x in o.groupby(pd.cut(o.p, [0, .4, .5, .6, .7, .75, 1])):
    yrs = " ".join(f"{a%100}:{100*b.y.mean():.0f}" for a, b in x.groupby(x.date.dt.year) if len(b) >= 40)
    print(f"   예측 {k}: n={len(x):7,} 실제 상승 {100*x.y.mean():4.1f}% 평균 {100*x.fwd20.mean():5.2f}% -5%이하 {100*(x.fwd20<-.05).mean():4.1f}% | {yrs}")
