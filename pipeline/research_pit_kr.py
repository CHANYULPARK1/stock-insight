"""생존 편향 점검 (한국): '지금 시가총액 상위 250'이 아니라 '그 당시 시가총액(추정) 상위 250'으로 성적을 다시 계산한다.
현재 상장된 전 종목(약 2,500개) 기준. 한계: 이미 상장폐지된 종목은 빠져 있다."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
SPLIT = "2019-01-01"
px = pd.read_parquet("data/prices_KRALL.parquet"); px = px[(px.close > 0) & (px.volume >= 0)].sort_values(["ticker", "date"])
cur = set(pd.read_parquet("data/prices_KR.parquet", columns=["ticker"]).ticker.unique())
out = []
for t, d in px.groupby("ticker"):
    if len(d) < 800: continue
    c, o = d.close, d.open
    depth = 1 - c / c.rolling(120).max(); e = o.shift(-1)
    f = pd.DataFrame({"date": d.date.values, "ticker": t, "depth": depth.values, "ret1": c.pct_change().values,
                      "f20": (c.shift(-20) / e - 1).values, "f60": (c.shift(-60) / e - 1).values,
                      "val": (c * d.volume).rolling(250, min_periods=200).mean().values, "i": np.arange(len(d))})
    for k in (80, 90, 95): f[f"q{k}"] = depth.rolling(750, min_periods=500).quantile(k / 100).shift(1).values
    out.append(f[f.i >= 252])
f = pd.concat(out, ignore_index=True)
# 매달 첫 거래일의 거래대금 순위로 그 달의 '대형주 250'을 정한다
f["ym"] = f.date.dt.to_period("M")
firsts = f.groupby("ym").date.min()
# 당시 시가총액 추정 = 현재 시가총액 x (당시 수정주가 / 현재 수정주가).  (증자 등은 반영 못 하는 근사치)
cap = pd.read_csv("data/kr_cap_now.csv").set_index("ticker").cap
lastc = px.groupby("ticker").close.last()
f = f.merge(px[["ticker", "date", "close"]], on=["ticker", "date"], how="left")
f["capest"] = f.ticker.map(cap) * f.close / f.ticker.map(lastc)
snap = f[f.date.isin(firsts.values)].copy(); snap["kq"] = snap.ticker.str.endswith(".KQ")
snap["rk"] = snap.groupby(["date", "kq"]).capest.rank(ascending=False)
snap = snap[((~snap.kq) & (snap.rk <= 200)) | (snap.kq & (snap.rk <= 50))]
f = f.merge(snap[["ticker", "ym"]].assign(member=True), on=["ticker", "ym"], how="left"); f["member"] = f.member.fillna(False).astype(bool)
f["cur"] = f.ticker.isin(cur)
f["bz"] = np.select([f.depth >= f.q95, f.depth >= f.q90, f.depth >= f.q80], [3, 2, 1], 0)
ok = f[f.f60.notna() & (f.ret1.abs() < .4) & f.q80.notna()]
print("종목", f.ticker.nunique(), "| 현재 앱 대상", ok[ok.cur].ticker.nunique(), "| 당시 대형주였던 적 있는 종목", ok[ok.member].ticker.nunique(),
      "| 그중 현재 앱 대상이 아닌 종목", ok[ok.member & ~ok.cur].ticker.nunique())
def first(x, k, gap=20):
    y = x[x.bz == k]; g = y.groupby("ticker").i.diff(); return y[g.isna() | (g > gap)]
def line(x):
    v = x[x.date >= SPLIT]
    return (f"n={len(x):8,d} 20일↑ {100*(x.f20>0).mean():4.1f}% 60일↑ {100*(x.f60>0).mean():4.1f}% 60일평균 {100*x.f60.mean():5.2f}% -15%이하 {100*(x.f60<-.15).mean():4.1f}%"
            f" | 2019~ 60일↑ {100*(v.f60>0).mean():4.1f}% 평균 {100*v.f60.mean():5.2f}%")
print("  (A) 지금 방식: 현재 시총 상위 250의 전체 과거   vs   (B) 당시 시가총액(추정) 상위 250")
for name, fn in (("아무 날", lambda x: x), ("매수 1차 진입", lambda x: first(x, 1)), ("매수 2차 진입", lambda x: first(x, 2)), ("매수 3차 진입", lambda x: first(x, 3))):
    print(f"[{name}]\n   A {line(fn(ok[ok.cur]))}\n   B {line(fn(ok[ok.member]))}")
print(f"[당시 대형주였지만 지금은 앱 대상이 아닌 종목(참고)] {line(ok[ok.member & ~ok.cur])}")
