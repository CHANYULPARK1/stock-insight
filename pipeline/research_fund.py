"""재무 등급(탄탄/보통/주의)이 실제 수익률과 관련이 있었는지 검증.

각 회계연도 재무제표는 '결산일 + 90일' 이후에만 알 수 있었다고 보고(발표 시차), 그 시점의 등급으로 이후 수익률을 본다.
한계: 야후가 주는 재무제표는 최근 4년치뿐 -> 검증 기간이 약 3년. 현재 종목만 대상(생존 편향 있음).
"""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent

def grade(years, fin):
    """years: 최신순 [(date, dict)] (그 시점까지 공개된 것만). build.fund_block 과 같은 기준."""
    cur = years[0][1]; g = cur.get; ch = {}
    ni = [y[1]["ni"] for y in years if "ni" in y[1]]
    if ni: ch["이익"] = "bad" if ni[0] < 0 else "warn" if any(x < 0 for x in ni) else "ok"
    eq = g("equity")
    if g("ni") is not None and eq and eq > 0:
        roe = g("ni") / eq; ch["ROE"] = "ok" if roe >= .10 else "warn" if roe >= 0 else "bad"
    if not fin:
        if g("op") is not None and g("rev"):
            m = g("op") / g("rev"); ch["영업이익률"] = "ok" if m >= .10 else "warn" if m >= .03 else "bad"
    rev = [y[1]["rev"] for y in years if y[1].get("rev")]
    if len(rev) >= 3 and rev[-1] > 0 and rev[0] > 0:
        cagr = (rev[0] / rev[-1]) ** (1 / (len(rev) - 1)) - 1; ch["매출 성장"] = "ok" if cagr > .03 else "warn" if cagr > -.03 else "bad"
    if not fin:
        if eq is not None and eq <= 0: ch["부채"] = "bad"
        elif eq and g("debt") is not None:
            de = g("debt") / eq; ch["차입금"] = "ok" if de < 1 else "warn" if de < 2 else "bad"
        if g("ca") and g("cl"):
            cr = g("ca") / g("cl"); ch["유동비율"] = "ok" if cr >= 1.2 else "warn" if cr >= 1 else "bad"
        if g("op") is not None and g("int"):
            cov = g("op") / abs(g("int")); ch["이자 감당"] = "ok" if cov >= 5 else "warn" if cov >= 2 else "bad"
        if g("fcf") is not None: ch["현금 창출"] = "ok" if g("fcf") > 0 else "bad"
    bad, okc, n = sum(v == "bad" for v in ch.values()), sum(v == "ok" for v in ch.values()), len(ch)
    if n < 3: return None, ch
    if bad == 0 and okc / n >= .7: return "탄탄", ch
    if bad >= 2 or ch.get("이익") == "bad" or ch.get("부채") == "bad": return "주의", ch
    return "보통", ch

for mk in ("US", "KR"):
    px = pd.read_parquet(ROOT / f"data/prices_{mk}.parquet").sort_values(["ticker", "date"])
    px = px[px.close > 0]
    out = []
    for t, d in px.groupby("ticker"):
        fp, ip = ROOT / f"data/fund_hist/{t}.json", ROOT / f"data/fund/{t}.json"
        if len(d) < 1100 or not fp.exists(): continue
        fh = json.loads(fp.read_text()); fin = ip.exists() and (json.loads(ip.read_text(encoding="utf-8")).get("sector") == "Financial Services")
        ys = sorted(((pd.Timestamp(k), v) for k, v in fh.items() if "ni" in v or "rev" in v), reverse=True)
        if not ys: continue
        c, o = d.close, d.open; e = o.shift(-1)
        depth = 1 - c / c.rolling(120).max()
        f = pd.DataFrame({"date": d.date.values, "ticker": t, "f20": (c.shift(-20) / e - 1).values, "f60": (c.shift(-60) / e - 1).values,
                          "mn60": (c[::-1].rolling(60).min()[::-1].shift(-1) / e - 1).values, "ret1": c.pct_change().values,
                          "depth": depth.values, "q80": depth.rolling(750, min_periods=500).quantile(.8).shift(1).values, "i": np.arange(len(d))})
        f["g"] = None; f["loss"] = False; f["debt"] = False; f["cov"] = False
        for k in range(len(ys) - 1, -1, -1):                     # 오래된 것부터 덮어쓴다
            gr, ch = grade(ys[k:], fin)
            m = f.date >= ys[k][0] + pd.Timedelta(days=90)
            f.loc[m, "g"] = gr; f.loc[m, "loss"] = ch.get("이익") == "bad"
            f.loc[m, "debt"] = ch.get("차입금") == "bad" or ch.get("부채") == "bad"; f.loc[m, "cov"] = ch.get("이자 감당") == "bad"
        out.append(f[f.g.notna()])
    f = pd.concat(out); f = f[f.f60.notna() & (f.ret1.abs() < .4)]
    f["ex60"] = f.f60 - f.groupby("date").f60.transform("mean")
    f["bz"] = f.depth >= f.q80
    print(f"\n##### {mk}  기간 {f.date.min().date()} ~ {f.date.max().date()}  종목 {f.ticker.nunique()}")
    def line(x):
        return (f"종목 {x.ticker.nunique():3d} n={len(x):7,d} 60일↑ {100*(x.f60>0).mean():4.1f}% 평균 {100*x.f60.mean():5.2f}% 시장 대비 {100*x.ex60.mean():+5.2f}%p "
                f"-15%이하 {100*(x.f60<-.15).mean():4.1f}% 보유 중 최저 중앙 {100*x.mn60.median():5.1f}% 하위10% {100*x.mn60.quantile(.1):5.1f}%")
    print(" [모든 날]")
    for g in ("탄탄", "보통", "주의"): print(f"   {g}: {line(f[f.g == g])}")
    for lab, col in (("최근 연도 적자", "loss"), ("차입금 과다/자본잠식", "debt"), ("이자 감당 부족", "cov")): print(f"   {lab}: {line(f[f[col]])}")
    z = f[f.bz]; d = z.groupby("ticker").i.diff(); z = z[d.isna() | (d > 20)]
    print(" [매수 구간 첫 진입]")
    for g in ("탄탄", "보통", "주의"): print(f"   {g}: {line(z[z.g == g])}")
    print(" [연도별 60일 평균 수익: 탄탄 / 보통 / 주의]", " | ".join(
        f"{y}: " + " / ".join(f"{100*x[x.g == g].f60.mean():.1f}" for g in ("탄탄", "보통", "주의")) for y, x in f.groupby(f.date.dt.year)))
