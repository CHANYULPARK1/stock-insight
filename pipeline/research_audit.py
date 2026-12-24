"""화면에 나가는 값 전수 점검 + '3년 내 최대 낙폭을 넘어선 급락'의 과거 성적 + 목표가 도달률이 상황별로도 맞는지."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import pit as P, build as B
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent

# ---------- A. 지금 화면 값 점검 ----------
S = json.loads((ROOT / "web/data/summary.json").read_text(encoding="utf-8"))
rows = []
for s in S["stocks"]:
    d = json.loads((ROOT / f"web/data/t/{s['t']}.json").read_text(encoding="utf-8"))
    p, f = d.get("plan"), d.get("fund") or {}
    if not p: continue
    a = f.get("analyst") or {}
    rows.append({"t": s["t"], "m": s["m"], "c": d["c"], "b1": p["b"][0], "b3": p["b"][2], "floor": p["floor"], "bz": p["bz"], "hz": p["hz"],
                 "t0": (p.get("t") or [None, None])[0], "t1": (p.get("t") or [None, None])[1], "tp1": (p.get("tp") or [None, None])[1],
                 "dd0": (p.get("ddp") or [None])[0], "au": a.get("up"), "vol": d["tr"]["vol"], "grade": f.get("grade"),
                 "roe": next((c["v"] for c in f.get("checks", []) if c["l"].startswith("자기자본")), None)})
r = pd.DataFrame(rows)
for mk, g in r.groupby("m"):
    print(f"\n#### {mk} 화면 값 점검 (종목 {len(g)})")
    print(f" 현재가가 매수 3차보다도 낮음: {(g.c < g.b3).sum()} | 3년 내 최대 낙폭(바닥선)보다 낮음: {(g.c < g.floor).sum()} | 매수 구간(1차 이하): {(g.c <= g.b1).sum()}")
    print(f" 기본 목표가가 적정 매수가(1차)보다 낮음: {(g.t1 < g.b1).sum()} | 보수적 목표가가 매수 3차보다 낮음: {(g.t0 < g.b3).sum()}")
    print(f" 기본 목표 수익률 분포: 중앙 {g.tp1.median():.1f}% 상위10% {g.tp1.quantile(.9):.1f}% 최대 {g.tp1.max():.1f}% | +40% 넘는 종목 {(g.tp1 > 40).sum()}")
    print(f" 하루 변동성: 중앙 {100*g.vol.median():.2f}% 최대 {100*g.vol.max():.2f}% | 증권사 목표가 여력: 중앙 {g.au.median():.1f}% +80% 초과 {(g.au > 80).sum()} -30% 미만 {(g.au < -30).sum()}")
    print("  목표가 여력 이상치:", g[(g.au > 80) | (g.au < -30)][["t", "c", "au"]].head(12).values.tolist())
    print("  바닥선 아래 종목:", g[g.c < g.floor].t.tolist()[:25])

# ---------- B. 과거 검증 ----------
for mk in (sys.argv[1:] or ["US", "KR"]):
    f = P.frame(mk)
    f = f[f.member & f.fwd60.notna() & (f.ret1.abs() < 0.4) & f.dq80.notna()].copy()
    f["deep"] = f.depth >= f.dmax                                   # 최근 3년 중 가장 깊었던 낙폭을 넘어섬
    f["lvl"] = np.where(f.deep, 4, f.bz)
    hist = f.history.where(f.deep); prev = hist.groupby(f.ticker).ffill().groupby(f.ticker).shift(1)
    f["deep_evt"] = f.deep & (prev.isna() | (f.history - prev > 20))
    def line(x):
        v = x[x.date >= B.SPLIT]
        return (f"n={len(x):7,d} 20일↑ {100*(x.fwd20>0).mean():4.1f}% 60일↑ {100*(x.fwd60>0).mean():4.1f}% 평균 {100*x.fwd60.mean():5.2f}% 중앙 {100*x.fwd60.median():5.2f}% "
                f"-15%이하 {100*(x.fwd60<-.15).mean():4.1f}% -30%이하 {100*(x.fwd60<-.30).mean():4.1f}% 보유 중 최저 중앙 {100*x.fwd_min60.median():5.1f}% | 2019~ 60일↑ {100*(v.fwd60>0).mean():4.1f}% 평균 {100*v.fwd60.mean():5.2f}%")
    print(f"\n#### {mk} 낙폭 수준별 성적 (당시 대형주)")
    print(" 아무 날              ", line(f))
    for k, nm in ((1, "매수 1차 (모든 날)"), (2, "매수 2차 (모든 날)"), (3, "매수 3차, 최대낙폭 이내"), (4, "3년 최대 낙폭 초과")):
        print(f" {nm:18s}", line(f[f.lvl == k]))
    print(" 최대 낙폭 초과 첫 진입 ", line(f[f.deep_evt]))
    e = f[f.deep_evt]
    print("   + 시장도 급락(지수 -10%)", line(e[e.idx_dd60 < -0.10])); print("   + 시장은 멀쩡       ", line(e[e.idx_dd60 >= -0.10]))
    print("   + 고점 대비 -40% 이상  ", line(e[e.depth >= 0.40])); print("   + 고점 대비 -40% 미만  ", line(e[e.depth < 0.40]))
    yr = e.groupby(e.date.dt.year).fwd60.agg(["size", lambda s: (s > 0).mean(), "mean"])
    print("   연도별(건수/60일↑/평균):", " ".join(f"{y}:{int(a)}/{100*b:.0f}%/{100*c:+.0f}%" for y, (a, b, c) in yr.iterrows()))
    # 목표가(변동성 기준)가 상황별로도 말한 확률대로 닿았나: 매일의 '그날 사면' 기준, 전체 분포의 z 로 평가
    pl = json.loads((ROOT / f"data/stats_{mk}.json").read_text(encoding="utf-8"))["plan"]
    z = f.fwd_max60 / (f.vol60 * np.sqrt(60))
    f["r70"], f["r50"] = z >= pl["z"][0], z >= pl["z"][1]
    f["volq"] = f.groupby("date").vol60.rank(pct=True)
    g = f[f.bz >= 1]
    print(f" [목표가 도달률 (종가 기준, 매수 구간의 모든 날)] 전체 {100*g.r70.mean():.1f}% / {100*g.r50.mean():.1f}%")
    for nm, m in (("1차", g.lvl == 1), ("2차", g.lvl == 2), ("3차", g.lvl == 3), ("최대 낙폭 초과", g.lvl == 4), ("변동성 상위 20%", g.volq >= .8), ("변동성 하위 20%", g.volq <= .2),
                  ("목표 +30% 이상", pl["z"][1] * g.vol60 * np.sqrt(60) >= .30)):
        x = g[m]; print(f"   {nm:12s} n={len(x):7,d} 보수적 {100*x.r70.mean():4.1f}% 기본 {100*x.r50.mean():4.1f}% | 기본 목표 평균 +{100*(pl['z'][1]*x.vol60*np.sqrt(60)).mean():.1f}%")
