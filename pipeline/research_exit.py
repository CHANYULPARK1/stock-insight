"""매도 규칙 비교. 매수 = 매수 구간 첫 진입 다음 날 시가.

1) 목표가를 정하는 방법 3가지가 '말한 확률대로' 닿는지 (70% 도달 목표 / 50% 도달 목표)
   own  : 그 종목의 과거 진입 사례 반등폭 (5건 이상일 때, 아니면 pool)
   pool : 시장 전체 과거 사례 반등폭
   vol  : 시장 전체 과거 사례의 '변동성 대비 반등폭' x 이 종목의 현재 변동성
2) 매도 규칙별 성적 (거래비용 포함)
모든 기준은 그 시점 이전에 결과가 확정된 사례만 사용.
"""
import sys, warnings
import numpy as np, pandas as pd
import features as F, build as B
warnings.filterwarnings("ignore")
COST = {"US": 0.002, "KR": 0.005}
H = 60

def events(f):
    f = f[f.ret1.abs() < 0.4]
    rows, HI, LO, CL, OP = [], [], [], [], []
    for t, d in f.groupby("ticker", sort=False):
        d = d.reset_index(drop=True)
        hi, lo, cl, op = d.high.values, d.low.values, d.close.values, d.open.values
        z = (d.bz1_evt | d.bz2_evt | d.bz3_evt).values
        last = -99
        for i in np.flatnonzero(z):
            if i - last <= 20 or i + H + 1 >= len(d): continue
            last = i; e = op[i + 1]
            if not e > 0: continue
            rows.append((d.date.values[i], t, int(d.bz.values[i]), float(d.vol60.values[i]), d.tstate.values[i]))
            HI.append(hi[i+1:i+H+1] / e); LO.append(lo[i+1:i+H+1] / e); CL.append(cl[i+1:i+H+1] / e); OP.append(op[i+1:i+H+1] / e)
    r = pd.DataFrame(rows, columns=["date", "t", "bz", "vol", "ts"])
    return r, np.array(HI), np.array(LO), np.array(CL), np.array(OP)

for mk in (sys.argv[1:] or ["US", "KR"]):
    f = B.add_signals(F.build(mk))
    r, HI, LO, CL, OP = events(f)
    o = np.argsort(r.date.values, kind="stable"); r = r.iloc[o].reset_index(drop=True); HI, LO, CL, OP = HI[o], LO[o], CL[o], OP[o]
    c = COST[mk]
    r["mx"] = HI.max(1) - 1; r["z"] = r.mx / (r.vol * np.sqrt(H)); r["hold"] = CL[:, -1] - 1
    dates = r.date.values; done = dates + np.timedelta64(90, "D")
    # 목표가 (30% 분위 = 70% 도달 / 50% 분위 = 50% 도달)
    T = {m: np.full((len(r), 2), np.nan) for m in ("own", "pool", "vol")}
    months = pd.to_datetime(r.date).dt.to_period("M")
    own_hist = {}
    for per, idx in r.groupby(months).groups.items():
        k = np.searchsorted(done, np.datetime64(per.start_time), side="right")   # (정렬이 date 기준이라 근사) 월초 이전 확정 사례
        if k < 300: continue
        pool = r.iloc[max(0, k - 6000):k]
        pq = pool.mx.quantile([.3, .5]).values; zq = pool.z.quantile([.3, .5]).values
        for i in idx:
            T["pool"][i] = pq; T["vol"][i] = zq * r.vol.values[i] * np.sqrt(H)
    for t, g in r.groupby("t"):
        ii = g.index.values
        for n, i in enumerate(ii):
            past = [r.mx.values[j] for j in ii[:n] if done[j] <= dates[i]]
            T["own"][i] = np.quantile(past, [.3, .5]) if len(past) >= 5 else T["pool"][i]
    ok = ~np.isnan(T["pool"][:, 0]); val = ok & (dates >= np.datetime64("2019-01-01"))
    print(f"\n##### {mk}  사례 {ok.sum()} (2019~ {val.sum()})  거래비용 {c*100:.1f}%")
    print(" [목표가 도달률: 말한 확률(70% / 50%)대로 닿았나]")
    for m in T:
        reach = HI.max(1)[:, None] >= 1 + T[m]
        yr = pd.Series(reach[ok, 0]).groupby(pd.to_datetime(dates[ok]).year.values).mean()
        print(f"  {m:5s} 목표 평균 +{100*np.nanmean(T[m][ok,0]):4.1f}% / +{100*np.nanmean(T[m][ok,1]):4.1f}% | 전체 {100*reach[ok,0].mean():4.1f}% / {100*reach[ok,1].mean():4.1f}% "
              f"| 2019~ {100*reach[val,0].mean():4.1f}% / {100*reach[val,1].mean():4.1f}% | 보수적 목표 연도별 최저 {100*yr.min():.0f}% 최고 {100*yr.max():.0f}%")
    # 매도 규칙
    def sim(tgt=None, stop=None, half=None, trail=None):
        out = np.empty(len(r)); days = np.empty(len(r))
        for i in range(len(r)):
            ret, d_exit, pos, peak = 0.0, H, 1.0, 1.0
            for d in range(H):
                if stop is not None and LO[i, d] <= 1 - stop:
                    ret += pos * (min(OP[i, d], 1 - stop) - 1); pos = 0; d_exit = d + 1; break
                if trail is not None and d > 0 and LO[i, d] <= peak * (1 - trail):
                    ret += pos * (min(OP[i, d], peak * (1 - trail)) - 1); pos = 0; d_exit = d + 1; break
                if half is not None and pos == 1.0 and HI[i, d] >= 1 + half[i]:
                    ret += 0.5 * half[i]; pos = 0.5
                if tgt is not None and HI[i, d] >= 1 + tgt[i]:
                    ret += pos * tgt[i]; pos = 0; d_exit = d + 1; break
                peak = max(peak, CL[i, d])
            if pos > 0: ret += pos * (CL[i, -1] - 1)
            out[i] = ret - c; days[i] = d_exit
        return out, days
    best = "vol"
    t70, t50 = T[best][:, 0], T[best][:, 1]
    rules = {"60일 보유": {}, "보수적 목표(70%)에 전량 매도": dict(tgt=t70), "기본 목표(50%)에 전량 매도": dict(tgt=t50),
             "보수적 목표에 절반, 나머지 60일 보유": dict(half=t70), "보수적 목표에 절반 + 기본 목표에 나머지": dict(half=t70, tgt=t50),
             "60일 보유 + 손절 -10%": dict(stop=.10), "60일 보유 + 손절 -15%": dict(stop=.15),
             "보수적 목표 절반 + 손절 -15%": dict(half=t70, stop=.15), "고점 대비 -12% 추적 손절": dict(trail=.12)}
    print(" [매도 규칙별 성적]  평균 수익 / 이익으로 끝난 비율 / 하위 10% 수익 / 평균 보유일 / 하루당 수익(bp) -- 전체 | 2019~")
    for name, kw in rules.items():
        x, dy = sim(**kw)
        s = lambda m: f"{100*x[m].mean():5.2f}% / {100*(x[m]>0).mean():4.1f}% / {100*np.quantile(x[m],.1):6.1f}% / {dy[m].mean():4.1f}일 / {1e4*x[m].mean()/dy[m].mean():4.1f}"
        print(f"  {name:28s} {s(ok)} | {s(val)}")
    w = LO.min(1) - 1
    print(f" [보유 중 최저점] 중앙 {100*np.median(w[ok]):.1f}% 하위25% {100*np.quantile(w[ok],.25):.1f}% 하위10% {100*np.quantile(w[ok],.1):.1f}%")
    r.assign(ok=ok).to_parquet(F.DATA / f"exit_{mk}.parquet", index=False)
