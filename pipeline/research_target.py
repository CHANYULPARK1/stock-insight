"""'적정 매수가에 사서 적정 매도가(목표가)에 판다'가 과거에 통했는지 검증.

매수: 매수 구간(1차 이상)에 처음 들어온 다음 날 시가.
목표가: 매수가 x (1 + 그 종목의 '과거' 진입 사례들의 60일 내 최고 반등폭 중앙값).  과거 사례 5건 미만이면 그 시점까지의 시장 전체 중앙값.
        -> 그 날짜 이전에 결과가 확정된 사례만 사용 (미래 정보 없음)
"""
import sys, warnings
import numpy as np, pandas as pd
import features as F, build as B
warnings.filterwarnings("ignore")
COST = {"US": 0.002, "KR": 0.005}       # 왕복 거래비용 가정 (수수료·세금·호가 차이)
for mk in (sys.argv[1:] or ["US", "KR"]):
    f = B.add_signals(F.build(mk))
    f = f[f.ret1.abs() < 0.4]
    f["zevt"] = f.bz1_evt | f.bz2_evt | f.bz3_evt
    # 종목 안에서 20일 내 재진입은 같은 사례로 본다
    rows = []
    pooled = []          # (결과 확정일, 최고 반등폭)
    ev_all = f[f.zevt & f.fwd_max60.notna()].sort_values("date")
    pool_dates = ev_all.date.values + np.timedelta64(90, "D"); pool_vals = ev_all.fwd_max60.values
    order = np.argsort(pool_dates); pool_dates, pool_vals = pool_dates[order], pool_vals[order]
    for t, d in f.groupby("ticker", sort=False):
        d = d.reset_index(drop=True)
        hi, lo, cl, op = d.high.values, d.low.values, d.close.values, d.open.values
        idx = np.flatnonzero(d.zevt.values); last = -99; past = []
        for i in idx:
            if i - last <= 20 or i + 61 >= len(d): continue
            last = i
            entry = op[i + 1]
            done = [m for (j, m) in past if j + 61 <= i]
            if len(done) >= 5: reb = float(np.median(done)); src = "own"
            else:
                k = np.searchsorted(pool_dates, np.datetime64(d.date.values[i]))
                if k < 200: past.append((i, hi[i+1:i+61].max() / entry - 1)); continue
                reb = float(np.median(pool_vals[max(0, k-5000):k])); src = "mkt"
            tgt = entry * (1 + reb)
            w_hi, w_lo, w_cl = hi[i+1:i+61], lo[i+1:i+61], cl[i+1:i+61]
            hit = np.flatnonzero(w_hi >= tgt)
            hd = int(hit[0]) if len(hit) else -1
            ret_plan = reb if hd >= 0 else w_cl[-1] / entry - 1                      # 목표가 매도, 못 닿으면 60일째 종가
            worst = (w_lo[:hd+1].min() if hd >= 0 else w_lo.min()) / entry - 1
            rows.append((d.date.values[i], t, int(d.bz.values[i]), src, reb, hd, ret_plan, w_cl[-1] / entry - 1, worst))
            past.append((i, w_hi.max() / entry - 1))
    r = pd.DataFrame(rows, columns=["date", "t", "bz", "src", "reb", "hd", "plan", "hold", "worst"])
    c = COST[mk]
    def rep(x, name):
        h = x[x.hd >= 0]
        print(f" {name:14s} n={len(x):6d} 목표가 평균 +{100*x.reb.mean():4.1f}% | 60일 내 도달 {100*(x.hd>=0).mean():4.1f}% (보통 {h.hd.median():.0f}일) "
              f"| 미도달 시 평균 {100*x[x.hd<0].hold.mean():6.1f}% | 계획대로 평균 {100*(x.plan.mean()-c):5.2f}% vs 60일 보유 {100*(x.hold.mean()-c):5.2f}% "
              f"| 손실로 끝난 비율 {100*(x.plan-c<0).mean():4.1f}% | 중간 최저 중앙 {100*x.worst.median():5.1f}% 하위10% {100*x.worst.quantile(.1):5.1f}%")
    print(f"\n##### {mk} (거래비용 {c*100:.1f}% 반영)")
    rep(r, "전체"); rep(r[r.date < np.datetime64("2019-01-01")], "~2018"); rep(r[r.date >= np.datetime64("2019-01-01")], "2019~")
    for k in (1, 2, 3): rep(r[r.bz == k], f"매수 {k}차 진입")
    rep(r[r.src == "own"], "종목 자체 기록"); rep(r[r.src == "mkt"], "시장 평균 사용")
    y = r.groupby(pd.to_datetime(r.date).dt.year).agg(n=("plan", "size"), hit=("hd", lambda s: (s >= 0).mean()), plan=("plan", "mean"))
    print(" 연도별 도달률/계획 수익:", " ".join(f"{a}:{100*b.hit:.0f}%/{100*b.plan:+.1f}%({int(b.n)})" for a, b in y.iterrows()))
