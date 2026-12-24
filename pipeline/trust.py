"""매수 구간 신뢰도: '적정 매수가 아래'인 종목을 높음/보통/낮음으로 나눈다.

왜: 적정 매수가 아래라는 것만으로는 평온한 시장에서 아무 날에 산 것과 성적이 비슷했다. 조건을 더하면 갈렸다.
규칙(기준값은 고정, 과거 데이터에 다시 맞추지 않는다)
- 평온한 시장
    낮음: 혼자 빠짐(같은 날 적정 매수가 아래인 종목이 전체의 5% 미만) / 5일 안에 하루 -8% 이상 급락 / AI 확률 50% 미만
    높음: 다 같이 빠짐(15% 이상) + 변동성 낮은 절반
- 시장 급락기(지수 60일 고점 대비 -10% 이상)
    미국: 높음 (AI 확률 50% 미만이면 낮음)
    한국: 1년 수익률이 플러스면 낮음(오르다 꺾인 종목). 마이너스이고 과매도(RSI<30)거나 변동성이 낮으면 높음
각 조건은 2018년까지/2019년 이후 두 기간 모두에서 같은 방향으로 차이가 났을 때만 쓴다(use). 안 버틴 조건은 자동으로 빠진다.

실행:  python pipeline/trust.py   -> data/stats_<시장>.json 에 trust 항목을 채운다 (pit.py, train.py 다음에 실행)
"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ALONE, TOGETHER, SHOCK, AI_LOW = 0.05, 0.15, -0.08, 0.50
CONDS = ("alone", "together", "lowvol", "shock", "ai", "krup", "krsold")
WHY = {"alone": "혼자 빠짐", "shock": "하루 급락", "ai": "AI 확률 낮음", "krup": "오르다 꺾임"}


def add_cols(f: pd.DataFrame, member=None) -> pd.DataFrame:
    g = f.groupby("ticker", sort=False)
    f["ret250"] = g.close.pct_change(250)
    f["min5"] = g.ret1.transform(lambda r: r.rolling(5).min())
    in3 = (f.bz == 3).astype(float)
    if member is not None:                      # 과거 검증: 그날 실제 대형주였던 종목끼리만 비교
        f["volq"] = f.vol60.where(member).groupby(f.date).rank(pct=True)
        f["zshare"] = in3.where(member).groupby(f.date).transform("mean")
    else:
        f["volq"] = f.groupby("date").vol60.rank(pct=True)
        f["zshare"] = in3.groupby(f.date).transform("mean")
    return f


def flags(a: pd.DataFrame, mk: str) -> dict:
    """조건별 해당 여부. p(AI 확률) 열이 없거나 비어 있으면 ai 조건은 해당 없음."""
    panic = (a.idx_dd60 < -0.10).values
    p = a.p.values if "p" in a else np.full(len(a), np.nan)
    kr = mk == "KR"
    lowvol = (a.volq < 0.5).values
    return {"panic": panic,
            "alone": ~panic & (a.zshare < ALONE).values, "together": ~panic & (a.zshare >= TOGETHER).values,
            "lowvol": lowvol, "shock": ~panic & (a.min5 <= SHOCK).values,
            "ai": np.nan_to_num(p, nan=1.0) < AI_LOW,
            "krup": kr & panic & (a.ret250 > 0).values,
            "krsold": kr & panic & (a.ret250 <= 0).values & ((a.rsi14 < 30).values | lowvol)}


def grade(a: pd.DataFrame, mk: str, use: dict | None = None):
    """등급 배열(h/m/l)과 조건 표."""
    fl = flags(a, mk)
    on = lambda k: fl[k] if (use is None or use.get(k, False)) else np.zeros(len(a), bool)
    panic = fl["panic"]
    low = on("alone") | on("shock") | on("ai") | on("krup")
    if use is None or use.get("together") or use.get("lowvol"):
        calm_high = ~panic
        for k in ("together", "lowvol"):
            if use is None or use.get(k):
                calm_high = calm_high & fl[k]
    else:
        calm_high = np.zeros(len(a), bool)
    if mk == "KR":
        panic_high = on("krsold") if (use is None or use.get("krsold")) else panic & (a.ret250 <= 0).values
    else:
        panic_high = panic
    high = np.where(panic, panic_high, calm_high)
    return np.where(low, "l", np.where(high, "h", "m")), fl


def _one(g: pd.DataFrame) -> dict:
    import build as B
    if len(g) < 100:
        return {"n": int(len(g))}
    return {"n": int(len(g)), "win60": B.pct((g.fwd60 > 0).mean()), "mean60": B.pct(g.fwd60.mean()),
            "bad15": B.pct((g.fwd60 < -0.15).mean()), "bad30": B.pct((g.fwd60 < -0.30).mean())}


def stats(f: pd.DataFrame, mk: str) -> dict:
    """과거(당시 실제 대형주 기준) 등급별 3개월 뒤 성적. f = pit.frame(mk)."""
    import build as B
    import pit as P
    f = add_cols(f, f.member)
    a = f[f.member & f.fwd60.notna() & (f.ret1.abs() < 0.4) & (f.bz == 3)].copy()
    op = P.DATA / f"oos_{mk}PIT.parquet"
    if op.exists():
        a = a.merge(pd.read_parquet(op), on=["date", "ticker"], how="left")
    _, fl = grade(a, mk)
    panic = fl["panic"]
    # 조건별로 두 기간 모두에서 버티는지 (AI 는 예측 기록이 2019년부터라 2019~2022 / 2023~ 으로 나눈다)
    sign = {"alone": -1, "together": 1, "lowvol": 1, "shock": -1, "ai": -1, "krup": -1, "krsold": 1}
    scope = {"alone": ~panic, "together": ~panic, "lowvol": ~panic, "shock": ~panic,
             "ai": a.p.notna().values if "p" in a else np.zeros(len(a), bool), "krup": panic,
             "krsold": panic & (a.ret250 <= 0).values}
    use, cond = {}, {}
    for k in CONDS:
        cut = "2023-01-01" if k == "ai" else B.SPLIT
        res, ok = [], True
        for per in ((a.date < cut).values, (a.date >= cut).values):
            c, r = a[scope[k] & fl[k] & per], a[scope[k] & ~fl[k] & per]
            if len(c) < 300 or len(r) < 300:
                ok = False
                res.append([int(len(c)), None, None, None, None])
                continue
            wc, wr = 100 * (c.fwd60 > 0).mean(), 100 * (r.fwd60 > 0).mean()
            bc, br = 100 * (c.fwd60 < -0.30).mean(), 100 * (r.fwd60 < -0.30).mean()
            res.append([int(len(c)), round(wc, 1), round(wr, 1), round(bc, 1), round(br, 1)])
            ok &= bool(sign[k] * (wc - wr) >= 2 or sign[k] * (br - bc) >= 1.5)
        use[k], cond[k] = bool(ok), res
    if mk != "KR":
        use["krup"] = use["krsold"] = False
    a["g"], _ = grade(a, mk, use)
    a["panic"] = panic
    out = {"use": use, "cond": cond, "g": {}, "all": _one(a), "why": {}}
    for gr in "hml":
        y = a[a.g == gr]
        yr = y.groupby(y.date.dt.year).fwd60.agg(n="size", win=lambda v: 100 * (v > 0).mean())
        yr = yr[yr.n >= 200]
        out["g"][gr] = {**_one(y), "calm": _one(y[~y.panic]), "panic": _one(y[y.panic]),
                        "early": _one(y[y.date < B.SPLIT]), "late": _one(y[y.date >= B.SPLIT]),
                        "yMin": None if yr.empty else round(float(yr.win.min())), "yMax": None if yr.empty else round(float(yr.win.max())),
                        "yN": int(len(yr)), "yLow": int((yr.win < 50).sum()),
                        "panicShare": B.pct(y.panic.mean()) if len(y) else None}
    pv = a.pivot_table(index=a.date.dt.year, columns="g", values="fwd60",
                       aggfunc=lambda v: 100 * (v > 0).mean() if len(v) >= 200 else np.nan)
    d = (pv["h"] - pv["l"]).dropna() if {"h", "l"} <= set(pv.columns) else pd.Series(dtype=float)
    out["yrs"] = [int((d > 0).sum()), int(len(d))]
    for k in WHY:
        if use.get(k):
            out["why"][k] = _one(a[fl[k]])
    out["why"]["hivol"] = _one(a[~panic & ~fl["lowvol"]])
    out["why"]["lowvol"] = _one(a[~panic & fl["lowvol"]])
    return out


def today(f: pd.DataFrame, mk: str, ai: dict, tstats: dict | None) -> dict:
    """오늘 적정 매수가 아래인 종목의 등급과 근거. f = 앱에 보이는 종목 전체(build.py 의 표)."""
    if not tstats:
        return {}
    use = tstats["use"]
    f = add_cols(f)
    a = f.groupby("ticker", sort=False).tail(1)
    a = a[a.bz == 3].copy()
    if a.empty:
        return {}
    a["p"] = a.ticker.map(ai) if ai else np.nan
    g, fl = grade(a, mk, use)
    out = {}
    for i, r in enumerate(a.itertuples()):
        pn, fs, why = bool(fl["panic"][i]), [], [k for k in WHY if use.get(k) and fl[k][i]]
        add = lambda label, value, s: fs.append({"l": label, "v": value, "s": s})
        if pn:
            add("시장 상황", "시장 전체가 급락 중", "good")
            if mk == "KR" and r.ret250 == r.ret250:
                add("최근 1년 주가", f"{r.ret250 * 100:+.0f}% · " + ("오르다 꺾인 종목" if r.ret250 > 0 else "이미 많이 빠져 있던 종목"),
                    "bad" if r.ret250 > 0 else "good")
                add("과매도·변동성", "과매도이거나 변동성이 낮음" if (r.rsi14 < 30 or r.volq < 0.5) else "과매도 아님 + 변동성 높음",
                    "good" if (r.rsi14 < 30 or r.volq < 0.5) else "mid")
        else:
            z = r.zshare * 100
            add("같이 빠진 종목", f"전체의 {z:.0f}%가 함께 적정 매수가 아래" + (" · 혼자 빠진 편" if r.zshare < ALONE else ""),
                "bad" if r.zshare < ALONE else "good" if r.zshare >= TOGETHER else "mid")
            add("변동성", "낮은 편 (크게 물릴 위험 작음)" if r.volq < 0.5 else "높은 편 (크게 물릴 위험 큼)", "good" if r.volq < 0.5 else "mid")
            add("최근 5일 급락", f"하루 {r.min5 * 100:.1f}% 급락이 있었어요" if r.min5 <= SHOCK else "하루 -8% 넘는 급락 없음",
                "bad" if r.min5 <= SHOCK else "good")
        if use.get("ai") and r.p == r.p:
            add("AI 상승 확률", f"{r.p * 100:.0f}%" + (" · 절반 미만" if r.p < AI_LOW else ""), "bad" if r.p < AI_LOW else "good" if r.p >= 0.6 else "mid")
        out[r.ticker] = {"g": str(g[i]), "why": why, "panic": pn, "f": fs}
    return out


def main() -> None:
    import pit as P
    for mk in (sys.argv[1:] or ["US", "KR"]):
        sp = P.DATA / f"stats_{mk}.json"
        if not (P.ready(mk) and sp.exists()):
            print(mk, "기준 데이터 없음 - 건너뜀")
            continue
        t = stats(P.frame(mk), mk)
        st = json.loads(sp.read_text(encoding="utf-8"))
        st["trust"] = t
        sp.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
        print(mk, "use", t["use"])
        for k, v in t["cond"].items():
            print(f"  {k:9s} [건수, 해당 상승%, 나머지 상승%, 해당 30%손실, 나머지 30%손실] 앞 기간 {v[0]}  뒤 기간 {v[1]}")
        for gr in "hml":
            x = t["g"][gr]
            print(f"  [{gr}]", {k: x.get(k) for k in ("n", "win60", "mean60", "bad15", "bad30", "yMin", "yMax", "yN", "yLow", "panicShare")},
                  "\n      calm", x["calm"], "\n      panic", x["panic"], "\n      early", x["early"], "\n      late", x["late"])
        print("  높음>낮음 해:", t["yrs"], "why", t["why"])


if __name__ == "__main__":
    main()
