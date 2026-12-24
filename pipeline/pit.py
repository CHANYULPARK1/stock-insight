"""'그 당시 실제 대형주였던 종목' 기준으로 과거 성적표를 만든다 (생존 편향 줄이기).

왜: 지금 지수에 있는 종목만으로 과거를 계산하면, 그동안 망하거나 밀려난 종목이 빠져서 성적이 실제보다 좋게 나온다.
- 미국: 현재 S&P 500 종목은 '편입일 이후'만, 편출된 종목은 '편입 기간 동안' 포함 (야후에 시세가 남은 종목만)
- 한국: 현재 상장 전 종목 중, 매달 '당시 시가총액(추정) 코스피 200위 + 코스닥 50위'였던 종목만
- 남는 한계: 상장폐지·인수합병으로 시세가 사라진 종목은 여전히 빠져 있다 (실제 성적은 이보다 조금 더 낮을 수 있음)

실행:  python pipeline/pit.py            -> 기준 데이터 준비 + 성적표(data/stats_<시장>.json) 저장
       python pipeline/pit.py --refresh  -> 한국 전 종목 시세를 새로 받은 뒤 같은 작업 (10~15분)
"""
from __future__ import annotations

import io
import json
import re
import sys
import warnings

import numpy as np
import pandas as pd
import requests

import build as B
import download as D
import features as F

warnings.filterwarnings("ignore")
DATA = F.DATA
UA = {"User-Agent": "Mozilla/5.0 (personal stock research script)"}
COST = {"US": 0.002, "KR": 0.005}      # 왕복 거래비용 가정 (수수료·세금·호가 차이)
H = 60                                  # 계획 보유 기간(거래일)
FAR = pd.Timestamp("2100-01-01")


def ready(mk: str) -> bool:
    return (DATA / f"prices_{mk}PIT.parquet").exists() and (DATA / f"spans_{mk}.csv").exists()


# ---------------------------------------------------------------- 기준 데이터 준비
def prepare_us() -> None:
    px = pd.read_parquet(DATA / "prices_US.parquet")
    cur = set(px.ticker.unique())
    spans = []
    try:
        html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=UA, timeout=30).text
        wk = pd.read_html(io.StringIO(html))[0]
        added = dict(zip(wk.Symbol.str.replace(".", "-", regex=False), pd.to_datetime(wk["Date added"], errors="coerce")))
    except Exception as e:                       # 접속 실패 시 이전 결과 재사용
        print("wiki fail", e)
        if (DATA / "spans_US.csv").exists():
            return
        raise
    for t in cur:
        if t in added:                           # S&P 500 밖의 나스닥 추가 종목은 통계에서 제외
            s = added[t]
            spans.append((t, pd.Timestamp("2000-01-01") if pd.isna(s) else s, FAR))
    frames = [px]
    ivp, xp = DATA / "sp500_intervals.csv", DATA / "prices_USX.parquet"
    if ivp.exists() and xp.exists():
        iv = pd.read_csv(ivp, parse_dates=["start_date", "end_date"])
        iv["ticker"] = iv.ticker.str.replace(".", "-", regex=False)
        xx = pd.read_parquet(xp)
        first = xx.groupby("ticker").date.min()
        okx = set()
        for r in iv[iv.end_date >= "2011-01-01"].itertuples():
            if r.ticker in cur or r.ticker not in first.index:
                continue
            if first[r.ticker] > max(r.start_date, pd.Timestamp("2010-01-04")) + pd.Timedelta(days=45):
                continue                         # 같은 기호를 다른 회사가 다시 쓰는 경우
            spans.append((r.ticker, r.start_date, r.end_date))
            okx.add(r.ticker)
        frames.append(xx[xx.ticker.isin(okx)])
        print("US 편출 종목 포함", len(okx))
    pd.concat(frames).to_parquet(DATA / "prices_USPIT.parquet", index=False)
    pd.DataFrame(spans, columns=["ticker", "s", "e"]).to_csv(DATA / "spans_US.csv", index=False)


def refresh_kr() -> None:
    rows = []
    for mk, suf in (("KOSPI", ".KS"), ("KOSDAQ", ".KQ")):
        for page in range(1, 40):
            st = requests.get(f"https://m.stock.naver.com/api/stocks/marketValue/{mk}?page={page}&pageSize=100",
                              headers=UA, timeout=30).json().get("stocks", [])
            if not st:
                break
            for s in st:
                code, name = s["itemCode"], s["stockName"]
                if s.get("stockEndType") != "stock" or not re.fullmatch(r"\d{5}0", code):
                    continue
                if re.search(r"(스팩|리츠)", name) or re.search(r"우[A-C]?$", name):
                    continue
                rows.append({"ticker": code + suf, "name": name,
                             "cap": float(str(s.get("marketValue", "0")).replace(",", "") or 0)})
    u = pd.DataFrame(rows).drop_duplicates("ticker")
    u[["ticker", "cap"]].to_csv(DATA / "kr_cap_now.csv", index=False)
    D.fetch(u.ticker.tolist()).to_parquet(DATA / "prices_KRALL.parquet", index=False)


def prepare_kr() -> None:
    px = pd.read_parquet(DATA / "prices_KRALL.parquet")
    px = px[(px.close > 0) & (px.volume >= 0)].sort_values(["ticker", "date"])
    cap = pd.read_csv(DATA / "kr_cap_now.csv").set_index("ticker").cap
    lastc = px.groupby("ticker").close.last()
    # 당시 시가총액 추정 = 현재 시가총액 x (당시 수정주가 / 현재 수정주가)
    px["capest"] = px.ticker.map(cap) * px.close / px.ticker.map(lastc)
    px["ym"] = px.date.dt.to_period("M")
    snap = px[px.date.isin(px.groupby("ym").date.min().values)].copy()
    snap["kq"] = snap.ticker.str.endswith(".KQ")
    snap["rk"] = snap.groupby(["date", "kq"]).capest.rank(ascending=False)
    snap = snap[((~snap.kq) & (snap.rk <= 200)) | (snap.kq & (snap.rk <= 50))]
    spans = []
    for t, g in snap.groupby("ticker"):
        ms = sorted(g.ym.unique())
        s = p = ms[0]
        for m in ms[1:] + [None]:
            if m is None or m != p + 1:
                spans.append((t, s.start_time, (p + 1).start_time))
                s = m
            p = m
    sp = pd.DataFrame(spans, columns=["ticker", "s", "e"])
    sp.to_csv(DATA / "spans_KR.csv", index=False)
    px[px.ticker.isin(set(sp.ticker))][["date", "ticker", "open", "high", "low", "close", "volume"]] \
        .to_parquet(DATA / "prices_KRPIT.parquet", index=False)
    print("KR 당시 대형주였던 적 있는 종목", sp.ticker.nunique())


def frame(mk: str) -> pd.DataFrame:
    """신호까지 계산한 표 + member(그날 실제 대형주였는지) 열."""
    f = B.add_signals(F.build(mk + "PIT"))
    sp = pd.read_csv(DATA / f"spans_{mk}.csv", parse_dates=["s", "e"])
    by = {t: g[["s", "e"]].values for t, g in sp.groupby("ticker")}
    member = np.zeros(len(f), bool)
    dates = f.date.values
    for t, idx in f.groupby("ticker", sort=False).indices.items():
        for s, e in by.get(t, ()):
            member[idx] |= (dates[idx] >= s) & (dates[idx] < e)
    f["member"] = member
    f["market"] = mk
    return f


# ---------------------------------------------------------------- 매수 구간 진입 후 매도 계획 성적
def _table(vol, mx, lo, nb=5):
    """변동성 구간별 반등폭·하락폭 분위수 표. (변동성이 2배라고 반등폭이 2배가 되지는 않아서, 구간별로 직접 잰다)"""
    edges = np.quantile(vol, np.linspace(0, 1, nb + 1)[1:-1])
    b = np.searchsorted(edges, vol)
    t = {"vol": [], "q30": [], "q50": [], "d50": [], "d25": [], "d10": []}
    for k in range(nb):
        m = b == k
        if m.sum() < 30:
            continue
        t["vol"].append(float(np.median(vol[m])))
        t["q30"].append(float(np.quantile(mx[m], 0.3))); t["q50"].append(float(np.quantile(mx[m], 0.5)))
        for q, key in ((0.5, "d50"), (0.25, "d25"), (0.1, "d10")):
            t[key].append(float(np.quantile(lo[m], q)))
    return t


def target_of(t: dict, vol, key: str):
    """표에서 이 종목 변동성에 해당하는 값을 읽는다(구간 사이는 직선으로 잇는다)."""
    return np.interp(vol, t["vol"], t[key])


def plan_stats(f: pd.DataFrame, mk: str) -> dict:
    """적정 매수가(= 평소 눌림의 깊은 5% 지점) 아래로 처음 내려온 다음 날 시가에 샀을 때의 성적.

    목표가 = 매수가 x (1 + 반등폭).  반등폭은 '변동성이 비슷했던 과거 사례'의 60일 내 최고 반등폭 분포에서
    30% 지점(=과거 70%가 도달) / 50% 지점(=절반이 도달).  검증은 매달 '그 전에 결과가 확정된 사례'만으로 표를 만들어 진행.
    """
    c = COST[mk]
    f = f[f.ret1.abs() < 0.4]
    rows, HI, LO, CL, OP = [], [], [], [], []
    for t, d in f.groupby("ticker", sort=False):
        d = d.reset_index(drop=True)
        hi, lo, cl, op = d.high.values, d.low.values, d.close.values, d.open.values
        z = (d.bz3_evt & d.member).values
        last = -99
        for i in np.flatnonzero(z):
            if i - last <= 20 or i + H + 1 >= len(d):
                continue
            e, v = op[i + 1], d.vol60.values[i]
            if not (e > 0 and v > 0):
                continue
            last = i
            rows.append((d.date.values[i], v))
            HI.append(hi[i + 1:i + H + 1] / e); LO.append(lo[i + 1:i + H + 1] / e)
            CL.append(cl[i + 1:i + H + 1] / e); OP.append(op[i + 1:i + H + 1] / e)
    r = pd.DataFrame(rows, columns=["date", "vol"])
    o = np.argsort(r.date.values, kind="stable")
    r = r.iloc[o].reset_index(drop=True)
    HI, LO, CL, OP = np.array(HI)[o], np.array(LO)[o], np.array(CL)[o], np.array(OP)[o]
    vol, mx, mn = r.vol.values, HI.max(1) - 1, LO.min(1) - 1
    dates = r.date.values
    done = dates + np.timedelta64(90, "D")
    T = np.full((len(r), 2), np.nan)
    for per, idx in r.groupby(pd.to_datetime(r.date).dt.to_period("M")).groups.items():
        k = np.searchsorted(done, np.datetime64(per.start_time), side="right")
        if k >= 300:
            tb = _table(vol[:k], mx[:k], mn[:k])
            T[idx, 0], T[idx, 1] = target_of(tb, vol[idx], "q30"), target_of(tb, vol[idx], "q50")
    ok = ~np.isnan(T[:, 0])
    val = ok & (dates >= np.datetime64(B.SPLIT))

    def sim(tgt=None, half=None, stop=None):
        out, days = np.empty(len(r)), np.empty(len(r))
        for i in range(len(r)):
            ret, pos, dx = 0.0, 1.0, H
            for d in range(H):
                if stop is not None and LO[i, d] <= 1 - stop:
                    ret += pos * (min(OP[i, d], 1 - stop) - 1); pos = 0; dx = d + 1; break
                if half is not None and pos == 1.0 and HI[i, d] >= 1 + half[i]:
                    ret += 0.5 * half[i]; pos = 0.5
                if tgt is not None and HI[i, d] >= 1 + tgt[i]:
                    ret += pos * tgt[i]; pos = 0; dx = d + 1; break
            if pos > 0:
                ret += pos * (CL[i, -1] - 1)
            out[i], days[i] = ret - c, dx
        return out, days

    def rule(**kw):
        x, dy = sim(**kw)
        return {"mean": B.pct(x[ok].mean()), "win": B.pct((x[ok] > 0).mean()), "bad10": B.pct(np.quantile(x[ok], 0.1)),
                "days": round(float(dy[ok].mean())), "meanVal": B.pct(x[val].mean()), "winVal": B.pct((x[val] > 0).mean())}

    reach = HI.max(1)[:, None] >= 1 + T
    yr = pd.Series(reach[ok, 0]).groupby(pd.to_datetime(dates[ok]).year.values).mean()
    vq = np.searchsorted(np.quantile(vol[ok], [1 / 3, 2 / 3]), vol)           # 변동성 낮음/중간/높음 별로도 맞는지
    by_vol = [[B.pct(reach[ok & (vq == k), 0].mean()), B.pct(reach[ok & (vq == k), 1].mean()),
               B.pct(np.nanmean(T[ok & (vq == k), 1]))] for k in range(3)]
    return {"n": int(ok.sum()), "nVal": int(val.sum()), "cost": c * 100, "h": H,
            "table": {k: [B.num(x, 4) for x in v] for k, v in _table(vol, mx, mn, 6).items()},   # 오늘 목표가 계산에 쓰는 표
            "reach": [B.pct(reach[ok, 0].mean()), B.pct(reach[ok, 1].mean())],
            "reachVal": [B.pct(reach[val, 0].mean()), B.pct(reach[val, 1].mean())],
            "reachYr": [round(100 * yr.min()), round(100 * yr.max())], "reachVol": by_vol,
            "tgtAvg": [B.pct(np.nanmean(T[ok, 0])), B.pct(np.nanmean(T[ok, 1]))],
            "dd": [B.pct(x) for x in np.quantile(mn[ok], [0.5, 0.25, 0.1])],
            "hold": rule(), "t70": rule(tgt=T[:, 0]), "t50": rule(tgt=T[:, 1]), "half": rule(half=T[:, 0]),
            "stop15": rule(stop=0.15)}


def level_stats(m: pd.DataFrame) -> dict:
    """가격 수준별 '그 상태였던 모든 날'의 3개월 뒤 성적. (첫 진입일만 보면 좋아 보이는 착시를 피하려고 모든 날로 센다)"""
    x = m[m.fwd60.notna() & (m.ret1.abs() < 0.4) & m.dq80.notna()]
    deep = x.depth >= x.dmax
    panic = x.idx_dd60 < -0.10

    def one(g):
        return {"n": int(len(g)), "win60": B.pct((g.fwd60 > 0).mean()), "mean60": B.pct(g.fwd60.mean()),
                "bad15": B.pct((g.fwd60 < -0.15).mean()), "bad30": B.pct((g.fwd60 < -0.30).mean()),
                "min60": B.pct(g.fwd_min60.median())}
    return {"any": one(x), "w1": one(x[(x.bz == 1)]), "w2": one(x[(x.bz == 2)]), "buy": one(x[(x.bz == 3) & ~deep]),
            "deep": one(x[deep]), "deepPanic": one(x[deep & panic]), "deepCalm": one(x[deep & ~panic]),
            "buyPanic": one(x[(x.bz == 3) & panic]), "buyCalm": one(x[(x.bz == 3) & ~panic]),
            "anyPanic": one(x[panic]), "anyCalm": one(x[~panic]),
            "restPanic": one(x[(x.bz < 3) & panic])}


def main() -> None:
    if "--refresh" in sys.argv:
        refresh_kr()
    prepare_us()
    if (DATA / "prices_KRALL.parquet").exists():
        prepare_kr()
    for mk in ("US", "KR"):
        if not ready(mk):
            print(mk, "기준 데이터 없음 - 건너뜀")
            continue
        f = frame(mk)
        m = f[f.member]
        st = B.stats(m)
        st["plan"] = plan_stats(f, mk)
        st["level"] = level_stats(m)
        st["pit"] = {"tickers": int(m.ticker.nunique()), "from": m.date.min().strftime("%Y-%m-%d"),
                     "to": m.date.max().strftime("%Y-%m-%d")}
        (DATA / f"stats_{mk}.json").write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
        p = st["plan"]
        print(mk, "members", st["pit"], "\n  level", {k: (v["n"], v["win60"], v["mean60"], v["bad30"]) for k, v in st["level"].items()},
              "\n  plan n", p["n"], "table", p["table"], "\n  reach", p["reach"], p["reachVal"], p["reachYr"], "by vol", p["reachVol"], "dd", p["dd"],
              "\n  hold", p["hold"], "\n  t70", p["t70"], "\n  t50", p["t50"], "\n  half", p["half"], "\n  stop15", p["stop15"])

if __name__ == "__main__":
    main()
