"""지표 -> 신호 -> 과거 통계 -> 앱이 읽는 JSON(web/data)을 만든다.

신호 정의 (research_*.py 로 검증한 내용 기준)
- 저점 후보: RSI14 < 35 이고 볼린저밴드 위치 < -1.5
- 저점 점수: 지수 60일 고점 대비 -10% 이상(+2), 지수 RSI<40(+1), 종목 60일 고점 대비 -25%(+1),
            200일선 상승 중(+1), RSI<30 & 밴드 하단 이탈(+1)  -> 강(3+) / 중(2) / 약(0~1)
- 전환: 최근 15일 중 10일 이상 20일선 반대편에 있다가 20일선을 돌파/이탈한 날
- 진짜 전환: 20일 뒤에도 방향이 유지되고, 그 사이 직전 10일 저점(고점)을 종가로 깨지 않음
"""
from __future__ import annotations

import json
import math
import pickle
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import features as F
import mlfeat as M

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "data"
SPLIT = "2019-01-01"          # 이 날짜 이후는 로직을 정할 때 보지 않은 '검증 기간'
GRADES = {0: "약", 1: "약", 2: "중", 3: "강", 4: "강", 5: "강", 6: "강"}
SECTOR_KR = {"Information Technology": "IT", "Health Care": "헬스케어", "Financials": "금융",
             "Consumer Discretionary": "경기소비재", "Consumer Staples": "필수소비재", "Industrials": "산업재",
             "Energy": "에너지", "Utilities": "유틸리티", "Real Estate": "부동산", "Materials": "소재",
             "Communication Services": "통신·미디어"}
SUB_KR = {"Homebuilding": "주택 건설", "Semiconductors": "반도체", "Application Software": "소프트웨어",
          "Systems Software": "소프트웨어", "Biotechnology": "바이오", "Pharmaceuticals": "제약",
          "Diversified Banks": "은행", "Regional Banks": "지방은행", "Building Products": "건축 자재",
          "Automobile Manufacturers": "자동차", "Restaurants": "외식", "Electric Utilities": "전력",
          "Health Care Equipment": "의료기기", "Aerospace & Defense": "항공·방산", "Interactive Media & Services": "인터넷 서비스",
          "Semiconductor Materials & Equipment": "반도체 장비", "Broadline Retail": "종합 유통",
          "Integrated Oil & Gas": "석유·가스", "Packaged Foods & Meats": "식품", "Life Sciences Tools & Services": "생명과학 장비"}
# 미국 주요 종목의 한글 이름 (검색·표시용)
US_KR = {"AAPL": "애플", "MSFT": "마이크로소프트", "NVDA": "엔비디아", "GOOGL": "알파벳(구글) A", "GOOG": "알파벳(구글) C",
         "AMZN": "아마존", "META": "메타", "TSLA": "테슬라", "AVGO": "브로드컴", "BRK-B": "버크셔 해서웨이", "LLY": "일라이 릴리",
         "JPM": "JP모건", "V": "비자", "MA": "마스터카드", "UNH": "유나이티드헬스", "XOM": "엑슨모빌", "COST": "코스트코",
         "WMT": "월마트", "HD": "홈디포", "PG": "P&G", "JNJ": "존슨앤드존슨", "NFLX": "넷플릭스", "ORCL": "오라클",
         "BAC": "뱅크오브아메리카", "KO": "코카콜라", "PEP": "펩시코", "CRM": "세일즈포스", "AMD": "AMD", "ADBE": "어도비",
         "CSCO": "시스코", "MCD": "맥도날드", "DIS": "디즈니", "NKE": "나이키", "INTC": "인텔", "QCOM": "퀄컴", "TXN": "텍사스 인스트루먼트",
         "IBM": "IBM", "BA": "보잉", "GE": "GE 에어로스페이스", "CAT": "캐터필러", "GS": "골드만삭스", "MS": "모건스탠리",
         "PFE": "화이자", "MRK": "머크", "ABBV": "애브비", "CVX": "셰브론", "T": "AT&T", "VZ": "버라이즌", "SBUX": "스타벅스",
         "PYPL": "페이팔", "UBER": "우버", "ABNB": "에어비앤비", "PLTR": "팔란티어", "MU": "마이크론", "AMAT": "어플라이드 머티어리얼즈",
         "LRCX": "램리서치", "ASML": "ASML", "ARM": "ARM", "TSM": "TSMC", "COIN": "코인베이스", "MSTR": "스트래티지(마이크로스트래티지)",
         "SHOP": "쇼피파이", "PDD": "핀둬둬(테무)", "F": "포드", "GM": "GM", "DAL": "델타항공", "UAL": "유나이티드항공",
         "MRNA": "모더나", "ISRG": "인튜이티브 서지컬", "NOW": "서비스나우", "PANW": "팔로알토 네트웍스", "CRWD": "크라우드스트라이크",
         "SMCI": "슈퍼마이크로", "DELL": "델", "APP": "앱러빈", "ADSK": "오토데스크", "LEN": "레나", "DHI": "DR 호튼",
         "MMM": "3M", "AXP": "아메리칸 익스프레스", "BLK": "블랙록", "C": "씨티그룹", "WFC": "웰스파고", "LMT": "록히드마틴",
         "RTX": "RTX(레이시온)", "NEE": "넥스트에라 에너지", "LOW": "로우스", "TGT": "타깃", "BKNG": "부킹홀딩스", "MAR": "메리어트",
         "EBAY": "이베이", "EA": "일렉트로닉 아츠", "TTWO": "테이크투", "ZS": "지스케일러", "TEAM": "아틀라시안", "MELI": "메르카도리브레",
         "AZN": "아스트라제네카", "GILD": "길리어드", "AMGN": "암젠", "VRTX": "버텍스", "REGN": "리제네론", "TMO": "써모피셔",
         "HON": "허니웰", "UPS": "UPS", "FDX": "페덱스", "DE": "디어(존디어)", "CMG": "치폴레", "LULU": "룰루레몬", "MRVL": "마벨"}
INDEX_NAME = {"SP500": "S&P 500", "KOSPI": "코스피", "KOSDAQ": "코스닥", "NASDAQ": "나스닥", "VIX": "VIX"}


def pct(x) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x) * 100, 1)


def num(x, nd=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), nd)


def add_signals(f: pd.DataFrame) -> pd.DataFrame:
    f = f.sort_values(["ticker", "date"]).reset_index(drop=True)
    for c in ("idx_above50", "idx_above200"):
        f[c] = f[c].fillna(False).astype(bool)
    g = f.groupby("ticker", sort=False)

    # ---- 저점 ----
    f["dip_trig"] = (f.rsi14 < 35) & (f.bb_z < -1.5)
    f["c_panic"] = f.idx_dd60 < -0.10
    f["c_idxrsi"] = f.idx_rsi14 < 40
    f["c_deep"] = f.dd60 < -0.25
    f["c_up200"] = f.ma200_slope > 0
    f["c_extreme"] = (f.rsi14 < 30) & (f.bb_z < -2)
    f["dip_score"] = (2 * f.c_panic.astype(int) + f.c_idxrsi.astype(int) + f.c_deep.astype(int)
                      + f.c_up200.astype(int) + f.c_extreme.astype(int))
    f["dip_grade"] = f.dip_score.map(GRADES)
    trig_hist = f.history.where(f.dip_trig)
    last_trig = trig_hist.groupby(f.ticker).ffill().groupby(f.ticker).shift(1)
    f["dip_event"] = f.dip_trig & (last_trig.isna() | (f.history - last_trig > 10))   # 10일 내 재발은 같은 신호
    f["dip_days"] = f.dip_trig.astype(int).groupby((~f.dip_trig).cumsum()).cumsum()

    # ---- 과열 ----
    f["hot"] = (f.rsi14 > 70) & (f.bb_z > 2)
    hot_hist = f.history.where(f.hot)
    last_hot = hot_hist.groupby(f.ticker).ffill().groupby(f.ticker).shift(1)
    f["hot_event"] = f.hot & (last_hot.isna() | (f.history - last_hot > 10))

    # ---- 전환 ----
    pc, pm = g.close.shift(1), g.ma20.shift(1)
    f["up_evt"] = (f.below20_cnt15 >= 10) & (f.close > f.ma20) & (pc <= pm)
    f["dn_evt"] = (f.above20_cnt15 >= 10) & (f.close < f.ma20) & (pc >= pm)
    f["u1"], f["u2"], f["u3"] = f.ret1 > 0.03, (f.close - f.ma20) / f.atr > 0.5, f.vol_ratio > 1.5
    f["u4"], f["u5"] = f.rsi14 > 50, f.macd_hist > 0
    f["d1"], f["d2"], f["d3"] = f.ret1 < -0.03, (f.ma20 - f.close) / f.atr > 0.5, f.vol_ratio > 1.5
    f["d4"], f["d5"] = f.close_pos < 0.3, f.idx_rsi14 < 50
    f["up_score"] = f[["u1", "u2", "u3", "u4", "u5"]].sum(axis=1)
    f["dn_score"] = f[["d1", "d2", "d3", "d4", "d5"]].sum(axis=1)
    # ---- 하루 급락/급등(±3% 이상) 판정 ----  (research_drop*.py 로 검증)
    f["mv_dn"], f["mv_up"] = f.ret1 <= -0.03, f.ret1 >= 0.03
    f["a1"], f["a2"], f["a3"], f["a4"] = f.idx_ret5 < -0.03, f.dd60 < -0.25, f.rsi14 < 35, ~f.above50.astype(bool)
    f["b1"], f["b2"], f["b3"] = f.idx_ret5 > 0, f.rsi14 > 55, f.dd60 > -0.10
    net = f[["a1", "a2", "a3", "a4"]].sum(axis=1) - f[["b1", "b2", "b3"]].sum(axis=1)
    f["dn_tier"] = np.where(net >= 2, "temp", np.where(net <= -1, "start", "mid"))
    f["c1"], f["c2"], f["c3"] = f.dd60 < -0.25, f.rsi14 < 45, ~f.above50.astype(bool)
    f["e1"], f["e2"] = f.rsi14 > 65, f.dd60 > -0.05
    net = f[["c1", "c2", "c3"]].sum(axis=1) - f[["e1", "e2"]].sum(axis=1)
    f["upm_tier"] = np.where(net >= 2, "real", np.where(net <= -1, "fade", "mid"))
    # ---- 가격 구간 (research_zone.py 로 검증) ----
    f["bz"] = np.select([f.depth >= f.dq95, f.depth >= f.dq90, f.depth >= f.dq80], [3, 2, 1], 0)   # 매수 1·2·3차
    f["hz"] = np.select([f.rise >= f.rq95, f.rise >= f.rq90, f.rise >= f.rq80], [3, 2, 1], 0)      # 과열 1·2·3단계
    for col in ("bz", "hz"):
        for k in (1, 2, 3):
            hist = f.history.where(f[col] == k)
            prev = hist.groupby(f.ticker).ffill().groupby(f.ticker).shift(1)
            f[f"{col}{k}_evt"] = (f[col] == k) & (prev.isna() | (f.history - prev > 20))        # 구간 첫 진입일
    # ---- 추세 상태 ----
    up = f.ma200_slope > 0
    f["tstate"] = np.select([(f.close > f.ma50) & (f.ma50 > f.ma200) & up, (f.close <= f.ma50) & (f.close > f.ma200) & up,
                             (f.close < f.ma50) & (f.ma50 < f.ma200) & ~up, (f.close >= f.ma50) & (f.close < f.ma200) & ~up],
                            ["up", "pull", "down", "bounce"], "side")
    f["up_real"] = ((f.fwd20 > 0) & (f.fut_min_close20 > f.swing_lo10)).where(f.fwd20.notna())
    f["dn_real"] = ((f.fwd20 < 0) & (f.fut_max_close20 < f.swing_hi10)).where(f.fwd20.notna())
    return f


# (열 이름, 설명, 방향)  good = 일시적/지속 쪽 근거, bad = 반대쪽 근거
DROP_REASONS = [("a1", "시장 전체가 함께 빠지는 중", "good"), ("a2", "이미 고점 대비 25% 넘게 빠진 상태", "good"),
                ("a3", "과매도권 (RSI 35 미만)", "good"), ("a4", "이미 조정 중이던 종목 (50일선 아래)", "good"),
                ("b1", "시장은 멀쩡한데 혼자 급락", "bad"), ("b2", "직전까지 강세였다가 꺾임", "bad"),
                ("b3", "고점 근처에서 나온 급락", "bad")]
SURGE_REASONS = [("c1", "많이 빠진 뒤에 나온 반등", "good"), ("c2", "아직 과열이 아님 (RSI 45 미만)", "good"),
                 ("c3", "바닥권에서 시작 (50일선 아래)", "good"),
                 ("e1", "이미 과열권 (RSI 65 초과)", "bad"), ("e2", "고점 근처에서 나온 급등", "bad")]
DIP_REASONS = [("c_panic", "시장 전체가 급락 중 (지수 고점 대비 -10% 이상)", 2),
               ("c_idxrsi", "지수도 과매도권", 1),
               ("c_deep", "60일 고점 대비 -25% 이상 하락", 1),
               ("c_up200", "장기 추세(200일선)는 아직 상승 중", 1),
               ("c_extreme", "RSI 30 미만 + 밴드 하단 이탈", 1)]
UP_REASONS = [("u1", "당일 +3% 이상 상승"), ("u2", "20일선을 힘 있게 돌파"), ("u3", "거래량 평소의 1.5배 이상"),
              ("u4", "RSI 50 이상"), ("u5", "MACD 상승 전환")]
DN_REASONS = [("d1", "당일 -3% 이상 하락"), ("d2", "20일선을 크게 이탈"), ("d3", "거래량 평소의 1.5배 이상"),
              ("d4", "저가 부근에서 마감"), ("d5", "지수도 약세")]


def stats(f: pd.DataFrame) -> dict:
    ok = f[f.fwd20.notna() & (f.ret1.abs() < 0.4)]
    val = ok.date >= SPLIT
    out = {"base": {"n": int(len(ok)), "win20": pct((ok.fwd20 > 0).mean()), "mean20": pct(ok.fwd20.mean())},
           "dip": {}, "up": {}, "dn": {}}
    ev = ok[ok.dip_event]
    for grade in ("강", "중", "약"):
        a = ev[ev.dip_grade == grade]
        b = a[a.date >= SPLIT]
        yearly = {int(y): [pct((x.fwd20 > 0).mean()), int(len(x))] for y, x in a.groupby(a.date.dt.year)}
        out["dip"][grade] = {"n": int(len(a)), "win20": pct((a.fwd20 > 0).mean()), "win10": pct((a.fwd10 > 0).mean()),
                             "mean20": pct(a.fwd20.mean()), "worst": pct(a.fwd_min20.median()),
                             "bad10": pct(a.fwd20.quantile(0.1)),
                             "nVal": int(len(b)), "win20Val": pct((b.fwd20 > 0).mean()), "mean20Val": pct(b.fwd20.mean()),
                             "yearly": yearly}
    ok60 = ok[ok.fwd60.notna()]
    v60 = ok60.date >= SPLIT
    out["zone"] = {}
    for col, tag in (("bz", "b"), ("hz", "h")):
        for k in (1, 2, 3):
            e = ok60[ok60[f"{col}{k}_evt"]]
            v = e[e.date >= SPLIT]
            out["zone"][f"{tag}{k}"] = {"n": int(len(e)), "win20": pct((e.fwd20 > 0).mean()), "win60": pct((e.fwd60 > 0).mean()),
                                        "mean60": pct(e.fwd60.mean()), "max60": pct(e.fwd_max60.median()),
                                        "min60": pct(e.fwd_min60.median()), "bad60": pct((e.fwd60 < -0.15).mean()),
                                        "win60Val": pct((v.fwd60 > 0).mean()), "mean60Val": pct(v.fwd60.mean())}
    out["zone"]["base"] = {"win60": pct((ok60.fwd60 > 0).mean()), "mean60": pct(ok60.fwd60.mean()),
                           "max60": pct(ok60.fwd_max60.median()), "min60": pct(ok60.fwd_min60.median())}
    out["trend"] = {}
    z20 = ok60.fwd20 / (ok60.vol60 * np.sqrt(20))
    z60 = ok60.fwd60 / (ok60.vol60 * np.sqrt(60))
    for stt, e in ok60.groupby("tstate"):
        v = e[e.date >= SPLIT]
        out["trend"][stt] = {"n": int(len(e)), "up20": pct((e.fwd20 > 0).mean()), "up60": pct((e.fwd60 > 0).mean()),
                             "mean60": pct(e.fwd60.mean()), "up60Val": pct((v.fwd60 > 0).mean()),
                             "z20": [num(x, 3) for x in z20[e.index].quantile([0.16, 0.5, 0.84])],
                             "z60": [num(x, 3) for x in z60[e.index].quantile([0.16, 0.5, 0.84])]}
    out["mv"] = {}
    for key, flag, tier in (("dn", "mv_dn", "dn_tier"), ("up", "mv_up", "upm_tier")):
        e = ok[ok[flag]]
        def one(x):
            v = x[x.date >= SPLIT]
            return {"n": int(len(x)), "rec": pct((x.fwd20 > 0).mean()), "fall5": pct((x.fwd20 < -0.05).mean()),
                    "rise5": pct((x.fwd20 > 0.05).mean()), "mean": pct(x.fwd20.mean()),
                    "recVal": pct((v.fwd20 > 0).mean()), "fall5Val": pct((v.fwd20 < -0.05).mean())}
        out["mv"][key] = {"all": one(e), **{t: one(x) for t, x in e.groupby(tier)}}
    h = ok[ok.hot_event]
    out["hot"] = {"n": int(len(h)), "down20": pct((h.fwd20 < 0).mean()), "mean20": pct(h.fwd20.mean())}
    for key, evt, sc, real in (("up", "up_evt", "up_score", "up_real"), ("dn", "dn_evt", "dn_score", "dn_real")):
        e = ok[ok[evt]]
        out[key]["all"] = {"n": int(len(e)), "real": pct(e[real].mean()),
                           "realVal": pct(e[e.date >= SPLIT][real].mean())}
        for s, x in e.groupby(sc):
            out[key][str(int(s))] = {"n": int(len(x)), "real": pct(x[real].mean()),
                                     "realVal": pct(x[x.date >= SPLIT][real].mean()), "mean20": pct(x.fwd20.mean())}
    return out


def fund_block(t: str, price: float) -> dict | None:
    """재무 건전성: 항목별 점검(ok/warn/bad)과 등급."""
    fp = ROOT / "data" / "fund" / f"{t}.json"
    if not fp.exists():
        return None
    d = json.loads(fp.read_text(encoding="utf-8"))
    g = lambda k: d.get(k) if isinstance(d.get(k), (int, float)) and d.get(k) == d.get(k) else None
    fin = (d.get("sector") or "") == "Financial Services"
    yrs = d.get("years") or []
    rows = []
    for i, y in enumerate(yrs):
        get = lambda k: (d.get(k) or [None] * 9)[i] if i < len(d.get(k) or []) else None
        if get("rev") is not None or get("ni") is not None:
            rows.append({"y": y, "rev": get("rev"), "op": get("op"), "ni": get("ni"), "int": get("int")})
    rows = rows[:4]                                   # 최근 연도가 먼저
    checks = []
    def add(label, status, value, why):
        checks.append({"l": label, "s": status, "v": value, "w": why})
    ni = [r["ni"] for r in rows if r["ni"] is not None]
    if ni:
        loss = sum(x < 0 for x in ni)
        if ni[0] < 0:
            add("이익", "bad", "최근 연도 적자", f"최근 {len(ni)}년 중 {loss}년 적자")
        elif loss:
            add("이익", "warn", "최근 흑자", f"최근 {len(ni)}년 중 {loss}년은 적자였어요")
        else:
            add("이익", "ok", f"{len(ni)}년 연속 흑자", "매년 이익을 냈어요")
    roe = g("returnOnEquity")
    if roe is not None:
        add("자기자본이익률(ROE)", "ok" if roe >= 0.10 else "warn" if roe >= 0 else "bad", f"{roe * 100:.1f}%",
            "주주 돈으로 얼마나 버는지. 10% 이상이면 양호")
    opm = g("operatingMargins")
    if opm is not None and not fin:
        add("영업이익률", "ok" if opm >= 0.10 else "warn" if opm >= 0.03 else "bad", f"{opm * 100:.1f}%",
            "매출 100원당 영업이익. 10% 이상이면 양호")
    rev = [r["rev"] for r in rows if r["rev"]]
    if len(rev) >= 3 and rev[-1] > 0 and rev[0] > 0:
        cagr = (rev[0] / rev[-1]) ** (1 / (len(rev) - 1)) - 1
        add("매출 성장", "ok" if cagr > 0.03 else "warn" if cagr > -0.03 else "bad", f"연평균 {cagr * 100:+.1f}%",
            f"최근 {len(rev)}년 매출 추이")
    if not fin:
        eq, debt = g("equity"), g("debt")
        if eq is not None and eq <= 0:
            add("부채", "bad", "자본잠식", "자본이 마이너스예요")
        else:
            de = debt / eq if (eq and debt is not None) else (g("debtToEquity") / 100 if g("debtToEquity") is not None else None)
            if de is not None:
                add("차입금 비율", "ok" if de < 1 else "warn" if de < 2 else "bad", f"{de * 100:.0f}%",
                    "자기자본 대비 빌린 돈. 100% 미만이면 양호")
        cr = g("currentRatio")
        if cr is not None:
            add("단기 지급 능력", "ok" if cr >= 1.2 else "warn" if cr >= 1 else "bad", f"유동비율 {cr * 100:.0f}%",
                "1년 안에 갚을 돈 대비 현금화 가능 자산. 100% 미만이면 주의")
        if rows and rows[0]["op"] is not None and rows[0]["int"]:
            cov = rows[0]["op"] / abs(rows[0]["int"])
            add("이자 감당 능력", "ok" if cov >= 5 else "warn" if cov >= 2 else "bad",
                "영업적자" if cov < 0 else f"이자의 {min(cov, 999):.0f}배", "영업이익이 이자비용의 몇 배인지. 2배 미만이면 위험")
        fcf = g("freeCashflow")
        if fcf is not None:
            add("현금 창출", "ok" if fcf > 0 else "bad", "잉여현금 플러스" if fcf > 0 else "잉여현금 마이너스",
                "영업으로 번 돈에서 투자비를 빼고 남는 현금")
    bad, okc, n = sum(c["s"] == "bad" for c in checks), sum(c["s"] == "ok" for c in checks), len(checks)
    if n < 3:
        grade = None
    elif bad == 0 and okc / n >= 0.7:
        grade = "탄탄"
    elif bad >= 2 or any(c["s"] == "bad" and c["l"] in ("이익", "부채") for c in checks):
        grade = "주의"
    else:
        grade = "보통"
    tgt, na = g("targetMeanPrice"), g("numberOfAnalystOpinions")
    analyst = None
    if tgt and na and na >= 3 and price and 0.3 < tgt / price < 4:
        analyst = {"mean": num(tgt, 2), "lo": num(g("targetLowPrice"), 2), "hi": num(g("targetHighPrice"), 2),
                   "n": int(na), "up": pct(tgt / price - 1)}
    return {"grade": grade, "fin": fin, "checks": checks, "issues": [c["l"] for c in checks if c["s"] == "bad"],
            "per": num(g("trailingPE"), 1), "fper": num(g("forwardPE"), 1), "pbr": num(g("priceToBook"), 2),
            "cap": g("marketCap"), "cur": d.get("financialCurrency") or "", "industry": d.get("industry") or "",
            "hist": [{"y": r["y"], "rev": r["rev"], "op": r["op"], "ni": r["ni"]} for r in reversed(rows)],
            "analyst": analyst, "asof": d.get("fetched")}


def ticker_json(d: pd.DataFrame, meta: dict, nd: int, ai: float | None = None, pl: dict | None = None) -> tuple[dict, dict]:
    """종목 상세 JSON 과 목록용 요약을 만든다."""
    last = d.iloc[-1]
    ch = d.tail(260)
    chart = {"d": [x.strftime("%Y-%m-%d") for x in ch.date],
             "o": [num(x, nd) for x in ch.open], "h": [num(x, nd) for x in ch.high],
             "l": [num(x, nd) for x in ch.low], "c": [num(x, nd) for x in ch.close],
             "v": [int(x) if x == x else 0 for x in ch.volume],
             "ma20": [num(x, nd) for x in ch.ma20], "ma50": [num(x, nd) for x in ch.ma50],
             "ma200": [num(x, nd) for x in ch.ma200]}

    dip_hist = [{"d": r.date.strftime("%Y-%m-%d"), "g": r.dip_grade, "r20": pct(r.fwd20), "min20": pct(r.fwd_min20)}
                for r in d[d.dip_event].itertuples()]
    done = [x for x in dip_hist if x["r20"] is not None]
    dip_stat = {"n": len(done), "win": sum(x["r20"] > 0 for x in done),
                "mean": round(sum(x["r20"] for x in done) / len(done), 1) if done else None}

    turns = []
    for r in d[d.up_evt | d.dn_evt].tail(12).itertuples():
        up = bool(r.up_evt)
        real = r.up_real if up else r.dn_real
        turns.append({"d": r.date.strftime("%Y-%m-%d"), "dir": "up" if up else "dn",
                      "s": int(r.up_score if up else r.dn_score),
                      "real": None if real != real else bool(real), "r20": pct(r.fwd20)})

    def reasons(row, table):
        return [{"t": t[1], "ok": bool(getattr(row, t[0]))} for t in table]

    dip = None
    if bool(last.dip_trig):
        # 통계는 '신호가 처음 뜬 날'의 등급으로 집계했으므로, 진행 중인 신호도 그날의 등급을 보여준다.
        evs = d[d.dip_event]
        src = evs.iloc[-1] if len(evs) and last.history - evs.iloc[-1].history <= 10 + last.dip_days else last
        dip = {"score": int(src.dip_score), "grade": src.dip_grade, "days": int(last.history - src.history) + 1,
               "since": src.date.strftime("%Y-%m-%d"), "reasons": reasons(src, DIP_REASONS)}
    turn = None
    recent = d.tail(5)
    ev = recent[recent.up_evt | recent.dn_evt]
    if len(ev):
        r = ev.iloc[-1]
        up = bool(r.up_evt)
        # 전환 뒤 다시 20일선 반대편으로 돌아갔으면 이미 무효
        still = bool(last.close > last.ma20) if up else bool(last.close < last.ma20)
        turn = {"d": r.date.strftime("%Y-%m-%d"), "dir": "up" if up else "dn",
                "s": int(r.up_score if up else r.dn_score), "still": still,
                "ago": int(last.history - r.history),
                "reasons": reasons(r, UP_REASONS if up else DN_REASONS)}

    # 최근 3거래일 안의 급락/급등 (가장 최근 것)
    move = None
    mv = d.tail(3)
    mv = mv[mv.mv_dn | mv.mv_up]
    if len(mv):
        r = mv.iloc[-1]
        dn = bool(r.mv_dn)
        table = DROP_REASONS if dn else SURGE_REASONS
        move = {"d": r.date.strftime("%Y-%m-%d"), "ago": int(last.history - r.history), "dir": "dn" if dn else "up",
                "r": pct(r.ret1), "tier": r.dn_tier if dn else r.upm_tier,
                "reasons": [{"t": t[1], "k": t[2]} for t in table if bool(getattr(r, t[0]))],
                "after": pct(last.close / r.close - 1)}
    own = d[d.mv_dn & d.fwd20.notna()]
    own_dn = {"n": int(len(own)), "rec": int((own.fwd20 > 0).sum())}
    own = d[d.mv_up & d.fwd20.notna()]
    own_up = {"n": int(len(own)), "rec": int((own.fwd20 > 0).sum())}

    # 가격 계획: 매수 1·2·3차 / 과열 1·2·3단계 가격
    plan = None
    if last.dq80 == last.dq80 and last.rq80 == last.rq80:
        own = d[d.bz1_evt & d.fwd60.notna()]
        plan = {"hi": num(last.hi120, nd), "lo": num(last.lo120, nd), "bz": int(last.bz), "hz": int(last.hz),
                "b": [num(last.hi120 * (1 - last[f"dq{k}"]), nd) for k in (80, 90, 95)],
                "s": [num(last.lo120 * (1 + last[f"rq{k}"]), nd) for k in (80, 90, 95)],
                "dq": [pct(last[f"dq{k}"]) for k in (80, 90, 95)], "depth": pct(last.depth),
                "floor": num(last.hi120 * (1 - last.dmax), nd), "dmax": pct(last.dmax),
                "hi252": num(last.hi252, nd),
                "own": {"n": int(len(own)), "win": int((own.fwd60 > 0).sum()),
                        "mean": pct(own.fwd60.mean()) if len(own) else None,
                        "max": pct(own.fwd_max60.median()) if len(own) else None,
                        "min": pct(own.fwd_min60.median()) if len(own) else None},
                "entries": [{"d": r.date.strftime("%Y-%m-%d"), "r60": pct(r.fwd60)} for r in d[d.bz1_evt].tail(8).itertuples()]}
    if plan is not None:
        plan["deep"] = bool(last.depth >= last.dmax)         # 최근 3년 중 가장 깊었던 낙폭을 넘어섬
    if plan is not None and pl and pl.get("table") and last.vol60 == last.vol60 and plan["b"][2]:
        # 적정 매수가 = 평소 눌림의 깊은 5% 지점(b[2]). 검증에서 이 깊이부터만 평균보다 나은 성적이 나왔다.
        # 목표가 = 매수 기준가(현재가와 적정 매수가 중 낮은 쪽) x (1 + 변동성이 비슷했던 과거 사례의 반등폭)
        tb, v = pl["table"], float(last.vol60)
        base = min(float(last.close), plan["b"][2])
        up = [float(np.interp(v, tb["vol"], tb[k])) for k in ("q30", "q50")]
        plan["base"] = num(base, nd)
        plan["t"] = [num(base * (1 + u), nd) for u in up]
        plan["tp"] = [pct(u) for u in up]
        plan["ddp"] = [pct(max(float(np.interp(v, tb["vol"], tb[k])), -0.95)) for k in ("d50", "d25", "d10")]
    run = int((d.tstate != last.tstate)[::-1].cumsum().eq(0).sum())        # 지금 추세 상태가 며칠째인지
    tr = {"s": last.tstate, "days": run, "vol": num(last.vol60, 4)}
    fund = fund_block(meta["ticker"], float(last.close))

    above = [bool(last.close > last[m]) for m in ("ma20", "ma50", "ma200")]
    trend = "상승 추세" if all(above) else "하락 추세" if not any(above) else "혼조"
    summary = {"t": meta["ticker"], "n": meta["name"], "m": meta["market"], "x": meta["index"],
               "sec": SUB_KR.get(meta.get("sub"), "") or SECTOR_KR.get(meta.get("sector"), meta.get("sector") or ""),
               "k": US_KR.get(meta["ticker"], ""), "c": num(last.close, nd), "r": pct(last.ret1), "rsi": num(last.rsi14, 0), "trend": trend,
               "dip": None if dip is None else {"s": dip["score"], "g": dip["grade"], "days": dip["days"]},
               "turn": None if turn is None else {k: turn[k] for k in ("d", "dir", "s", "still", "ago")},
               "hot": bool(last.hot), "dd60": pct(last.dd60),
               "bz": None if plan is None else plan["bz"], "hz": None if plan is None else plan["hz"],
               "db": None if plan is None or not plan["b"][0] else pct(last.close / plan["b"][0] - 1),
               "b1": None if plan is None else plan["b"][0], "tp": None if plan is None else plan.get("tp"),
               "b3": None if plan is None else plan["b"][2], "deep": None if plan is None else plan["deep"],
               "d3": None if plan is None or not plan["b"][2] else pct(last.close / plan["b"][2] - 1),
               "ts": last.tstate, "fg": None if fund is None else fund["grade"],
               "au": None if fund is None or fund["analyst"] is None else fund["analyst"]["up"], "ai": None if ai is None else round(ai * 100),
               "mv": None if move is None else {k: move[k] for k in ("dir", "tier", "r", "ago")},
               "hist": [dip_stat["win"], dip_stat["n"]]}
    detail = {**summary, "date": last.date.strftime("%Y-%m-%d"), "sector": meta.get("sector") or "", "sub": meta.get("sub") or "",
              "ind": {"rsi14": num(last.rsi14, 1), "bb": num(last.bb_z, 2), "dd60": pct(last.dd60),
                      "dd252": pct(last.dd252), "vol": num(last.vol_ratio, 2), "above": above,
                      "atr": pct(last.atr_pct)},
              "move": move, "ownDn": own_dn, "ownUp": own_up, "plan": plan, "tr": tr, "fund": fund,
              "dipFull": dip, "turnFull": turn, "dipHist": dip_hist, "dipStat": dip_stat,
              "turns": turns, "chart": chart}
    return detail, summary


def market_block(f: pd.DataFrame, market: str) -> list[dict]:
    ix = F.index_features()
    names = ["SP500", "NASDAQ"] if market == "US" else ["KOSPI", "KOSDAQ"]
    out = []
    for n in names:
        d = ix[ix.idx == n].sort_values("date")
        d = d[d.date <= f.date.max()].dropna(subset=["idx_close"])
        a, b = d.iloc[-1], d.iloc[-2]
        out.append({"k": n, "name": INDEX_NAME[n], "c": num(a.idx_close, 2), "r": pct(a.idx_close / b.idx_close - 1),
                    "rsi": num(a.idx_rsi14, 0), "dd60": pct(a.idx_dd60), "above200": bool(a.idx_above200),
                    "panic": bool(a.idx_dd60 < -0.10)})
    return out


def fx_block() -> dict | None:
    """원/달러 환율: 현재 위치, 추세, 달러인덱스와 비교, 과거 변동폭 기준 예상 범위."""
    f = ROOT / "data" / "fx.parquet"
    if not f.exists():
        return None
    fx = pd.read_parquet(f)
    def series(name):
        c = fx[fx.name == name].set_index("date").close.sort_index()
        return c[(c / c.rolling(5, center=True, min_periods=1).median() - 1).abs() < 0.04]   # 튀는 오류값 제거
    k, x = series("USDKRW"), series("DXY")
    c = float(k.iloc[-1])
    ma = {n: k.rolling(n).mean() for n in (20, 60, 200)}
    chg = lambda ser, n: pct(ser.iloc[-1] / ser.iloc[-1 - n] - 1)
    rank = lambda n: round(float((k.tail(n) <= c).mean()) * 100)
    above = [bool(c > ma[n].iloc[-1]) for n in (20, 60, 200)]
    rising = [bool(ma[n].iloc[-1] > ma[n].iloc[-1 - max(5, n // 10)]) for n in (20, 60, 200)]
    up = sum(above)
    state = "usd" if up == 3 else "krw" if up == 0 else "mixed"
    k3, x3 = chg(k, 60), chg(x, 60)
    if k3 >= 1 and x3 >= 1:
        cause = "달러가 전 세계적으로 강해지면서 원/달러 환율도 함께 오른 흐름이에요."
    elif k3 >= 1:
        cause = "달러 자체는 강하지 않은데 환율이 올랐어요. 원화가 유독 약한 흐름이에요."
    elif k3 <= -1 and x3 <= -1:
        cause = "달러가 전 세계적으로 약해지면서 원/달러 환율도 함께 내린 흐름이에요."
    elif k3 <= -1:
        cause = "달러는 약하지 않은데 환율이 내렸어요. 원화가 유독 강한 흐름이에요."
    elif x3 >= 2:
        cause = "달러는 전 세계적으로 강해졌는데 원/달러 환율은 거의 제자리예요. 원화가 다른 통화보다 잘 버티고 있다는 뜻이에요."
    elif x3 <= -2:
        cause = "달러는 전 세계적으로 약해졌는데 원/달러 환율은 거의 제자리예요. 원화도 함께 약한 흐름이에요."
    else:
        cause = "최근 3개월 동안 환율이 뚜렷한 방향 없이 움직였어요."
    # 예상 범위: 최근 10년간 같은 기간 동안 실제로 움직인 폭의 분포
    hist = k.tail(2520)
    outlook = []
    for label, h in (("1개월 뒤", 20), ("3개월 뒤", 60), ("6개월 뒤", 120)):
        r = (hist.shift(-h) / hist - 1).dropna()
        q = r.quantile([0.025, 0.16, 0.5, 0.84, 0.975]).values
        outlook.append({"label": label, "h": h, "lo95": round(c * (1 + q[0])), "lo68": round(c * (1 + q[1])),
                        "mid": round(c * (1 + q[2])), "hi68": round(c * (1 + q[3])), "hi95": round(c * (1 + q[4])),
                        "up": pct((r > 0).mean())})
    # 방향 예측이 되는지: 200일선 대비 위치가 지금과 비슷했던 날들의 60일 뒤 (앞 기간/뒤 기간 따로)
    dev = k / ma[200] - 1
    f60 = k.shift(-60) / k - 1
    now_dev = float(dev.iloc[-1])
    sim = (dev - now_dev).abs() < 0.015
    def part(mask):
        r = f60[sim & mask].dropna()
        return {"n": int(len(r)), "up": pct((r > 0).mean()) if len(r) else None}
    analog = {"dev": pct(now_dev), "early": part(k.index < "2016-01-01"), "late": part(k.index >= "2016-01-01")}
    ch = k.tail(520)
    return {"date": k.index[-1].strftime("%Y-%m-%d"), "c": round(c, 1),
            "chg": {"d1": chg(k, 1), "w1": chg(k, 5), "m1": chg(k, 20), "m3": k3, "y1": chg(k, 250)},
            "ma": {str(n): round(float(ma[n].iloc[-1]), 1) for n in (20, 60, 200)}, "above": above, "rising": rising,
            "state": state, "cause": cause, "dxy": {"c": round(float(x.iloc[-1]), 2), "m3": x3, "y1": chg(x, 250)},
            "rank1y": rank(250), "rank5y": rank(1250),
            "hi1y": round(float(k.tail(250).max())), "lo1y": round(float(k.tail(250).min())),
            "hi5y": round(float(k.tail(1250).max())), "lo5y": round(float(k.tail(1250).min())),
            "outlook": outlook, "analog": analog,
            "chart": {"d": [d.strftime("%Y-%m-%d") for d in ch.index], "c": [round(float(v), 1) for v in ch.values],
                      "ma60": [num(v, 1) for v in ma[60].reindex(ch.index).values],
                      "ma200": [num(v, 1) for v in ma[200].reindex(ch.index).values]}}


def main() -> None:
    uni = pd.read_csv(ROOT / "data" / "universe.csv").fillna("")
    meta = {r.ticker: r._asdict() for r in uni.itertuples(index=False)}
    if (OUT / "t").exists():
        shutil.rmtree(OUT / "t")
    (OUT / "t").mkdir(parents=True)
    summary = {"split": SPLIT, "markets": {}, "stocks": []}
    summary["fx"] = fx_block()
    for market in ("US", "KR"):
        f = F.build(market)
        # 기준일 = 대부분 종목에 시세가 들어온 마지막 날 (일부 종목만 먼저 들어온 날은 버린다)
        latest = f.groupby("ticker").date.max().mode().iloc[0]
        f = add_signals(f[f.date <= latest])
        # AI 모델(train.py 로 학습)이 있으면 종목별 '한 달 뒤 상승 확률'을 계산한다
        ai, ai_stats = {}, None
        mp, sp = ROOT / "data" / f"model_{market}.pkl", ROOT / "data" / "ai_stats.json"
        if mp.exists() and sp.exists():
            with open(mp, "rb") as fh:
                pk = pickle.load(fh)
            rows = M.add(f).groupby("ticker").tail(1)
            ai = dict(zip(rows.ticker, pk["model"].predict_proba(rows[pk["feats"]])[:, 1]))
            ai_stats = {**json.loads(sp.read_text(encoding="utf-8")).get(market, {}), "trained": pk["trained"]}
        nd = 2 if market == "US" else 0
        # 과거 성적표: pit.py 가 '당시 실제 대형주' 기준으로 만들어 둔 것이 있으면 그것을 쓴다 (생존 편향 줄이기)
        stp = ROOT / "data" / f"stats_{market}.json"
        st_all = json.loads(stp.read_text(encoding="utf-8")) if stp.exists() else stats(f)
        pl = st_all.get("plan")
        summary["markets"][market] = {"date": latest.strftime("%Y-%m-%d"), "stats": st_all,
                                      "index": market_block(f, market), "ai": ai_stats,
                                      "from": f.date.min().strftime("%Y-%m-%d"),
                                      "tickers": int(f.ticker.nunique())}
        for t, d in f.groupby("ticker", sort=False):
            if (latest - d.date.iloc[-1]).days > 5 or t not in meta:
                continue                      # 거래정지 등으로 최신 시세가 없는 종목 제외
            detail, s = ticker_json(d, meta[t], nd, ai.get(t), pl)
            (OUT / "t" / f"{t}.json").write_text(json.dumps(detail, ensure_ascii=False, separators=(",", ":")),
                                                 encoding="utf-8")
            summary["stocks"].append(s)
        st = summary["markets"][market]["stats"]
        print(market, latest.date(), "base", st["base"], "\n  dip", {k: (v["n"], v["win20"], v["win20Val"], v["mean20"])
                                                                    for k, v in st["dip"].items()},
              "\n  mv dn", {k: (v["n"], v["rec"], v["recVal"], v["fall5"]) for k, v in st["mv"]["dn"].items()},
              "\n  mv up", {k: (v["n"], v["rec"], v["recVal"], v["fall5"]) for k, v in st["mv"]["up"].items()},
              "\n  zone", {k: (v.get("n"), v["win60"], v["mean60"], v["max60"], v["min60"]) for k, v in st["zone"].items()},
              "\n  trend", {k: (v["n"], v["up60"], v["mean60"], v["z60"]) for k, v in st["trend"].items()},
              "\n  hot", st["hot"], "\n  up", st["up"]["all"], "dn", st["dn"]["all"])
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    s = summary["stocks"]
    print("stocks", len(s), "dip now", sum(x["dip"] is not None for x in s),
          "strong", sum(1 for x in s if x["dip"] and x["dip"]["g"] == "강"),
          "turn", sum(x["turn"] is not None for x in s), "hot", sum(x["hot"] for x in s))


if __name__ == "__main__":
    main()
