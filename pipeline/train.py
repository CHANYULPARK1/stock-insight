"""AI 모델 학습 (한 달에 한 번 정도 실행).

1) 워크포워드 검증: 매년 '그 전 해 11월까지'만 학습해 그 해를 예측 -> 예측확률 구간별 실제 성적표 (data/ai_stats.json)
2) 최종 모델: 전체 기간으로 학습해 저장 (data/model_<시장>.pkl). build.py 가 이 모델로 오늘의 확률을 계산한다.
목표: 신호 다음 날 시가에 사서 20거래일 뒤 올라 있을 확률.
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import build as B
import features as F
import mlfeat as M
import pit as P

warnings.filterwarnings("ignore")
BINS = [0, 0.40, 0.50, 0.60, 0.70, 0.75, 1.0]
CONTEXTS = {"all": None, "drop": "mv_dn", "surge": "mv_up", "upx": "up_evt", "dnx": "dn_evt"}


def model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=200, min_samples_leaf=500,
                                          l2_regularization=1.0, random_state=0)


def bucket_table(o: pd.DataFrame) -> list[dict]:
    rows = []
    for iv, g in o.groupby(pd.cut(o.p, BINS)):
        yearly = {int(y): round(100 * x.y.mean()) for y, x in g.groupby(g.date.dt.year) if len(x) >= 40}
        rows.append({"lo": iv.left, "hi": iv.right, "n": int(len(g)),
                     "up": B.pct(g.y.mean()) if len(g) >= 50 else None,
                     "mean": B.pct(g.fwd20.mean()) if len(g) >= 50 else None,
                     "fall5": B.pct((g.fwd20 < -0.05).mean()) if len(g) >= 50 else None,
                     "yMin": min(yearly.values()) if yearly else None, "yMax": max(yearly.values()) if yearly else None,
                     "yearly": yearly})
    return rows


def main() -> None:
    stats = {}
    for mk in (sys.argv[1:] or ["US", "KR"]):
        if P.ready(mk):                       # '당시 실제 대형주'만으로 학습·검증 (생존 편향 줄이기)
            f = M.add(P.frame(mk))
            f = f[f.member]
        else:
            f = M.add(B.add_signals(F.build(mk)))
        f = f[f.fwd20.notna() & (f.ret1.abs() < 0.4)].copy()
        f["y"] = (f.fwd20 > 0).astype(int)
        out = []
        for yr in range(2019, int(f.date.max().year) + 1):
            tr = f[(f.date < f"{yr - 1}-12-01") & (f.history % 3 == 0)]
            te = f[(f.date >= f"{yr}-01-01") & (f.date < f"{yr + 1}-01-01")]
            if len(te) == 0:
                continue
            m = model().fit(tr[M.FEATS], tr.y)
            t = te[["date", "ticker", "y", "fwd20", "mv_dn", "mv_up", "up_evt", "dn_evt"]].copy()
            t["p"] = m.predict_proba(te[M.FEATS])[:, 1]
            out.append(t)
            print(mk, yr, "done", flush=True)
        o = pd.concat(out)
        if P.ready(mk):                       # 매수 신뢰도 검증(trust.py)에서 'AI 확률이 낮으면 제외' 규칙을 시험할 때 쓴다
            o[["date", "ticker", "p"]].to_parquet(F.DATA / f"oos_{mk}PIT.parquet", index=False)
        # 강한 신호(75%+)가 '언제' 뜨는지: 대부분 시장 전체가 급락한 시기에 한꺼번에 뜬다 -> 달 단위로 묶어서도 본다
        day = o.groupby("date").agg(n=("y", "size"), base=("y", "mean"), k=("p", lambda x: int((x >= 0.75).sum())))
        top = o[o.p >= 0.75].join(day[["base", "n", "k"]], on="date")
        mm = top.groupby(top.date.dt.to_period("M")).fwd20.mean()
        on = day[day.k / day.n >= 0.1]
        epi = {"days": B.pct((day.k > 0).mean()), "months": int(len(mm)), "monthsUp": B.pct((mm > 0).mean()),
               "worst": B.pct(mm.min()), "worstM": str(mm.idxmin()), "sel": round(float(100 * (top.y - top.base).mean()), 1),
               "crowd": B.pct((top.k / top.n >= 0.3).mean()), "lastOn": on.index.max().strftime("%Y-%m-%d") if len(on) else None,
               "yearly": {int(y): round(float(100 * (d.k > 0).mean())) for y, d in day.groupby(day.index.year)}}
        stats[mk] = {"from": int(o.date.min().year), "to": o.date.max().strftime("%Y-%m-%d"), "n": int(len(o)),
                     "base": B.pct(o.y.mean()), "epi": epi, "pit": bool(P.ready(mk)),
                     **{k: {"base": B.pct((o if c is None else o[o[c]]).y.mean()),
                            "rows": bucket_table(o if c is None else o[o[c]])} for k, c in CONTEXTS.items()}}
        final = model().fit(f[f.history % 2 == 0][M.FEATS], f[f.history % 2 == 0].y)
        with open(F.DATA / f"model_{mk}.pkl", "wb") as fh:
            pickle.dump({"model": final, "feats": M.FEATS, "trained": f.date.max().strftime("%Y-%m-%d")}, fh)
        top = stats[mk]["all"]["rows"][-1]
        print(mk, "base", stats[mk]["base"], "| 확률 75%+ 구간 실제", top["up"], "% n", top["n"], "연도별", top["yearly"])
    p = F.DATA / "ai_stats.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    old.update(stats)
    p.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
