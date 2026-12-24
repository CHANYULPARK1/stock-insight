"""종목 로고를 web/logos 에 내려받는다 (이미 있는 것은 건너뜀).

1순위 토스증권 아이콘, 2순위 네이버증권 로고. 둘 다 없으면 앱이 글자 아이콘을 쓴다.
결과: web/logos/<ticker>.png|svg, web/data/logos.json (ticker -> 파일명)
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "logos"
UA = {"User-Agent": "Mozilla/5.0"}


def candidates(t: str) -> list[tuple[str, str]]:
    if t.endswith((".KS", ".KQ")):
        c = t[:6]
        return [(f"https://static.toss.im/png-icons/securities/icn-sec-fill-{c}.png", "png"),
                (f"https://ssl.pstatic.net/imgstock/fn/real/logo/stock/Stock{c}.svg", "svg")]
    out = [(f"https://static.toss.im/png-icons/securities/icn-sec-fill-{v}.png", "png")
           for v in dict.fromkeys([t, t.replace("-", "."), t.replace("-", "")])]
    for v in (t.replace("-", "."), t.replace("-", ".") + ".O", t.replace("-", "") + ".K"):
        out.append((f"https://ssl.pstatic.net/imgstock/fn/real/logo/stock/Stock{v}.svg", "svg"))
    return out


def fetch(t: str) -> tuple[str, str | None, str]:
    for ext in ("png", "svg"):
        f = OUT / f"{t}.{ext}"
        if f.exists():
            return t, f.name, hashlib.md5(f.read_bytes()).hexdigest()
    for url, ext in candidates(t):
        try:
            r = requests.get(url, headers=UA, timeout=15)
        except requests.RequestException:
            continue
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("image") and len(r.content) > 200:
            (OUT / f"{t}.{ext}").write_bytes(r.content)
            return t, f"{t}.{ext}", hashlib.md5(r.content).hexdigest()
    return t, None, ""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tickers = pd.read_csv(ROOT / "data" / "universe.csv").ticker.tolist()
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(fetch, tickers))
    # 같은 그림이 여러 종목에 쓰이는 경우는 삼성·SK·LG 같은 그룹 공통 로고라서 그대로 둔다
    logos = {t: f for t, f, _ in res if f}
    (ROOT / "web" / "data").mkdir(exist_ok=True)
    (ROOT / "web" / "data" / "logos.json").write_text(json.dumps(logos), encoding="utf-8")
    miss = [t for t in tickers if t not in logos]
    print(f"logos {len(logos)}/{len(tickers)}  missing {len(miss)}: {miss[:40]}")
    print("by type", Counter(f.rsplit('.', 1)[1] for f in logos.values()))


if __name__ == "__main__":
    main()
