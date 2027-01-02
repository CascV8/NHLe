"""
Draft-day heights of every pick, from the NHL's draft records -> training/draft_heights.json.

  python training/heights.py

The models are fit on the height a player was listed at when he was drafted, not today's: nearly half have grown
since. A height measured at the draft combine is better still, so it wins when the NHL's combine feed has one
(so far that feed only carries each fitness test's best results).
"""

import json
import re
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "draft_heights.json"   # {NHL player id: inches}
RECORDS = "https://records.nhl.com/site/api"
FIRST_DRAFT = 2000


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "nhle heights"}), timeout=30) as r:
        return json.load(r)["data"]


def combine_heights(rows=None):
    """[{"playerId", "name", "draftYear", "height"}] measured at the combine, from the NHL's feed; [] if it has none."""
    out = []
    for r in get(f"{RECORDS}/combine") if rows is None else rows:
        if re.search(r"height", str(r.get("event")), re.I) and r.get("value"):
            inches = float(r["value"])
            inches = inches / 2.54 if inches > 120 else inches    # centimetres
            if 60 <= inches <= 85:
                out.append({"playerId": r.get("playerId"), "name": f"{r.get('firstName', '')} {r.get('lastName', '')}".strip(),
                            "draftYear": r.get("draftYear"), "height": round(inches, 2)})
    return out


def main(last=None):
    import datetime
    known = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for year in range(FIRST_DRAFT, (last or datetime.date.today().year) + 1):
        known.update({str(r["playerId"]): r["height"] for r in get(f"{RECORDS}/draft?cayenneExp=draftYear={year}")
                      if r.get("playerId") and r.get("height")})
    measured = {str(r["playerId"]): r["height"] for r in combine_heights() if r["playerId"]}
    known.update(measured)
    OUT.write_text(json.dumps(dict(sorted(known.items(), key=lambda kv: int(kv[0]))), separators=(",", ":")), encoding="utf-8")
    print(f"{len(known)} heights, {len(measured)} measured at the combine")


if __name__ == "__main__":
    main()
