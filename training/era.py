"""NHL scoring-era factors, from github.com/CascV8/era-adjust (its data/era_factors.csv, kept here as
training/era_factors.csv so the fit and CI need no network).

Each season's scoring environment is its goals, assists and points per team-game. A season's factor
restates its points (or assists) in the reference season's scoring: PPG(ref) / PPG(season). The reference is
REF, the latest complete season (2025-26); the season under way and anything later is the reference
environment, factor 1, since its numbers are still moving.

    uv run --with "era-adjust @ git+https://github.com/CascV8/era-adjust.git" python training/era.py refresh
"""

import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
FILE = HERE / "era_factors.csv"
REF = 2025          # start year of the reference season (2025-26): points and assists are restated in its scoring


def table() -> pd.DataFrame:
    return pd.read_csv(FILE).set_index("season")


@lru_cache(maxsize=None)   # called once per player-season
def factors(kind: str = "point") -> dict[int, float]:
    """Start year -> multiplier restating that season's points ("point") or assists ("assist") in REF's scoring.
    Seasons the table lacks, and the season under way, are 1 (the reference environment)."""
    t = table()
    col = f"{kind}_factor_to_ref"
    return {int(y): (1.0 if p else float(f)) for y, f, p in zip(t.index, t[col], t["partial"])}


def factor(season: int, kind: str = "point") -> float:
    return factors(kind).get(int(season), 1.0)


def refresh() -> None:
    from era_adjust import table as era_table
    t = era_table(ref=REF).reset_index()
    keep = ["season", "label", "partial", "gpg", "apg", "ppg", "goal_factor_to_ref", "assist_factor_to_ref",
            "point_factor_to_ref"]
    t[t.season >= 1995][keep].round(6).to_csv(FILE, index=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["refresh"]:
        refresh()
    else:
        t = table()
        print(t.loc[2005:, ["gpg", "ppg", "point_factor_to_ref", "assist_factor_to_ref"]].round(3).to_string())
