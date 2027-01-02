"""
The next two draft classes for the website: every skater in the league-website tables
(puckscrape.leagues) born inside a class's eligibility window, with his stats this
season and last, and NHL Central Scouting's rankings once they're published.

  python web/prospects.py        # writes web/prospects.json (run monthly by .github/workflows/monthly.yml)

With the season under way starting in year Y, the classes are the Y+1 draft (players in
their draft year) and the Y+2 draft (their D-1 season), so they roll forward every year.
A class's players are 18 by September 15 of its draft year and not 18 by September 15
of the year before.

Players are matched across leagues by name and birth date. Sites that don't publish
birth dates (the NCAA, Liiga, the Swiss and German leagues) are matched by name to a
player with one in the same region (North America, or the same European country), when
the name is unique there: an NCAA freshman by his junior seasons.

Needs puckscrape (pip install git+https://github.com/CascV8/Puckscrape.git).
"""

import datetime as dt
import io
import json
import logging
import os
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import puckscrape as ps
from puckscrape import _http

WEB = Path(__file__).resolve().parent
OUT = WEB / "prospects.json"
NATIONS = WEB / "prospect_nations.json"   # "client:player id" -> country, from HockeyTech profiles (kept)
# Each player's games per team this season as of the last build, and the day each last went up: a player traded or
# moved mid-season shows his new team once he plays there, not the team he has the most games with.
GAMES = WEB / "prospect_games.json"       # {player id: {"league|team": [games, "YYYY-MM-DD" they last went up]}}
RANKINGS = "https://api-web.nhle.com/v1/draft/rankings/{year}/{category}"
# Other rankings, saved by hand from wherever they're published (EP's consolidated ranking, TSN's Bob McKenzie,
# The Athletic's Scott Wheeler, Daily Faceoff...): web/rankings/<draft year>/<any name>.csv, one row per player,
#     # title: Steven Ellis                            <- the name in the Ranking menu: the writer (else the file name)
#     rank,name,born                                     <- born (YYYY-MM-DD) optional: it settles two players
#     1,Landon DuPont,                                      of the same name
OWN_RANKINGS = WEB / "rankings"
# Women's leagues; and the VHL, whose puckscrape table (HockeyDB) has no birth dates: russia_tables() reads it
# with each teenager's date instead.
SKIP = {"sdhl", "auroraliiga", "vhl"}
# Name matching for sites without birth dates runs within a region: North America is one (a freshman's
# NCAA line matches his junior seasons in Canada or the US), each European country its own.
REGION = {"Canada": "North America", "USA": "North America"}
KEYS = {"hockeyallsvenskan": "allsvenskan", "extraliga": "czechia", "maxa-liga": "czechia2",
        "iihf-wm20": "wjc-20", "iihf-wm18": "wjc-18",   # the World Juniors as the models know them
        "czech-u20": "czechia-u20", "czech-u18": "czechia-u18", "u21-elit": "u21-elite"}
# Leagues whose season takes many requests (the KHL app feed pages its players 16 at a time): a finished season's
# rows are kept in KEPT and read once, like HockeyDB's.
SLOW = {"khl", "mhl"}
KEPT = WEB / "prospect_kept_seasons.json"   # "<code>:<year>:<phase>" -> that finished season's rows (kept)
# Leagues whose sites turn some machines away: Finland's answers GitHub's runners only now and then, and the Swiss
# federation closed its API (December 2026). The last rows read are kept, the season under way included, and used
# whenever the site refuses, so a refusal can't empty the players' cards.
REFUSED = WEB / "prospect_refused_leagues.json"   # "<code>:<year>:<phase>" -> {"read": date, "rows": [...]}
FLAKY = {"mestis", "suomi-sarja", "u20-sm-sarja", "u18-sm-sarja", "nl", "sl", "u21-elit", "iihf-wm20", "iihf-wm18"}
# ...and the Swiss leagues and the World Juniors (the IIHF's stats site refuses scripts) are read from Elite
# Prospects instead, when it answers. It challenges GitHub's runners, so the tournaments are only read from a home
# connection (run this file there during one) and GitHub uses the rows kept from that.
EP_TABLES = {"nl": "nl", "sl": "sl", "u21-elit": "u21-elit", "iihf-wm20": "wjc-20", "iihf-wm18": "wjc-18"}
# The check against Elite Prospects, which has every league and tournament on a player's page. Run from a home connection:
#     python web/prospects.py careers
# reads EP's league tables (EP_CHECK), finds the prospects who have played more there than their cards say, or in a
# league their cards lack, and reads those players' EP pages, with its Draft Center pool's and the World Juniors'
# players'. GitHub's daily build, which EP turns away, merges in what was kept.
CAREERS = WEB / "prospect_ep_careers.json"   # {"checked": [finished seasons], "players": {player id: {"ep": EP id, "read": date,
#                                              "stats": [season lines]}}, "births": {EP id: birth date}}; "not" for an EP id
#                                              that turned out to be a namesake, "card" for a player only EP has
# Where to look for prospects no league site gave us a birth date for: EP's national-team events (this season's and
# last's), then the men's leagues, then the juniors. Each new name's EP page is read once, SEEK_LIMIT of them a run.
SEEK_EVENTS = ["wjc-20", "wjc-18", "hlinka-gretzky-cup", "wjc-20-d1a", "wjc-18-d1a"]
SEEK_LEAGUES = ["czechia", "slovakia", "del", "nl", "khl", "shl", "liiga", "ncaa", "allsvenskan", "czechia2", "sl", "icehl", "vhl",
                "mestis", "ohl", "whl", "qmjhl", "ushl", "czechia-u20", "u21-elite", "nahl"]
SEEK_LIMIT = 600
HEIGHT_LIMIT = 300    # pages read a run for players no site has given a height for
SEEK_FROM = 600_000   # EP numbers players as it adds them: today's draft-age players all come later than this
EP_CHECK = {"ohl": "ohl", "whl": "whl", "qmjhl": "qmjhl", "ushl": "ushl", "bchl": "bchl", "ajhl": "ajhl", "sjhl": "sjhl",
            "mjhl": "mjhl", "ojhl": "ojhl", "cchl": "cchl", "mjahl": "mjahl", "gojhl": "gohl", "kijhl": "kijhl", "vijhl": "vijhl",
            "csshl-u18": "csshl", "nahl": "nahl", "ncaa": "ncaa", "khl": "khl", "vhl": "vhl", "mhl": "mhl", "shl": "shl",
            "hockeyallsvenskan": "allsvenskan", "u20-nationell": "u20-nationell", "u18-nationell": "u18-nationell",
            "u18-region": "u18-regional", "liiga": "liiga", "mestis": "mestis", "suomi-sarja": "suomi-sarja",
            "u20-sm-sarja": "u20-sm-sarja", "u18-sm-sarja": "u18-sm-sarja", "czechia": "czechia", "czechia2": "czechia2",
            "czechia-u20": "czechia-u20", "slovakia": "slovakia", "del": "del", "icehl": "icehl", "nl": "nl", "sl": "sl",
            "u21-elit": "u21-elite"}   # EP's league -> ours
# Elite Prospects fills in what the league sites leave out. Its Draft Center pool (the upcoming draft's prospects,
# with birth dates) gives a draft-year player's country and current team; for everyone else still without a
# country, EP's league table for his league this season does (matched by name and team).
EP_LEAGUES = {"ohl": "ohl", "whl": "whl", "qmjhl": "qmjhl", "ushl": "ushl", "bchl": "bchl", "ajhl": "ajhl",
              "sjhl": "sjhl", "mjhl": "mjhl", "ojhl": "ojhl", "cchl": "cchl", "mjahl": "mjahl", "gohl": "gojhl",
              "kijhl": "kijhl", "vijhl": "vijhl", "csshl": "csshl-u18"}
# The same person written two ways ("Timo"/"Timothy Kazda", "A.J."/"AJ") is merged by birth date and surname
# when the first names agree: one starts the other, they're a common nickname pair, or one letter apart.
NICKNAMES = {frozenset(p) for p in [
    ("nate", "nathan"), ("nate", "nathaniel"), ("kosta", "konstantinos"), ("kosta", "konstantin"), ("mike", "michael"),
    ("mikey", "michael"), ("danny", "daniel"), ("tony", "anthony"), ("zack", "zachary"), ("zack", "zachery"),
    ("jake", "jacob"), ("jim", "james"), ("jimmy", "james"), ("joe", "joseph"), ("joey", "joseph"), ("bill", "william"),
    ("billy", "william"), ("bob", "robert"), ("bobby", "robert"), ("dick", "richard"), ("rick", "richard"),
    ("ricky", "richard"), ("teddy", "edward"), ("ted", "edward"), ("sasha", "alexander"), ("sasha", "aleksandr"),
    ("misha", "mikhail"), ("dima", "dmitri"), ("dima", "dmitry"), ("vova", "vladimir"), ("kolya", "nikolai"),
    ("johnny", "jonathan"), ("jon", "jonathan"), ("nick", "nicholas"), ("nicky", "nicholas"), ("chris", "christopher"),
    ("matty", "matthew"), ("mitch", "mitchell"), ("ollie", "oliver"), ("bo", "beau")]}
TOURNAMENTS = {"iihf-wm20": 20, "iihf-wm18": 18}   # the only national-team events kept (the models use them): age limit
# Countries as the tables write them -> one spelling, for matching a tournament's players
COUNTRIES = {"swe": "sweden", "se": "sweden", "fin": "finland", "united states": "usa", "can": "canada", "cze": "czechia",
             "czech republic": "czechia", "svk": "slovakia", "sui": "switzerland", "ger": "germany", "lat": "latvia",
             "nor": "norway", "den": "denmark", "aut": "austria", "hun": "hungary", "fra": "france", "slo": "slovenia",
             "kaz": "kazakhstan", "blr": "belarus", "rus": "russia"}
FINNISH_JUNIOR = {"u18-sm-sarja", "u20-sm-sarja"}
SWEDISH = {"shl", "hockeyallsvenskan", "hockeyettan", "u20-nationell", "u18-nationell"}   # SHL tables give "N/A"
# Russia's leagues block scripts on their own sites; HockeyDB has their rosters (a season once it's well under way).
# Its rows give age and birthplace but not birth dates, so each teenager's date is read from his HockeyDB page once
# and kept (HOCKEYDB_BIRTHS); HockeyDB asks for a few seconds between requests.
# The KHL and MHL now come from the KHL's own app feed through puckscrape (with birth dates); the VHL still
# comes from HockeyDB.
RUSSIA = {352: "vhl"}   # HockeyDB league ids
HOCKEYDB_BIRTHS = WEB / "prospect_hockeydb_births.json"   # HockeyDB player id -> birth date (kept)
HOCKEYDB_SEASONS = WEB / "prospect_hockeydb_seasons.json"   # "<league id>:<year>" -> a complete season's rows (kept:
                                                            # it won't change, so it's read from HockeyDB once)
MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}
BLANK = {"", "n/a", "na", "nan", "-", "--", "none", "unknown"}
# A HockeyTech profile with no country often has its province or state (homeprov): AB, ON, Alaska...
PROVINCES = {"AB", "BC", "MB", "NB", "NL", "NS", "NT", "NU", "ON", "PE", "QC", "SK", "YT", "PEI", "PQ", "NF", "ALBERTA",
             "BRITISH COLUMBIA", "MANITOBA", "NEW BRUNSWICK", "NEWFOUNDLAND", "NEWFOUNDLAND AND LABRADOR", "NOVA SCOTIA",
             "NORTHWEST TERRITORIES", "NUNAVUT", "ONTARIO", "PRINCE EDWARD ISLAND", "QUEBEC", "QUÉBEC", "SASKATCHEWAN", "YUKON"}
STATES = {"AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA",
          "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR",
          "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "ALABAMA", "ALASKA", "ARIZONA",
          "ARKANSAS", "CALIFORNIA", "COLORADO", "CONNECTICUT", "DELAWARE", "FLORIDA", "GEORGIA", "HAWAII", "IDAHO",
          "ILLINOIS", "INDIANA", "IOWA", "KANSAS", "KENTUCKY", "LOUISIANA", "MAINE", "MARYLAND", "MASSACHUSETTS",
          "MICHIGAN", "MINNESOTA", "MISSISSIPPI", "MISSOURI", "MONTANA", "NEBRASKA", "NEVADA", "NEW HAMPSHIRE",
          "NEW JERSEY", "NEW MEXICO", "NEW YORK", "NORTH CAROLINA", "NORTH DAKOTA", "OHIO", "OKLAHOMA", "OREGON",
          "PENNSYLVANIA", "RHODE ISLAND", "SOUTH CAROLINA", "SOUTH DAKOTA", "TENNESSEE", "TEXAS", "UTAH", "VERMONT",
          "VIRGINIA", "WASHINGTON", "WEST VIRGINIA", "WISCONSIN", "WYOMING"}


def nation_of(v):
    """A table's nationality, or "" for the placeholders some sites print ("N/A")."""
    v = str(v or "").strip()
    return "" if v.lower() in BLANK else v


def height_of(v):
    """A height in inches from what the sites write: 6'1", 6'0.2, 6.03 and 5.10 (feet.inches), 73, 185 (cm); else None."""
    s = str(v if v is not None else "").strip()
    m = re.match(r"^([4-7])\s*(?:'|-|\.|’)\s*(\d{1,2}(?:\.\d+)?)\D*$", s)
    try:
        inches = int(m[1]) * 12 + float(m[2]) if m else float(s)
    except ValueError:
        return None
    inches = inches / 2.54 if inches > 120 else inches
    return round(inches, 1) if 60 <= inches <= 85 else None


def from_province(prov):
    p = str(prov or "").strip().upper().rstrip(".")
    return "Canada" if p in PROVINCES else "USA" if p in STATES else ""

log = logging.getLogger("prospects")


def name_key(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)|[^a-z\s'-]", " ", s).replace("-", " ").replace("'", "")
    return " ".join(sorted(s.split()))


def birth(v):
    """'May 28, 2008', 'Jun  1, 2007' or '2008-01-10' -> '2008-05-28'."""
    if not isinstance(v, str) or not v.strip():
        return None
    for fmt in ("%Y-%m-%d", "%b %d, %Y", "%B %d, %Y", "%d.%m.%Y"):
        try:
            return dt.datetime.strptime(re.sub(r"\s+", " ", v.strip()), fmt).date().isoformat()
        except ValueError:
            pass
    return None


def position(p):
    p = str(p or "").strip().lower()
    if p in {"g", "gk", "mv", "torhüter", "torhuter", "go", "goalie"}:
        return "G"
    if p in {"d", "de", "ld", "rd", "p", "op", "vp", "verteidiger", "defense", "defence", "def"} or p.startswith("d"):
        return "D"
    return "F" if p else None


def season_start(today=None):
    today = today or dt.date.today()
    return today.year if today.month >= 9 else today.year - 1


def window(draft_year):
    """Birth dates of a class: 18 by Sept 15 of its draft year, not by Sept 15 of the year before."""
    return dt.date(draft_year - 19, 9, 16).isoformat(), dt.date(draft_year - 18, 9, 15).isoformat()


def ep_table(code, y, phase):
    """A league's skaters from Elite Prospects, as the league site would give them; None if EP won't answer."""
    global EP_BLOCKED
    if EP_BLOCKED or code not in EP_TABLES or (code in TOURNAMENTS and os.environ.get("GITHUB_ACTIONS")):
        return None
    try:
        df = ps.eliteprospects.skaters(EP_TABLES[code], y, stats="regular" if phase == "regular" else "postseason")
    except Exception as e:
        EP_BLOCKED = True
        log.info("Elite Prospects %s %d %s: %s", code, y, phase, str(e)[:80])
        return None
    if df.empty:   # EP sometimes answers with an empty page instead of refusing
        return None
    return df.rename(columns={"player_id": "ep", "tp": "pts", "nation": "nationality"})


def tables(seasons, current=None):
    leagues = ps.leagues.leagues()
    kept = json.loads(KEPT.read_text(encoding="utf-8")) if KEPT.exists() else {}
    refused = json.loads(REFUSED.read_text(encoding="utf-8")) if REFUSED.exists() else {}
    refused = {k: v for k, v in refused.items() if int(k.split(":")[1]) in seasons}
    rows = []
    for code, country, level in zip(leagues.code, leagues.country, leagues.level):
        # men's club leagues, and the U20 and U18 World Championships
        if code in SKIP or "women" in str(level) or ("national" in str(level) and code not in TOURNAMENTS):
            continue
        for y in seasons:
            for phase in ("regular",) if code in TOURNAMENTS else ("regular", "playoffs"):   # tournaments: totals only
                slot = f"{code}:{y}:{phase}"
                if code in SLOW and y != current and slot in kept:
                    rows += kept[slot]
                    continue
                try:
                    df = ps.leagues.skaters(code, y, phase=phase)
                except Exception as e:
                    log.info("%s %d %s: %s", code, y, phase, str(e)[:70])
                    df = ep_table(code, y, phase)
                    if df is None and slot in refused:
                        rows += refused[slot]["rows"]
                        log.info("%s: using the %d rows read on %s", slot, len(refused[slot]["rows"]), refused[slot]["read"])
                    if df is None:
                        continue
                if df.empty:
                    continue
                bcol = next((c for c in ("birthdate", "birth_date") if c in df), None)
                start = len(rows)
                for r in df.to_dict("records"):
                    site_id = r.get("player_id")
                    rows.append({
                        "code": code, "country": REGION.get(country, country), "season": y, "type": "reg" if phase == "regular" else "po",
                        "name": r.get("player"), "key": name_key(r.get("player")), "born": birth(r.get(bcol)) if bcol else None,
                        "pos": position(r.get("position")), "team": r.get("team") or "",
                        "nation": nation_of(r.get("birthcntry")) or nation_of(r.get("nationality")),
                        "site_id": None if site_id is None or site_id != site_id else site_id, "ep": r.get("ep"),
                        "height": height_of(r.get("height")) or height_of(r.get("height_cm")),
                        "gp": int(r.get("gp") or 0), "g": int(r.get("g") or 0), "a": int(r.get("a") or 0), "pts": int(r.get("pts") or 0)})
                if code in SLOW and current is not None and y != current:
                    kept[slot] = rows[start:]
                if code in FLAKY:   # draft-age players, and those without a birth date (they may be)
                    refused[slot] = {"read": dt.date.today().isoformat(), "rows": [
                        r for r in rows[start:] if not isinstance(r["born"], str) or r["born"] >= f"{seasons[-1] - 18}-09-15"]}
                log.info("%s %d %s: %d", code, y, phase, len(df))
    REFUSED.write_text(json.dumps(dict(sorted(refused.items())), ensure_ascii=False, separators=(",", ":"), default=str),
                       encoding="utf-8")
    KEPT.write_text(json.dumps(dict(sorted(kept.items())), ensure_ascii=False, separators=(",", ":"), default=str),
                    encoding="utf-8")
    return pd.DataFrame(rows)


def name_tokens(n):
    """'A.J. Gladman' and 'AJ Gladman' -> ['aj', 'gladman']; accents and punctuation dropped."""
    s = unicodedata.normalize("NFKD", str(n or "")).encode("ascii", "ignore").decode().lower()
    toks = re.sub(r"[^a-z\s]", " ", s.replace(".", " ").replace("-", " ").replace("'", "")).split()
    i = 0
    while i < len(toks) and len(toks[i]) == 1:
        i += 1
    return ["".join(toks[:i])] + toks[i:] if i >= 2 else toks


# Transliteration variants of the same Russian/Ukrainian name ("Artyom"/"Artem", "Yevgeni"/"Evgeny",
# "Pustovoy"/"Pustovoi"), folded before names are compared.
FOLD = [("yo", "e"), ("jo", "e"), ("ye", "e"), ("je", "e"), ("iy", "y"), ("ii", "i"), ("yi", "i"), ("oy", "oi"),
        ("ay", "ai"), ("ey", "ei"), ("kh", "h"), ("ks", "x"), ("tz", "ts"), ("j", "y")]


def fold(word):
    for a, b in FOLD:
        word = word.replace(a, b)
    return re.sub(r"(.)\1", r"\1", word)   # doubled letters: "Kirillov"/"Kirilov"


def match_key(name):
    """A name for matching across sites: tokens folded and sorted ('Pustovoi Andrei' = 'Andrei Pustovoy'), without
    the middle initial the KHL feed adds to tell namesakes apart ('Sergei A. Skvortsov' = 'Sergei Skvortsov'; two
    namesakes then share the key, and a ranking that matches both is left unmatched)."""
    toks = name_tokens(name)
    return " ".join(sorted(fold(t) for i, t in enumerate(toks) if len(t) > 1 or i == 0))


def one_edit(a, b):
    """True if a and b differ by one inserted, deleted or changed letter."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = sorted((a, b), key=len)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def same_person(a, b):
    """Two spellings of one player born the same day: same surname and agreeing first names ("Timo"/"Timothy",
    "Nate"/"Nathan", "Xavier"/"Xavvier"), or the same first name with one surname inside the other ("Noah
    Gaudet-Barton"/"Noah Barton"). Different first names (twins: "Samuel"/"Simon Skrtic") are two people."""
    ra, rb = name_tokens(a), name_tokens(b)
    if len(ra) < 2 or len(rb) < 2:
        return False
    ta, tb = [fold(w) for w in ra], [fold(w) for w in rb]
    if sorted(ta) == sorted(tb):   # the same words in another order ("Neuenschwander Jonah")
        return True
    if ta[-1] != tb[-1]:
        return ta[0] == tb[0] and (set(ta[1:]) <= set(tb[1:]) or set(tb[1:]) <= set(ta[1:]))
    if frozenset((ra[0], rb[0])) in NICKNAMES:
        return True
    fa, fb = ta[0], tb[0]
    if fa == fb:
        return True
    short, long_ = sorted((fa, fb), key=len)
    return (len(short) >= 3 and long_.startswith(short)) or (len(short) >= 5 and one_edit(fa, fb))


def person_keys(t, old_ids=()):
    """One name key per player: rows born the same day whose names are two spellings of one person (same_person)
    share a key, the one his card already had (``old_ids``) or else the one he plays under this season."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    names = t.groupby(["born", "key"]).name.first()
    for born, keys in names.groupby(level=0):
        items = list(keys.items())
        for i, ((_, ka), na) in enumerate(items):
            find((born, ka))
            for (_, kb), nb in items[i + 1:]:
                if same_person(na, nb):
                    parent[find((born, ka))] = find((born, kb))
    members = {}
    for node in list(parent):
        members.setdefault(find(node), []).append(node)
    current = t.assign(_gp=t.gp.where(t.type == "reg", 0)).groupby(["born", "key"]).agg(season=("season", "max"), gp=("_gp", "sum"))
    canon = {}
    for nodes in members.values():
        def rank(node):
            born, key = node
            pid = f"{key.replace(' ', '-')}-{born}"
            s = current.loc[node] if node in current.index else None
            return (pid in old_ids, int(s.season) if s is not None else 0, int(s.gp) if s is not None else 0)
        best = max(nodes, key=rank)[1]
        for node in nodes:
            canon[node] = best
    return [canon.get((b, k), k) for b, k in zip(t.born, t.key)]


def team_key(s):
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower())


def same_team(a, b):
    """'HC Kometa Brno U20' ~ 'HC KOMETA BRNO', 'CSKA Moskva' ~ 'CSKA': one name inside the other, or a shared
    word of five letters or more."""
    ka, kb = team_key(a), team_key(b)
    if not ka or not kb:
        return False
    if ka in kb or kb in ka:
        return True
    words = lambda s: {w for w in re.findall(r"[a-z]{5,}", unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower())}
    return bool(words(a) & words(b) - {"hockey", "junior", "juniors", "academy", "prep", "club"})


EP_POOL = WEB / "prospect_ep_pool.json"   # the last Draft Center pool read (kept: EP challenges GitHub's runners)
EP_COLUMNS = ["draft_year", "player", "player_id", "position", "dob", "nation", "team", "league"]
EP_BLOCKED = False   # set once EP answers with a Cloudflare challenge: nothing more is asked of it this run


def ep_pool(draft_year):
    """Elite Prospects' Draft Center pool for a draft year (its ranked and unranked prospects, with birth dates,
    country and current team). Elite Prospects puts a Cloudflare challenge on datacenter addresses like GitHub's
    runners, so the pool is kept in web/prospect_ep_pool.json whenever it's read, and that copy is used when EP
    can't be reached (run web/prospects.py from a home connection now and then to refresh it)."""
    global EP_BLOCKED
    df = pd.DataFrame()
    try:
        df = ps.eliteprospects.draft_rankings("consolidated-ranking", unranked=True)
    except Exception as e:
        log.info("Elite Prospects pool: %s", str(e)[:80])
    if not df.empty and "draft_year" in df and (df.draft_year == draft_year).any():
        df = df[df.draft_year == draft_year].drop_duplicates("player_id")
        EP_POOL.write_text(json.dumps({"draft_year": draft_year, "read": dt.date.today().isoformat(),
                                       "players": df[[c for c in EP_COLUMNS if c in df]].astype(object)
                                       .where(df.notna(), None).to_dict("records")}, ensure_ascii=False, default=str),
                           encoding="utf-8")
        log.info("Elite Prospects pool for %d: %d players", draft_year, len(df))
    else:
        EP_BLOCKED = True
        kept = json.loads(EP_POOL.read_text(encoding="utf-8")) if EP_POOL.exists() else {}
        if kept.get("draft_year") != draft_year:
            log.info("Elite Prospects pool: not reachable, and no kept pool for %d", draft_year)
            return pd.DataFrame()
        df = pd.DataFrame(kept["players"])
        log.info("Elite Prospects pool: not reachable; using the one kept from %s (%d players)", kept.get("read"), len(df))
    df = df.copy()
    df["key"] = df.player.map(name_key)
    df["born"] = df.dob.astype(str).str[:10]
    return df


def ep_league(name):
    """An EP league name as the card's league key: 'OHL' -> 'ohl', 'Czechia U20' -> 'czechia-u20'."""
    return re.sub(r"\s+", "-", str(name or "").strip().lower())


def seed_births(t, pool, season):
    """Birth dates from EP's pool for rows without one (the Czech and Swiss sites publish none): the row's name is
    a pool player's and it's at the team EP lists him with this season, or it's an EP row with his EP id."""
    if pool.empty:
        return t
    by_id = {int(r.player_id): r.born for r in pool.itertuples() if pd.notna(r.player_id)}
    ep = t.ep if "ep" in t else pd.Series([None] * len(t), index=t.index)
    t = t.assign(born=[b if isinstance(b, str) or pd.isna(e) else by_id.get(int(e)) for b, e in zip(t.born, ep)])
    by_key = {k: g for k, g in pool.groupby("key")}
    born = list(t.born)
    for i, (b, k, team, y) in enumerate(zip(t.born, t.key, t.team, t.season)):
        if isinstance(b, str) or k not in by_key or y != season:
            continue
        hit = [r for r in by_key[k].itertuples() if same_team(team, r.team)]
        if len(hit) == 1:
            born[i] = hit[0].born
    seeded = sum(isinstance(a, str) and not isinstance(b, str) for a, b in zip(born, t.born))
    log.info("Birth dates from the Elite Prospects pool: %d rows", seeded)
    return t.assign(born=born)


def seed_tournaments(t):
    """Birth dates for tournament rows (EP's tables have none): the one player our league tables have with that name
    (or a spelling of it), young enough to play there, and not of another country. Two such players: neither."""
    country = lambda v: COUNTRIES.get(nation_of(v).lower(), nation_of(v).lower())
    has = t.born.map(lambda b: isinstance(b, str))
    people, nations = {}, {}
    for r in t[has & ~t.code.isin(TOURNAMENTS)].drop_duplicates(["name", "born", "nation"]).itertuples():
        if name_tokens(r.name):
            people.setdefault(fold(name_tokens(r.name)[-1]), set()).add((r.name, r.born))
            nations.setdefault((r.name, r.born), set()).add(country(r.nation))
    born = list(t.born)
    for i, (code, name, nation, season, ok) in enumerate(zip(t.code, t.name, t.nation, t.season, has)):
        if ok or code not in TOURNAMENTS or not name_tokens(name):
            continue
        oldest = f"{season + 1 - TOURNAMENTS[code]}-01-01"
        hits = set()
        for who in people.get(fold(name_tokens(name)[-1]), ()):
            theirs = nations[who] - {""}
            if who[1] >= oldest and same_person(name, who[0]) and (not theirs or country(nation) in theirs):
                hits.add(who[1])
        if len(hits) == 1:
            born[i] = hits.pop()
    log.info("Birth dates for tournament rows: %d of %d", sum(isinstance(b, str) for b, c in zip(born, t.code) if c in TOURNAMENTS),
             t.code.isin(TOURNAMENTS).sum())
    return t.assign(born=born)


def career_lines(df, aliases, seasons):
    """EP's career lines as card lines: the seasons the cards use, in leagues and tournaments the models rate.
    Its NTDP line is the team's whole schedule, USHL games included, which would count those twice: left out."""
    out = []
    for r in df.to_dict("records"):
        key = aliases.get(str(r["league"]).lower()) or aliases.get(str(r["league_name"]).lower())
        season = int(str(r["season"])[:4])
        if key and key != "ntdp" and season in seasons:
            out.append({"season": season, "type": "reg" if r["phase"] == "regular" else "po", "league": key, "team": r["team"] or "",
                        "gp": int(r["gp"]), "g": int(r["g"]), "a": int(r["a"]), "pts": int(r["tp"])})
    return out


def kept_careers(players):
    """What CAREERS holds, for the players still in the two classes: (finished seasons checked, {player id: entry},
    {EP id: birth date})."""
    d = json.loads(CAREERS.read_text(encoding="utf-8")) if CAREERS.exists() else {}
    return d.get("checked", []), {pid: c for pid, c in d.get("players", {}).items() if pid in players}, d.get("births", {})


def restore_cards(players, lists):
    """Put back the cards only EP has: the build's league sites don't list those players, or not with a birth date."""
    d = json.loads(CAREERS.read_text(encoding="utf-8")) if CAREERS.exists() else {}
    for pid, c in d.get("players", {}).items():
        if "card" in c and pid not in players and str(c["card"]["class"]) in lists:
            add_card(players, lists, pid, c["card"])


def add_card(players, lists, pid, card):
    players[pid] = {"id": pid, "draft": None, "stats": [], **card}
    lists[str(card["class"])]["players"] = sorted({*lists[str(card["class"])]["players"], pid})


def find_missing(players, lists, kept, births, tables, y, limit=SEEK_LIMIT):
    """Cards for draft-eligible players we don't have: whoever EP's events and leagues list that no card is linked to,
    and whose EP page gives a birth date in the two classes. ``births`` keeps the dates read, so a page is read once."""
    import build
    aliases = {**build.model_spec()["aliases"], **EP_CHECK}
    club = {t[0]: t[3] for t in tables if t[1:3] == (y, "reg")}
    sources = []
    for slug in SEEK_EVENTS:
        for season in (y, y - 1):
            try:
                sources.append(ps.eliteprospects.skaters(slug, season))
            except Exception as e:
                log.info("Elite Prospects %s %d: %s", slug, season, str(e)[:70])
    sources += [club[lg].sort_values("tp", ascending=False) for lg in SEEK_LEAGUES if lg in club]
    linked = {c["ep"] for c in kept.values() if c.get("ep")}
    queue = {}
    for df in sources:
        for r in df.to_dict("records") if len(df) else []:
            e = r["player_id"]
            if pd.notna(e) and int(e) >= SEEK_FROM and int(e) not in linked and str(int(e)) not in births and position(str(r["position"]).split("/")[0]) != "G":
                queue.setdefault(int(e), r)
    read = dict(list(queue.items())[:limit])
    log.info("Elite Prospects: %d players without a card to look up, %d this run", len(queue), len(read))
    df = ps.eliteprospects.careers([r["link"] for r in read.values()]) if read else pd.DataFrame()
    windows = {int(c): window(int(c)) for c in lists}
    born_on = {}
    for pid, p in players.items():
        born_on.setdefault(p["birthDate"], []).append(pid)
    added = []
    for e, lines in df.groupby("player_id") if len(df) else []:
        r, born = read[int(e)], lines.dob.iloc[0]
        births[str(int(e))] = born or ""
        cls = next((c for c, (lo, hi) in windows.items() if born and lo <= born <= hi), None)
        if cls is None:
            continue
        mine = [pid for pid in born_on.get(born, []) if same_person(players[pid]["name"], r["player"])]
        if len(mine) > 1:
            continue
        entry = {"ep": int(e), "read": dt.date.today().isoformat(), "stats": career_lines(lines, aliases, {y - 1, y}),
                 "height": page_height(lines)}
        if mine:   # he has a card, under another spelling or league: now it's linked
            kept[mine[0]] = {**kept.get(mine[0], {}), **entry}
            continue
        now = lines[(lines.season.str[:4] == str(y)) & (lines.phase == "regular") & ~lines.league.isin([*SEEK_EVENTS, "international-jr"])]
        now = now.sort_values("gp", ascending=False)
        slug = now.league.iloc[0] if len(now) else ""
        card = {"name": r["player"], "birthDate": born, "position": position(str(r["position"]).split("/")[0]),
                "team": (now.team.iloc[0] or "") if len(now) else "", "league": aliases.get(slug, slug), "nation": nation_of(r["nation"]), "class": cls}
        pid = f"{name_key(r['player']).replace(' ', '-')}-{born}"
        if pid in players:
            continue
        add_card(players, lists, pid, card)
        kept[pid] = {**entry, "card": card}
        born_on.setdefault(born, []).append(pid)
        added.append(f"{r['player']} ({cls})")
    log.info("Elite Prospects: %d new cards: %s", len(added), ", ".join(added))


def ep_gaps(players, kept, league, season, phase, df):
    """Compare one EP league table with the cards: the players to read, because EP has more games for them there.
    Learns EP ids (by name, and by team when the spelling or the name isn't unique) and fills in missing countries."""
    games = lambda p: sum(s["gp"] for s in p["stats"] if (s["season"], s["type"], s["league"]) == (season, phase, league))
    known = {}
    for pid, c in kept.items():
        if c.get("ep"):
            known.setdefault(c["ep"], pid)
    rows, by_key = {}, {}
    df = df[df.player_id.notna() & (pd.to_numeric(df.gp, errors="coerce") > 0)]   # some are listed without games
    for r in df.to_dict("records"):
        if r["player"]:
            rows.setdefault(int(r["player_id"]), []).append(r)
    for e, rs in rows.items():
        by_key.setdefault(match_key(rs[0]["player"]), []).append(e)
    for pid, p in players.items():
        if kept.get(pid, {}).get("ep") or not games(p):
            continue
        teams = [s["team"] for s in p["stats"] if (s["season"], s["type"], s["league"]) == (season, phase, league)]
        mates = lambda e: any(same_team(t, r["team"]) for t in teams for r in rows[e])
        hits = by_key.get(match_key(p["name"]), [])
        if len(hits) != 1:
            hits = [e for e in hits or rows if mates(e) and same_person(p["name"], rows[e][0]["player"])]
        if len(hits) == 1 and hits[0] not in known and hits[0] not in kept.get(pid, {}).get("not", []):
            kept.setdefault(pid, {})["ep"] = hits[0]
            known[hits[0]] = pid
    short = set()
    for e, rs in rows.items():
        pid = known.get(e)
        if pid is None:
            continue
        nation = nation_of(rs[0].get("nation"))
        if nation and not players[pid]["nation"]:
            players[pid]["nation"] = nation
        if sum(int(r["gp"]) for r in rs) > games(players[pid]):
            short.add(pid)
    return short


def check_games(players, checked, kept, y, today):
    """Every league in EP_CHECK against the cards: this season's on every run, last season's once. -> the players short,
    and the tables read."""
    slots = [(y, "reg")] + ([(y, "po")] if 2 <= today.month <= 8 else [])
    slots += [] if y - 1 in checked else [(y - 1, "reg"), (y - 1, "po")]
    tables, unread = [], []
    for season, phase in slots:
        for slug, league in EP_CHECK.items():
            try:
                df = ps.eliteprospects.skaters(slug, season, stats="regular" if phase == "reg" else "postseason")
            except Exception as e:
                log.info("Elite Prospects %s %d %s: %s", slug, season, phase, str(e)[:70])
                df = pd.DataFrame()
            if df.empty:
                unread += [(slug, season)] if phase == "reg" else []   # a league's playoffs may simply not exist
                continue
            tables.append((league, season, phase, df))
    for t in tables:   # first who's who, so that a player known from one league is found in all of them
        ep_gaps(players, kept, *t)
    short = set()
    for league, season, phase, df in tables:
        gaps = ep_gaps(players, kept, league, season, phase, df)
        log.info("Elite Prospects %s %d %s: %d players, %d prospects short", league, season, phase, len(df), len(gaps))
        short |= gaps
    if y - 1 not in checked and not any(season == y - 1 for _, season in unread):
        checked.append(y - 1)
    log.info("Elite Prospects: %d prospects short of games; tables with nothing in them: %s", len(short), unread or "none")
    return short, tables


def page_height(lines):
    return height_of(lines.height_cm.iloc[0]) if "height_cm" in lines else None


def combine(players):
    """Heights measured at the draft combine, from the NHL's feed (asked on every run), over any other source's."""
    sys.path.insert(0, str(WEB.parent / "training"))
    import heights
    try:
        rows = heights.combine_heights()
    except Exception as e:
        log.info("combine: %s", str(e)[:70])
        return
    found = 0
    for r in rows:
        mine = [p for p in players.values() if p["class"] == r["draftYear"] and same_person(p["name"], r["name"])]
        if len(mine) == 1:
            mine[0]["height"] = r["height"]
            found += 1
    log.info("combine: %d measured heights, %d for these classes", len(rows), found)


def read_careers(players, kept, pids, seasons):
    """Read these players' EP pages and keep their lines. A page that can't be read keeps its last ones."""
    import build   # this folder's build.py: how EP's league names map to the models' leagues
    aliases = {**build.model_spec()["aliases"], **EP_CHECK}
    ids = {pid: kept[pid]["ep"] for pid in pids if kept.get(pid, {}).get("ep")}
    df = ps.eliteprospects.careers([f"/player/{e}/{pid[:-11]}" for pid, e in ids.items()]) if ids else pd.DataFrame()
    by_ep = dict(list(df.groupby("player_id"))) if len(df) else {}
    for pid, e in ids.items():
        if e not in by_ep:
            continue
        # his birth date has to agree: an id matched to the wrong player must not bring his stats along
        if by_ep[e].dob.iloc[0] == players[pid]["birthDate"]:
            kept[pid] |= {"read": dt.date.today().isoformat(), "stats": career_lines(by_ep[e], aliases, seasons), "height": page_height(by_ep[e])}
        else:
            log.info("%s: Elite Prospects' %d is someone else, born %s", pid, e, by_ep[e].dob.iloc[0])
            kept[pid] = {"not": [*kept[pid].get("not", []), e]}
    log.info("Elite Prospects careers: %d of %d pages", len(by_ep), len(ids))


def merge_careers(players, kept):
    """Put the kept EP lines on the cards: a league, season and phase we lack, or have with fewer games than EP."""
    changed = 0
    slot = lambda s: (s["season"], s["type"], s["league"])
    for pid, c in kept.items():
        if pid not in players:
            continue
        mine, ep = {}, {}
        for rows, to in ((players[pid]["stats"], mine), (c.get("stats", []), ep)):
            for s in rows:
                to.setdefault(slot(s), []).append(s)
        games = lambda rows: sum(s["gp"] for s in rows)
        better = {k: rows for k, rows in ep.items() if games(rows) > games(mine.get(k, []))}
        if c.get("height") and not players[pid].get("height"):
            players[pid]["height"] = c["height"]
        if better:
            players[pid]["stats"] = [s for rows in {**mine, **better}.values() for s in rows]
            changed += 1
    log.info("Elite Prospects careers: new lines for %d players", changed)


def careers(today=None):
    """The home refresh: the tournaments, and every prospect's games checked against EP, merged into the built cards."""
    out = json.loads(OUT.read_text(encoding="utf-8"))
    y, players = out["season"], out["players"]
    refused = json.loads(REFUSED.read_text(encoding="utf-8")) if REFUSED.exists() else {}
    people = [{"code": "", "name": p["name"], "born": p["birthDate"], "nation": p["nation"], "season": y, "ep": None, "pid": pid}
              for pid, p in players.items() if p["birthDate"]]
    for code in TOURNAMENTS:
        df = ep_table(code, y, "regular")
        if df is None:
            continue
        rows = [{"code": code, "country": "International", "season": y, "type": "reg", "name": r["player"], "key": name_key(r["player"]),
                 "born": None, "pos": position(r["position"]), "team": r["team"] or "", "nation": nation_of(r["nationality"]),
                 "site_id": None, "ep": r["ep"], "gp": int(r["gp"] or 0), "g": int(r["g"] or 0), "a": int(r["a"] or 0),
                 "pts": int(r["pts"] or 0)} for r in df.to_dict("records")]
        refused[f"{code}:{y}:regular"] = {"read": (today or dt.date.today()).isoformat(), "rows": rows}
        t = seed_tournaments(pd.DataFrame(people + rows))
        found = {}
        for r in people:
            found.setdefault(r["born"], []).append(r)
        for r in t[t.code == code].itertuples():
            same = [q["pid"] for q in found.get(r.born, []) if same_person(q["name"], r.name)] if isinstance(r.born, str) else []
            if len(same) == 1:
                players[same[0]].setdefault("ep", int(r.ep))
    REFUSED.write_text(json.dumps(dict(sorted(refused.items())), ensure_ascii=False, separators=(",", ":"), default=str), encoding="utf-8")
    restore_cards(players, out["classes"])
    checked, kept, births = kept_careers(players)
    for pid, p in players.items():
        if p.get("ep") and p["ep"] not in kept.get(pid, {}).get("not", []):
            kept.setdefault(pid, {})["ep"] = int(p["ep"])
    always = {pid for pid, p in players.items() if p.get("ep")}   # the pool and the tournaments
    short, tables = check_games(players, checked, kept, y, today or dt.date.today())
    # Whoever has no height yet, a few hundred a run ("height" in his entry: his page was read, with or without one)
    no_height = [pid for pid, c in kept.items() if c.get("ep") and "height" not in c and not players[pid].get("height")]
    log.info("Elite Prospects: %d players without a height", len(no_height))
    read_careers(players, kept, sorted(always | short | set(no_height[:HEIGHT_LIMIT])), {y - 1, y})
    find_missing(players, out["classes"], kept, births, tables, y)
    merge_careers(players, kept)
    combine(players)
    CAREERS.write_text(json.dumps({"checked": checked, "players": dict(sorted(kept.items())), "births": births}, ensure_ascii=False,
                                  separators=(",", ":")), encoding="utf-8")
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def ep_league_nations(players, season, cache):
    """Countries for players still without one, from EP's league table for the league they play in this season
    (matched by name and team). Found countries are kept in ``cache`` ("ep:<player id>"), so a player is
    looked up once."""
    for pid, p in players.items():
        if not p["nation"] and cache.get(f"ep:{pid}"):
            p["nation"] = cache[f"ep:{pid}"]
    blank = {}
    for pid, p in players.items():
        if not p["nation"] and p["league"] in EP_LEAGUES:
            blank.setdefault(p["league"], []).append(pid)
    if EP_BLOCKED:
        log.info("Elite Prospects isn't answering this run: countries kept from earlier runs only")
        return
    for league, pids in blank.items():
        try:
            df = ps.eliteprospects.skaters(EP_LEAGUES[league], f"{season}-{season + 1}")
        except Exception as e:
            log.info("Elite Prospects %s: %s; no more EP lookups this run", league, str(e)[:70])
            break
        if df.empty:   # EP returns nothing (rather than raising) when Cloudflare keeps refusing
            log.info("Elite Prospects %s: nothing returned; no more EP lookups this run", league)
            break
        df = df.assign(key=df.player.map(name_key))
        found = 0
        for pid in pids:
            p = players[pid]
            rows = df[(df.key == name_key(p["name"])) & df.nation.notna()]
            if len(rows) > 1:
                rows = rows[[same_team(p["team"], tm) for tm in rows.team]]
            if len(rows) == 1:
                p["nation"] = cache[f"ep:{pid}"] = rows.nation.iloc[0]
                found += 1
        log.info("Elite Prospects %s: countries for %d of %d players", league, found, len(pids))


def apply_ep_pool(players, ids, pool, draft_year, season, spellings=None):
    """EP's pool on a class: a matched player missing a country gets EP's, and one whose current team the league
    sites don't show (no line this season, or no team) gets EP's current team and league. Pool players the sites
    don't have are added as EP lists them."""
    if pool.empty:
        return
    mine = {}
    for pid in ids:
        p = players[pid]
        mine.setdefault(p["birthDate"], []).append(pid)
    added = updated = 0
    for r in pool.itertuples():
        hits = [pid for pid in mine.get(r.born, [])
                if any(same_person(nm, r.player) for nm in (spellings or {}).get(pid, set()) | {players[pid]["name"]})]
        if len(hits) == 1:
            p = players[hits[0]]
            if spellings is not None:
                spellings.setdefault(hits[0], set()).add(r.player)
            p["ep"] = (int(r.player_id) if pd.notna(r.player_id) else None)
            if not p["nation"] and isinstance(r.nation, str):
                p["nation"] = r.nation
            stale = not any(s["season"] == season and s["type"] == "reg" and not s["league"].startswith("wjc") for s in p["stats"])
            if (stale or not p["team"]) and isinstance(r.team, str) and r.team:
                p["team"], p["league"] = r.team, KEYS.get(ep_league(r.league), ep_league(r.league))
                updated += 1
        elif not hits:
            pid = f"{r.key.replace(' ', '-')}-{r.born}"
            if pid not in players:
                players[pid] = {"id": pid, "name": r.player, "birthDate": r.born, "position": position(str(r.position).split("/")[0]),
                                "team": r.team if isinstance(r.team, str) else "", "league": ep_league(r.league),
                                "nation": r.nation if isinstance(r.nation, str) else "", "draft": None, "class": draft_year,
                                "stats": [], "ep": (int(r.player_id) if pd.notna(r.player_id) else None)}
                ids.append(pid)
                added += 1
    log.info("%d class: Elite Prospects updated %d teams, added %d players", draft_year, updated, added)


def hockeydb_birth(pid, cache):
    """A HockeyDB player's birth date from his page ("Born Feb 22 2007"), kept in ``cache``."""
    k = str(int(pid))
    if k not in cache:
        try:
            text = ps.hockeydb._soup(f"/ihdb/stats/pdisplay.php?pid={k}").get_text(" ", strip=True)
            m = re.search(r"Born\s+([A-Z][a-z]{2})[a-z]*\.?\s+(\d{1,2}),?\s+(\d{4})", text)
            cache[k] = f"{m.group(3)}-{MONTHS[m.group(1)]:02d}-{int(m.group(2)):02d}" if m and m.group(1) in MONTHS else ""
        except Exception as e:
            log.info("hockeydb %s: %s", k, str(e)[:60])
            return ""
    return cache[k]


def russia_tables(seasons, current, max_age=18):
    """The KHL, VHL and MHL from HockeyDB: rows like tables()'s for every player ``max_age`` or younger that season.
    A complete season is read once and kept; the season under way is read each run. If HockeyDB refuses (403),
    nothing more is asked of it this run."""
    births = json.loads(HOCKEYDB_BIRTHS.read_text(encoding="utf-8")) if HOCKEYDB_BIRTHS.exists() else {}
    kept = json.loads(HOCKEYDB_SEASONS.read_text(encoding="utf-8")) if HOCKEYDB_SEASONS.exists() else {}
    rows, refused = [], False
    for lid, code in RUSSIA.items():
        for y in seasons:
            key = f"{lid}:{y}"
            if y != current and key in kept:
                rows += kept[key]
                continue
            if refused:
                continue
            try:
                df = ps.hockeydb.skaters(lid, y)
            except Exception as e:
                log.info("%s %d: %s", code, y, str(e)[:70])
                refused = refused or "403" in str(e)
                continue
            if df.empty:
                log.info("%s %d: not on HockeyDB yet", code, y)
                continue
            young = df[pd.to_numeric(df.age, errors="coerce") <= max_age]
            start = len(rows)
            for r in young.to_dict("records"):
                born = hockeydb_birth(r["pid"], births)
                if not born:
                    continue
                place = str(r.get("birthplace") or "")
                nation = place.split(":")[0].strip() if ":" in place else "Russia"
                base = {"code": code, "country": "Russia", "season": y, "name": r["player"], "key": name_key(r["player"]),
                        "born": born, "pos": position(r.get("pos")), "team": r.get("team") or "", "nation": nation,
                        "site_id": None}
                rows.append(base | {"type": "reg", "gp": int(r.get("gp") or 0), "g": int(r.get("g") or 0),
                                    "a": int(r.get("a") or 0), "pts": int(r.get("pts") or 0)})
                if int(r.get("po_gp") or 0):
                    rows.append(base | {"type": "po", "gp": int(r["po_gp"]), "g": int(r.get("po_g") or 0),
                                        "a": int(r.get("po_a") or 0), "pts": int(r.get("po_pts") or 0)})
            if y != current and all(hockeydb_birth(p, births) for p in young.pid):   # complete: keep it
                kept[key] = rows[start:]
            log.info("%s %d: %d players %d or younger", code, y, len(young), max_age)
    HOCKEYDB_BIRTHS.write_text(json.dumps(dict(sorted(births.items())), separators=(",", ":")), encoding="utf-8")
    HOCKEYDB_SEASONS.write_text(json.dumps(dict(sorted(kept.items())), ensure_ascii=False, separators=(",", ":")),
                                encoding="utf-8")
    return pd.DataFrame(rows)


def hockeytech_nation(code, site_id, cache):
    """A HockeyTech player's country from his profile (the stats tables leave it blank): his home country, else his
    birth country, else the country of his home province or state. Kept in web/prospect_nations.json; one cached
    blank is looked up again."""
    from puckscrape.leagues import LEAGUES, hockeytech
    lg = LEAGUES.get(code)
    if lg is None or lg.adapter is not hockeytech or site_id is None or site_id != site_id:
        return ""
    client = lg.opts["client"]
    k = f"{client}:{int(site_id)}"
    if not cache.get(k):
        try:
            info = hockeytech._kit(client, view="player", category="profile", player_id=int(site_id)).get("Player") or {}
            cache[k] = (nation_of(info.get("homecntry")) or nation_of(info.get("birthcntry"))
                        or from_province(info.get("homeprov")) or from_province(info.get("birthprov")))
        except Exception as e:
            log.info("profile %s: %s", k, str(e)[:60])
            return ""
    return cache[k]


def own_rankings(year):
    """The saved rankings for a draft year: {list name: [{"rank", "name", "born"}]}."""
    out = {}
    for path in sorted((OWN_RANKINGS / str(year)).glob("*.csv")):
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        title = next((l.split(":", 1)[1].strip() for l in lines if l.lower().startswith("# title:")), path.stem)
        rows = [l for l in lines if l.strip() and not l.lstrip().startswith("#")]
        df = pd.read_csv(io.StringIO("\n".join(rows)), dtype=str).fillna("")
        out[title] = [{"rank": int(r["rank"]), "name": r["name"].strip(), "born": birth(r.get("born", "")) or ""}
                      for r in df.to_dict("records") if r.get("rank", "").strip().isdigit() and r.get("name", "").strip()]
    return out


def central_scouting(year):
    """NHL Central Scouting's lists for a draft year (once published): {list name: [players]}."""
    out = {}
    for category in (1, 2):           # North American skaters, international skaters
        try:
            d = _http.get_json(RANKINGS.format(year=year, category=category))
        except Exception:
            continue
        rows = d.get("rankings") or []
        if rows:
            name = next((c["name"] for c in d.get("categories", []) if c.get("id") == category), f"list {category}")
            out[f"Central Scouting: {name}"] = rows
    return out


def build(today=None):
    y = season_start(today)
    old_ids = set(json.loads(OUT.read_text(encoding="utf-8")).get("players", {})) if OUT.exists() else set()
    t = pd.concat([tables([y - 1, y], current=y), russia_tables([y - 1, y], current=y)], ignore_index=True)
    t = t[t.pos != "G"]
    pool = ep_pool(y + 1)
    t = seed_births(t, pool, y)
    classes = {y + 1: "draft year", y + 2: "D-1"}
    # Birth dates for players listed without one: the unique same-name player with one in the same country
    known = t.dropna(subset=["born"]).groupby(["country", "key"]).born.agg(lambda b: b.iloc[0] if b.nunique() == 1 else None)
    t["born"] = [b if isinstance(b, str) else known.get((c, k)) for b, c, k in zip(t.born, t.country, t.key)]   # NaN is truthy
    t = seed_tournaments(t)
    t = t.dropna(subset=["born"])
    # An NCAA line in a season the same name also played junior is two people (an older college player who
    # shares a prospect's name): a teenager doesn't play both in one season, so the NCAA line goes.
    club = t[(t.code != "ncaa") & (t.type == "reg") & ~t.code.isin(TOURNAMENTS)]   # college players do play the World Juniors
    junior = set(zip(club.key, club.born, club.season))
    namesake = pd.Series([(k, b, y) in junior for k, b, y in zip(t.key, t.born, t.season)], index=t.index)
    # Nor is anyone in college before 17 (on October 1 of the season): a younger "match" is a namesake too
    too_young = pd.Series([b > f"{y - 17}-10-01" for b, y in zip(t.born, t.season)], index=t.index)
    t = t[~((t.code == "ncaa") & (namesake | too_young))]
    # Two spellings of one player ("Timo"/"Timothy Kazda") become one, so his new team isn't left on a second card
    t = t.assign(key=person_keys(t, old_ids))
    players, lists = {}, {}
    nations = json.loads(NATIONS.read_text(encoding="utf-8")) if NATIONS.exists() else {}
    games = json.loads(GAMES.read_text(encoding="utf-8")) if GAMES.exists() else {}
    day = (today or dt.date.today()).isoformat()
    new_games, spellings = {}, {}
    for draft_year, label in classes.items():
        lo, hi = window(draft_year)
        c = t[(t.born >= lo) & (t.born <= hi)]
        ids = []
        for (key, born), g in c.groupby(["key", "born"]):
            pid = f"{key.replace(' ', '-')}-{born}"
            club = g[~g.code.isin(TOURNAMENTS)]   # a national team isn't his team
            club = club if len(club) else g
            reg = club[(club.type == "reg") & (club.season == y)]
            # this season's teams: the one where his games went up most recently, else the one with the most games
            seen = {}
            for r in reg.itertuples():
                k, before = f"{r.code}|{r.team}", games.get(pid, {}).get(f"{r.code}|{r.team}")
                went_up = day if before is not None and r.gp > before[0] else (before[1] if before else "")
                seen[r.Index] = went_up
                new_games.setdefault(pid, {})[k] = [int(r.gp), went_up]
            main = (reg.assign(_seen=reg.index.map(seen)).sort_values(["_seen", "gp"], ascending=False).iloc[0]
                    if len(reg) else club.sort_values("gp", ascending=False).iloc[0])
            nation = next((n for n in g.nation if n), "")
            for r in g.itertuples():           # still blank: a HockeyTech profile has it
                if nation:
                    break
                nation = hockeytech_nation(r.code, r.site_id, nations)
            if not nation and set(g.code) & FINNISH_JUNIOR:
                nation = "Finland"   # Finland's junior leagues publish no nationality; nearly all their players are Finnish
            if not nation and set(g.code) & SWEDISH:
                nation = "Sweden"    # nor do Sweden's ("N/A"); nearly all their draft-age players are Swedish
            players[pid] = {
                "id": pid, "name": main["name"], "birthDate": born, "position": g.pos.mode().iloc[0],
                "team": main["team"], "league": KEYS.get(main["code"], main["code"]), "nation": nation,
                "draft": None, "class": draft_year,
                "stats": [{"season": int(r.season), "type": r.type, "league": KEYS.get(r.code, r.code), "team": r.team,
                           "gp": r.gp, "g": r.g, "a": r.a, "pts": r.pts} for r in g.itertuples() if r.gp > 0]}
            ep_id = next((int(e) for e in g.ep if pd.notna(e)), None)
            if ep_id:
                players[pid]["ep"] = ep_id
            tall = g.dropna(subset=["height"]).sort_values("season").height if "height" in g else []
            if len(tall):
                players[pid]["height"] = float(tall.iloc[-1])
            spellings[pid] = set(g.name)
            ids.append(pid)
        if draft_year == y + 1:
            apply_ep_pool(players, ids, pool, draft_year, y, spellings)
        # Every spelling a player was found under, for matching rankings ("Timothy" in a list, "Timo" in the OHL's table)
        in_class = {}
        for pid in ids:
            for nm in spellings.get(pid, set()) | {players[pid]["name"]}:
                if pid not in in_class.setdefault(match_key(nm), []):
                    in_class[match_key(nm)].append(pid)
        # Central Scouting ranks, matched by name and birth date; ranked players we have no table for are added
        ranks = {}
        for list_name, rows in central_scouting(draft_year).items():
            ranks[list_name] = {}
            for r in rows:
                nm = f"{r.get('firstName', '')} {r.get('lastName', '')}".strip()
                born = (r.get("birthDate") or "")[:10]
                found = [p for p in in_class.get(match_key(nm), []) if players[p]["birthDate"] == born]
                pid = found[0] if len(found) == 1 else f"{name_key(nm).replace(' ', '-')}-{born}"
                if pid not in players:
                    players[pid] = {"id": pid, "name": nm, "birthDate": born, "position": position(r.get("positionCode")),
                                    "team": r.get("lastAmateurClub", ""), "league": (r.get("lastAmateurLeague") or "").lower(),
                                    "nation": r.get("birthCountry", ""), "draft": None, "class": draft_year, "stats": []}
                    ids.append(pid)
                ranks[list_name][pid] = r.get("finalRank") or r.get("midtermRank")
                if height_of(r.get("heightInInches")):   # Central Scouting measures its players: better than a team's listing
                    players[pid]["height"] = height_of(r["heightInInches"])
        # Saved rankings, matched by name within the class (and birth date when the list gives one)
        for list_name, rows in own_rankings(draft_year).items():
            ranks[list_name], missing = {}, []
            for r in rows:
                found = [p for p in in_class.get(match_key(r["name"]), []) if not r["born"] or players[p]["birthDate"] == r["born"]]
                if len(found) == 1:
                    pid = found[0]
                else:   # not in the tables we read (or two of that name): listed as the ranking has him
                    pid = f"{name_key(r['name']).replace(' ', '-')}-{r['born'] or 'ranked'}"
                    missing.append(r["name"])
                    if pid not in players:
                        players[pid] = {"id": pid, "name": r["name"], "birthDate": r["born"], "position": None, "team": "",
                                        "league": "", "nation": "", "draft": None, "class": draft_year, "stats": []}
                        ids.append(pid)
                ranks[list_name][pid] = r["rank"]
            log.info("%d %s: %d ranked, %d not matched to a table%s", draft_year, list_name, len(rows), len(missing),
                     f" ({', '.join(missing)})" if missing else "")
        lists[str(draft_year)] = {"label": label, "players": sorted(set(ids)), "rankings": ranks}
        log.info("%d class (%s): %d players, rankings: %s", draft_year, label, len(set(ids)), list(ranks) or "none yet")
    restore_cards(players, lists)
    merge_careers(players, kept_careers(players)[1])
    combine(players)
    ep_league_nations(players, y, nations)
    NATIONS.write_text(json.dumps(dict(sorted(nations.items())), ensure_ascii=False), encoding="utf-8")
    GAMES.write_text(json.dumps(dict(sorted(new_games.items())), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    out = {"generated": (today or dt.date.today()).isoformat(), "season": y, "classes": lists, "players": players}
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    careers() if sys.argv[1:] == ["careers"] else build()
