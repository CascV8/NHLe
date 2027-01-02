"""web/prospects.py's matching rules.  Needs pandas and puckscrape; skipped without them.  Run: python -m unittest"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "web"))
try:
    import pandas as pd
    import prospects
except ImportError:   # the CI test job has neither
    prospects = None


@unittest.skipIf(prospects is None, "needs pandas and puckscrape")
class TestSamePerson(unittest.TestCase):
    def test_spellings_of_one_player(self):
        for a, b in [("Timo Kazda", "Timothy Kazda"), ("A.J. Gladman", "AJ Gladman"), ("Alex Campeau", "Alexandre Campeau"),
                     ("Nate Kydd", "Nathan Kydd"), ("Kosta Housseas", "Konstantinos Housseas"), ("Xavier Rowe", "Xavvier Rowe"),
                     ("Zachary Wang", "Zackary Wang"), ("Noah Gaudet-Barton", "Noah Barton"), ("Ben Geiger", "Benjamin Geiger"),
                     ("Mateo Lobas Worger", "Mateo Lobos-Worger"), ("John McLaughlin", "Johnny McLaughlin"),
                     ("Artem Katsuro", "Artyom Katsuro"), ("Evgeny Yakunin", "Yevgeni Yakunin"),
                     ("Andrei Pustovoy", "Andrei Pustovoi"), ("Neuenschwander Jonah", "Jonah Neuenschwander"),
                     ("Jake Smith", "Jacob Smith")]:
            with self.subTest(a=a, b=b):
                self.assertTrue(prospects.same_person(a, b))

    def test_twins_stay_two_players(self):
        for a, b in [("Oliver Antell", "Theo Antell"), ("Samuel Skrtic", "Simon Skrtic"), ("Hannu Packalen", "Henri Packalen"),
                     ("Becker Wenkus", "Miller Wenkus"), ("Braden Guolla", "Brady Guolla"), ("Grady Dale", "Graiden Dale"),
                     ("Andrei I. Volkov", "Sergei I. Volkov"), ("Daniil Miftakhov", "Nikita Miftakhov")]:
            with self.subTest(a=a, b=b):
                self.assertFalse(prospects.same_person(a, b))

    def test_person_keys_merge_and_keep_the_old_id(self):
        t = pd.DataFrame([
            {"name": "Timothy Kazda", "born": "2008-10-04", "season": 2025, "type": "reg", "gp": 59},
            {"name": "Timo Kazda", "born": "2008-10-04", "season": 2026, "type": "reg", "gp": 12},
            {"name": "Theo Antell", "born": "2009-01-01", "season": 2026, "type": "reg", "gp": 5},
            {"name": "Oliver Antell", "born": "2009-01-01", "season": 2026, "type": "reg", "gp": 6}])
        t["key"] = t.name.map(prospects.name_key)
        keys = prospects.person_keys(t)
        self.assertEqual(keys[0], keys[1])
        self.assertEqual(keys[1], prospects.name_key("Timo Kazda"))   # the name he plays under this season
        self.assertNotEqual(keys[2], keys[3])
        old = {"kazda-timothy-2008-10-04"}
        self.assertEqual(prospects.person_keys(t, old)[1], prospects.name_key("Timothy Kazda"))   # his card's id stays

    def test_match_key_ignores_a_middle_initial(self):
        self.assertEqual(prospects.match_key("Sergei A. Skvortsov"), prospects.match_key("Sergei Skvortsov"))
        self.assertEqual(prospects.match_key("A.J. Gladman"), prospects.match_key("AJ Gladman"))   # leading initials stay
        self.assertNotEqual(prospects.match_key("A.J. Gladman"), prospects.match_key("Gladman"))

    def test_ep_pool_falls_back_to_the_kept_one(self):
        import json, tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            kept = Path(tmp) / "pool.json"
            kept.write_text(json.dumps({"draft_year": 2027, "read": "2026-11-05", "players": [
                {"draft_year": 2027, "player": "Nazar Privalov", "player_id": 993675, "position": "RW/C",
                 "dob": "2009-05-25", "nation": "Russia", "team": "CSKA Moskva", "league": "KHL"}]}), encoding="utf-8")
            with mock.patch.object(prospects, "EP_POOL", kept), \
                 mock.patch.object(prospects.ps.eliteprospects, "draft_rankings", return_value=pd.DataFrame()):
                df = prospects.ep_pool(2027)
                self.assertEqual(df.born.tolist(), ["2009-05-25"])
                self.assertTrue(prospects.EP_BLOCKED)
                self.assertTrue(prospects.ep_pool(2028).empty)   # a kept pool for another draft isn't used
        prospects.EP_BLOCKED = False

    def test_a_refusal_uses_the_last_rows_read(self):
        # Finland's site answers GitHub's runners only now and then: a refusal must not empty the cards
        import json
        import tempfile
        from unittest import mock
        leagues = pd.DataFrame([{"code": "u20-sm-sarja", "country": "Finland", "level": "junior"}])
        table = pd.DataFrame([{"player": "Aatu Testi", "player_id": 1, "team": "Ilves", "birth_date": "2009-01-02", "position": "C",
                               "gp": 20, "g": 5, "a": 6, "pts": 11}])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(prospects, "KEPT", Path(d) / "k.json"), \
                mock.patch.object(prospects, "REFUSED", Path(d) / "r.json"), \
                mock.patch.object(prospects.ps.leagues, "leagues", return_value=leagues), \
                mock.patch.object(prospects.ps.leagues, "skaters", return_value=table) as site:
            first = prospects.tables([2026], current=2026)
            site.side_effect = RuntimeError("403 error")
            again = prospects.tables([2026], current=2026)
            self.assertEqual(json.loads(first.to_json(orient="records")), json.loads(again.to_json(orient="records")))
            self.assertEqual(again.pts.tolist(), [11, 11])   # regular season and playoffs

    def test_an_elite_prospects_row_gets_its_birth_date_by_id(self):
        pool = pd.DataFrame([{"key": "jonah neuenschwander", "player_id": 709625, "born": "2009-03-10", "team": "EHC Biel-Bienne"}])
        t = pd.DataFrame([{"key": "jonah neuenschwander", "born": None, "team": "EHC Biel-Bienne", "season": y, "ep": e}
                          for y, e in ((2025, 709625), (2026, 709625), (2026, 1000786))])
        self.assertEqual([b if isinstance(b, str) else None for b in prospects.seed_births(t, pool.iloc[:1], 2030).born],
                         ["2009-03-10", "2009-03-10", None])

    def test_tournament_rows_find_the_right_player(self):
        def row(name, code, nation="", born=None, season=2025):
            return {"name": name, "code": code, "nation": nation, "born": born, "season": season}
        t = pd.DataFrame([
            row("Timo Kazda", "ushl", "Slovakia", "2008-10-04"), row("Timothy Kazda", "iihf-wm18", "Slovakia"),
            row("Erik Berg", "u20-nationell", "SWE", "2008-02-01"), row("Erik Berg", "iihf-wm18", "Sweden"),
            row("Adam Novak", "ohl", "Canada", "2008-03-01"), row("Adam Novak", "iihf-wm18", "Czechia"),         # another country
            row("Jack Smith", "ohl", "Canada", "2009-01-01"), row("Jack Smith", "whl", "Canada", "2008-05-05"),
            row("Jack Smith", "iihf-wm18", "Canada"),                                                            # two of them
            row("Ben Old", "ohl", "Canada", "2006-01-01"), row("Ben Old", "iihf-wm18", "Canada"),                # too old for it
            row("Ben Old", "iihf-wm20", "Canada")])
        got = prospects.seed_tournaments(t)
        got = [b if isinstance(b, str) else None for b, c in zip(got.born, got.code) if c in prospects.TOURNAMENTS]
        self.assertEqual(got, ["2008-10-04", "2008-02-01", None, None, None, "2006-01-01"])

    def test_tournaments_are_not_asked_of_ep_on_github(self):
        from unittest import mock
        with mock.patch.dict("os.environ", {"GITHUB_ACTIONS": "true"}), \
                mock.patch.object(prospects.ps.eliteprospects, "skaters") as ep:
            self.assertIsNone(prospects.ep_table("iihf-wm20", 2025, "regular"))
            ep.assert_not_called()

    def test_ep_career_lines_fill_gaps_and_newer_games(self):
        line = lambda lg, gp, pts, season=2026: {"season": season, "type": "reg", "league": lg, "team": "", "gp": gp, "g": 0, "a": pts, "pts": pts}
        players = {"a": {"stats": [line("ohl", 30, 20), line("shl", 9, 1)]}}
        prospects.merge_careers(players, {"a": {"ep": 7, "stats": [line("ohl", 28, 18), line("shl", 10, 2), line("wjc-20", 4, 4)]},
                                          "gone": {"ep": 8, "stats": []}})
        self.assertEqual({s["league"]: (s["gp"], s["pts"]) for s in players["a"]["stats"]},
                         {"ohl": (30, 20), "shl": (10, 2), "wjc-20": (4, 4)})
        df = pd.DataFrame([{"season": s, "league": lg, "league_name": n, "phase": "regular", "team": "T", "gp": 4, "g": 1, "a": 1, "tp": 2}
                           for s, lg, n in (("2026-2027", "wjc-20", "WJC-20"), ("2026-2027", "usdp", "USDP"), ("2026-2027", "international-jr", "International-Jr"),
                                            ("2019-2020", "wjc-20", "WJC-20"))])
        got = prospects.career_lines(df, {"wjc-20": "wjc-20", "usdp": "ntdp"}, {2025, 2026})
        self.assertEqual([(s["league"], s["season"], s["pts"]) for s in got], [("wjc-20", 2026, 2)])

    def test_games_short_of_elite_prospects_are_found(self):
        def card(name, *lines, nation="Canada"):
            return {"name": name, "nation": nation, "stats": [{"season": 2026, "type": "reg", "league": lg, "team": tm, "gp": gp} for lg, tm, gp in lines]}
        players = {"short": card("Al One", ("ohl", "Erie", 20), nation=""), "level": card("Bo Two", ("ohl", "Erie", 20)),
                   "called-up": card("Cy Three", ("gohl", "Komoka", 9)), "twin": card("Ed Four", ("ohl", "Erie", 5)),
                   "namesake": card("Flo Five", ("ohl", "Erie", 5))}
        row = lambda e, name, team, gp: {"player_id": e, "player": name, "team": team, "gp": gp, "nation": "USA"}
        df = pd.DataFrame([row(1, "Al One", "Erie Otters", 21), row(2, "Bo Two", "Erie Otters", 20), row(3, "Cy Three", "Erie Otters", 1),
                           row(4, "Ed Four", "Erie Otters", 6), row(5, "Ed Four", "Sarnia Sting", 30), row(6, "Flo Five", "Erie Otters", 9),
                           row(7, "Gus Six", "Erie Otters", None)])
        kept = {"called-up": {"ep": 3}, "namesake": {"not": [6]}}
        self.assertEqual(prospects.ep_gaps(players, kept, "ohl", 2026, "reg", df), {"short", "called-up", "twin"})
        self.assertEqual({pid: c.get("ep") for pid, c in kept.items()}, {"short": 1, "level": 2, "called-up": 3, "twin": 4, "namesake": None})
        self.assertEqual(players["short"]["nation"], "USA")

    def test_missing_prospects_get_cards(self):
        row = lambda e, name, pos="C": {"player_id": e, "player": name, "position": pos, "nation": "Czechia", "team": "Plzen", "gp": 9, "tp": 4, "link": f"/player/{e}/x"}
        table = pd.DataFrame([row(900001, "New Guy"), row(900002, "Old Guy"), row(900003, "Alexander Known"), row(900004, "Goalie Guy", "G"), row(15130, "Roman Veteran")])
        born = {900001: "2009-01-02", 900002: "2005-01-02", 900003: "2009-03-03"}
        asked = []
        def careers(links):
            asked.extend(int(l.split("/")[2]) for l in links)
            return pd.DataFrame([{"player_id": e, "dob": born[e], "season": "2026-2027", "phase": "regular", "league": "czechia", "league_name": "Czechia",
                                  "team": "Plzen", "gp": 9, "g": 1, "a": 3, "tp": 4} for e in asked])
        old = prospects.ps.eliteprospects.careers, prospects.ps.eliteprospects.skaters
        prospects.ps.eliteprospects.careers, prospects.ps.eliteprospects.skaters = careers, lambda *a, **k: pd.DataFrame()
        try:
            players = {"known-alex-2009-03-03": {"name": "Alex Known", "birthDate": "2009-03-03", "stats": []}}
            lists, kept, births = {"2027": {"players": ["known-alex-2009-03-03"]}}, {}, {}
            prospects.find_missing(players, lists, kept, births, [("czechia", 2026, "reg", table)], 2026)
        finally:
            prospects.ps.eliteprospects.careers, prospects.ps.eliteprospects.skaters = old
        self.assertEqual(asked, [900001, 900002, 900003])   # not the goalie, nor the veteran
        self.assertEqual(lists["2027"]["players"], ["guy-new-2009-01-02", "known-alex-2009-03-03"])
        self.assertEqual((players["guy-new-2009-01-02"]["league"], kept["guy-new-2009-01-02"]["stats"][0]["pts"]), ("czechia", 4))
        self.assertEqual(kept["known-alex-2009-03-03"]["ep"], 900003)
        self.assertEqual(len(births), 3)

    def test_heights(self):
        for raw, inches in (("6.03", 75), ("5.10", 70), ("6'1", 73), ("6'0.2", 72.2), ("5'10\"", 70), ("186", 73.2), (185.42, 73), (73, 73), ("6'11", 83)):
            self.assertEqual(prospects.height_of(raw), inches, raw)
        for raw in ("", None, "nan", float("nan"), "0", "N/A", "6'40", 12):
            self.assertIsNone(prospects.height_of(raw), raw)
        players = {"a": {"stats": []}, "b": {"stats": [], "height": 72.0}}
        prospects.merge_careers(players, {"a": {"ep": 1, "height": 75.0}, "b": {"ep": 2, "height": 75.0}})
        self.assertEqual((players["a"]["height"], players["b"]["height"]), (75.0, 72.0))   # a listing already there stays

    def test_same_team(self):
        self.assertTrue(prospects.same_team("HC Kometa Brno U20", "HC KOMETA BRNO"))
        self.assertTrue(prospects.same_team("CSKA Moskva", "CSKA"))
        self.assertTrue(prospects.same_team("EHC Biel-Bienne", "EHC Biel-Bienne Spirit"))
        self.assertFalse(prospects.same_team("Guelph Storm", "Chicago Steel"))

    def test_ep_pool_updates_a_stale_team_and_fills_the_country(self):
        players = {"kazda-timothy-2008-10-04": {
            "id": "kazda-timothy-2008-10-04", "name": "Timothy Kazda", "birthDate": "2008-10-04", "team": "Chicago Steel",
            "league": "ushl", "nation": "", "class": 2027,
            "stats": [{"season": 2025, "type": "reg", "league": "ushl", "team": "Chicago Steel", "gp": 59, "g": 1, "a": 1, "pts": 2}]}}
        ids = list(players)
        pool = pd.DataFrame([{"player": "Timothy Kazda", "player_id": 1, "position": "C", "nation": "Slovakia",
                              "team": "Guelph Storm", "league": "OHL", "born": "2008-10-04"},
                             {"player": "Petr Tomek", "player_id": 2, "position": "D", "nation": "Czechia",
                              "team": "Energie Karlovy Vary", "league": "Czechia", "born": "2008-10-23"}])
        pool["key"] = pool.player.map(prospects.name_key)
        prospects.apply_ep_pool(players, ids, pool, 2027, 2026)
        p = players["kazda-timothy-2008-10-04"]
        self.assertEqual((p["team"], p["league"], p["nation"]), ("Guelph Storm", "ohl", "Slovakia"))
        self.assertIn("petr-tomek-2008-10-23", players)
        self.assertEqual(players["petr-tomek-2008-10-23"]["league"], "czechia")


if __name__ == "__main__":
    unittest.main()
