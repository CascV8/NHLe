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
