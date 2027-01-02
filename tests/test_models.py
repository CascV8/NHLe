"""Sanity checks for every NHLe model script.  Run: python -m unittest"""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATHS = sorted(ROOT.glob("Forwards/*.py")) + sorted(ROOT.glob("Defense/*.py"))


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MODELS = {p.relative_to(ROOT).as_posix(): load(p) for p in MODEL_PATHS}


class TestModels(unittest.TestCase):
    def test_found_models(self):
        self.assertEqual(len(MODELS), 14)

    def test_probabilities_valid_and_monotonic(self):
        for name, m in MODELS.items():
            with self.subTest(model=name):
                prev_n = prev_s = 0.0
                for pts84 in range(0, 151):
                    pn, ps = m.p_nhler(pts84), m.p_star(pts84)
                    self.assertTrue(0.0 <= ps <= pn <= 1.0, (pts84, pn, ps))
                    self.assertGreaterEqual(pn, prev_n)
                    self.assertGreaterEqual(ps, prev_s)
                    prev_n, prev_s = pn, ps

    def test_league_factors_consistent(self):
        # Every copy of the table must agree on shared keys, so a typo in one
        # model can't silently change a factor or a league name.
        first_seen = {}
        for name, m in MODELS.items():
            for key, factor in m.LEAGUE_FACTORS.items():
                with self.subTest(model=name, league=key):
                    self.assertEqual(first_seen.setdefault(key, factor), factor)
                    self.assertTrue(0 < factor <= 1)
        common = set.intersection(*(set(m.LEAGUE_FACTORS) for m in MODELS.values()))
        self.assertTrue({"nhl", "ahl", "ohl", "shl", "khl", "ncaa"} <= common)

    def test_parse_league_rejects_bad_custom_factor(self):
        for name, m in MODELS.items():
            with self.subTest(model=name):
                self.assertEqual(m.parse_league(" OHL "), ("ohl", m.LEAGUE_FACTORS["ohl"]))
                self.assertEqual(m.parse_league("0.25"), ("0.25", 0.25))
                for bad in ("nan", "inf", "-0.3", "0", "1.5", "notaleague"):
                    with self.assertRaises(ValueError):
                        m.parse_league(bad)

    def test_parse_num_rejects_non_finite_and_negative(self):
        for name, m in MODELS.items():
            with self.subTest(model=name):
                self.assertEqual(m.parse_num("12.5"), 12.5)
                for bad in ("nan", "inf", "-inf", "-1", "abc"):
                    with self.assertRaises(ValueError):
                        m.parse_num(bad)

    def test_wjc_terms(self):
        for name, m in MODELS.items():
            with self.subTest(model=name):
                self.assertEqual(set(m.NHLER_WJC), set(m.TOURNAMENTS))
                self.assertEqual(set(m.STAR_WJC), set(m.TOURNAMENTS))
                self.assertTrue(set(m.TOURNAMENTS) <= set(m.LEAGUE_FACTORS))
                for t in m.TOURNAMENTS:
                    for pts84 in (0, 20, 60):
                        for wjc84 in (0, 15, 40, 90):
                            pn, ps = m.p_nhler(pts84, {t: wjc84}), m.p_star(pts84, {t: wjc84})
                            self.assertTrue(0.0 <= ps <= pn <= 1.0)
                # A tournament the model doesn't use is ignored, and so is no tournament at all
                self.assertEqual(m.p_nhler(30, {"not-a-tournament": 50}), m.p_nhler(30))
                self.assertEqual(m.p_nhler(30, {}), m.p_nhler(30))

    def test_wjc20_points_never_hurt(self):
        # The points once had an age slope, which made a 17-year-old's WJC-20 points lower his odds
        for name, m in MODELS.items():
            if "wjc-20" not in m.TOURNAMENTS:
                continue
            for age in (16.3, 17, 18, 19, 20):
                for f in (m.p_nhler, m.p_star):
                    with self.subTest(model=name, age=age, f=f.__name__):
                        p = [f(20, {"wjc-20": x}, age) for x in range(0, 100, 5)]
                        self.assertEqual(p, sorted(p))

    def test_height(self):
        for name, m in MODELS.items():
            with self.subTest(model=name):
                short, tall = m.HEIGHT_CENTER - 3, m.HEIGHT_CENTER + 3
                self.assertGreater(m.p_nhler(12, height=tall), m.p_nhler(12, height=short))
                self.assertEqual(m.p_nhler(12), m.p_nhler(12, height=m.HEIGHT_CENTER))     # no height: the average
                self.assertEqual(m.p_nhler(12, height=90), m.p_nhler(12, height=m.HEIGHT_CENTER + m.HEIGHT_MAX))
                self.assertEqual(m.STAR_HEIGHT, 0)
                for raw in ("6'1", "6-1", "73", "185.42 cm"):
                    self.assertAlmostEqual(m.parse_height(raw), 73, places=3)

    def test_combine_heights(self):
        sys.path.insert(0, str(ROOT / "training"))
        import heights
        rows = [{"event": "Bench_Press", "value": 9.4, "playerId": 1}, {"event": "Height", "value": 73.25, "playerId": 2, "firstName": "A", "lastName": "B", "draftYear": 2027}]
        self.assertEqual(heights.combine_heights(rows), [{"playerId": 2, "name": "A B", "draftYear": 2027, "height": 73.25}])

    def test_birthday(self):
        for name, m in MODELS.items():
            with self.subTest(model=name):
                self.assertAlmostEqual(m.class_age("2009-09-15"), -0.5, delta=0.01)   # the youngest of the 2027 class
                self.assertAlmostEqual(m.class_age("2008-09-16"), 0.5, delta=0.01)    # the oldest
                young, old = [(m.p_nhler(12, class_age=a), m.p_star(12, class_age=a)) for a in (-0.5, 0.5)]
                if "fwd" in m.__file__:
                    self.assertTrue(young[0] > old[0] and young[1] > old[1])
                else:
                    self.assertEqual(young, old)   # the defense models don't use it

    def test_tournaments_not_a_league_choice(self):
        for name, m in MODELS.items():
            for t in m.TOURNAMENTS:
                with self.subTest(model=name, tournament=t), self.assertRaises(ValueError):
                    m.parse_league(t)


class TestCli(unittest.TestCase):
    def run_cli(self, path, *args):
        # stdout is a pipe here, which is exactly the case that used to crash
        # on Windows when printing the ★/█ bar
        return subprocess.run([sys.executable, str(path), *args],
                              capture_output=True, timeout=30)

    def test_pts84_flag(self):
        for path in MODEL_PATHS:
            with self.subTest(model=path.name):
                res = self.run_cli(path, "--pts84", "40")
                self.assertEqual(res.returncode, 0, res.stderr.decode(errors="replace"))
                self.assertIn("NHL player (200 GP+)", res.stdout.decode("utf-8"))

    def test_pts84_flag_rejects_bad_value(self):
        for path in MODEL_PATHS:
            for bad in ("nan", "-10000"):
                with self.subTest(model=path.name, value=bad):
                    res = self.run_cli(path, "--pts84", bad)
                    self.assertNotEqual(res.returncode, 0)
                    self.assertNotIn(b"Traceback", res.stderr)


if __name__ == "__main__":
    unittest.main()
