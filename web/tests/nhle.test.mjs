// The website's JS against the Python scripts, and the API proxy's normalizers.
// Run from the repo root: node --test web/tests/   (needs Python on the PATH)
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { test } from "node:test";

import { buildCard, classAge, countryCode, firstEligibleDraft, leagueKey, positionGroup, probabilities } from "../nhle.js";
import { epPlayer, hockeytechSeason, nameKey, nhlPlayer, onRequestGet, startYear, untilNextMonth } from "../functions/api/[[path]].js";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
function python(code) {
  for (const exe of [process.env.PYTHON, "python3", "python"].filter(Boolean)) {
    const r = spawnSync(exe, ["-c", code], { cwd: ROOT, encoding: "utf-8" });
    if (r.status === 0) return JSON.parse(r.stdout);
    if (r.error?.code !== "ENOENT" && r.stderr && !/not found|was not found/i.test(r.stderr)) throw new Error(r.stderr);
  }
  throw new Error("Python not found");
}
const SPEC = python("import json,sys; sys.path.insert(0,'web'); import build; print(json.dumps(build.model_spec()))");
const close = (a, b, tol = 1e-12) => assert.ok(Math.abs(a - b) < tol, `${a} != ${b}`);
const landing = JSON.parse(readFileSync(new URL("./fixtures/nhl_landing_bedard.json", import.meta.url), "utf-8"));

test("probabilities match every script's p_nhler and p_star", () => {
  const ref = python(`
import json, importlib.util, sys
sys.path.insert(0, 'web'); import build
out = {}
for g, models in build.model_spec()['models'].items():
    for rel, m in models.items():
        spec = importlib.util.spec_from_file_location('m', m['script']); mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out[g + rel] = [[mod.p_nhler(x), mod.p_star(x)] for x in (0, 5, 12.5, 30, 60, 90)]
        wjc = {t: 25.0 + 10 * i for i, t in enumerate(mod.TOURNAMENTS)}
        out[g + rel].append([mod.p_nhler(30, wjc), mod.p_star(30, wjc), wjc])
        out[g + rel].append([mod.p_nhler(30, wjc, 17.5), mod.p_star(30, wjc, 17.5), wjc])
        old = mod.class_age('1996-10-28')
        out[g + rel].append([mod.p_nhler(30, {}, None, old), mod.p_star(30, {}, None, old), old])
        out[g + rel].append([mod.p_nhler(30, {}, None, 0, 75), mod.p_star(30, {}, None, 0, 75)])
print(json.dumps(out))`);
  for (const [k, rows] of Object.entries(ref)) {
    const group = k[0], rel = +k.slice(1);
    [0, 5, 12.5, 30, 60, 90].forEach((x, i) => {
      const p = probabilities(SPEC, group, rel, x);
      close(p.nhler, rows[i][0]); close(p.star, rows[i][1]);
    });
    const [nhler, star, wjc] = rows[6];
    const p = probabilities(SPEC, group, rel, 30, wjc);
    close(p.nhler, nhler); close(p.star, star);
    const p17 = probabilities(SPEC, group, rel, 30, wjc, 17.5);   // a 17-year-old at the WJC-20
    close(p17.nhler, rows[7][0]); close(p17.star, rows[7][1]);
    close(classAge("1996-10-28"), rows[8][2]);
    const older = probabilities(SPEC, group, rel, 30, {}, null, classAge("1996-10-28"));
    close(older.nhler, rows[8][0]); close(older.star, rows[8][1]);
    const tall = probabilities(SPEC, group, rel, 30, {}, null, 0, 75);
    close(tall.nhler, rows[9][0]); close(tall.star, rows[9][1]);
  }
});

test("Bedard's card pools leagues, playoffs and the right World Juniors", () => {
  const player = nhlPlayer(landing);
  assert.equal(player.name, "Connor Bedard");
  assert.deepEqual(player.draft, { year: 2023, round: 1, overall: 1, team: "CHI" });
  const card = buildCard(SPEC, player, 2026);
  assert.equal(card.group, "F");
  assert.deepEqual(card.seasons.map(s => s.year), [2021, 2022, 2023, 2024, 2025, 2026, 2027]);
  const [d1, dy, dp1, dp2, dp3, dp4, dp5] = card.seasons;
  const f = SPEC.factors;
  const era = y => SPEC.era[String(y)] ?? 1;   // points restated in 2025-26 scoring, by season start year
  // D-1 (2021-22): WHL in pts/84; the WJC-18 and WJC-20 are their own terms, not pooled.
  close(d1.pts84, 100 * f.whl / 62 * 84 * era(2021));
  close(d1.wjc["wjc-18"], 7 * f["wjc-18"] / 4 * 84 * era(2021));
  close(d1.wjc["wjc-20"], 8 * f["wjc-20"] / 7 * 84 * era(2021));
  close(d1.wjcAge, (Date.UTC(2022, 0, 1) - Date.parse("2005-07-17")) / (365.25 * 86400e3));   // 16 at that WJC-20
  close(d1.nhler, probabilities(SPEC, "F", -1, d1.pts84, d1.wjc, d1.wjcAge, classAge(player.birthDate)).nhler);
  // Draft year: WHL regular season + playoffs, plus the WJC-20 term.
  const w = SPEC.po_weight.F;   // a playoff game counts as w regular-season games (forwards)
  close(dy.pts84, (143 + 20 * w) * f.whl / (57 + 7 * w) * 84 * era(2022));
  assert.deepEqual(Object.keys(dy.wjc), ["wjc-20"]);
  close(dy.nhler, probabilities(SPEC, "F", 0, dy.pts84, dy.wjc, dy.wjcAge, classAge(player.birthDate)).nhler);
  assert.ok(dy.nhler > probabilities(SPEC, "F", 0, dy.pts84, {}, null, classAge(player.birthDate)).nhler);   // 23 points in 7 games helps
  // D+1 is NHL only (the WC and "International" are events without a factor).
  close(dp1.pts84, 61 / 68 * 84 * era(2023));
  // 150 NHL games through D+2, 219 through D+3: NHLer becomes a known outcome from D+3.
  assert.ok(!dp2.known && dp2.nhler < 1);
  assert.ok(dp3.known); assert.equal(dp3.nhler, 1);
  // The season under way: 3 NHL games is too few to rate, so the card's headline is D+3.
  assert.ok(dp4.inProgress && dp4.played && dp4.unrated);
  assert.ok(dp5.future && !dp5.played);
  assert.equal(card.latest, dp3);
});

test("the World Juniors show on the NHLe line as pts/84 worth the same NHLer odds", () => {
  const card = buildCard(SPEC, nhlPlayer(landing), 2026);
  const dy = card.seasons[1], m = SPEC.models.F["0"];
  close(dy.adjPts84, dy.pts84 + dy.wjcPts84);
  // Without the cap (which holds rates past the top 0.5% of the sample), the adjusted rate alone, with no
  // WJC, gives the season's NHLer odds
  const noCap = structuredClone(SPEC);
  for (const g of Object.values(noCap.models)) for (const mm of Object.values(g)) mm.x_cap = null;
  const uncapped = buildCard(noCap, nhlPlayer(landing), 2026).seasons[1];
  close(probabilities(noCap, "F", 0, uncapped.adjPts84, {}, null, classAge("2005-07-17")).nhler, uncapped.nhler, 1e-9);
  // and the cap only ever lowers a season's odds
  assert.ok(dy.nhler <= uncapped.nhler + 1e-12);
  assert.equal(card.seasons[5].adjPts84, undefined);   // no WJC, nothing to add
  assert.ok(m.nhler[1] > 0);
});

test("an overage pick's seasons count from his first eligible draft, not the year he was picked", () => {
  const card = buildCard(SPEC, { name: "O", position: "C", birthDate: "1996-02-01",
    draft: { year: 2017, round: 6, overall: 184, team: "FLA" }, stats: [
      { season: 2015, type: "reg", league: "Liiga", team: "T", gp: 50, g: 10, a: 18, pts: 28 }] }, 2026);
  assert.equal(card.draftYear, 2014);           // 18 by Sept 15, 2014; picked in 2017 at 21
  assert.equal(card.seasons.find(s => s.year === 2015).label, "D+2");
  assert.equal(card.drafted, true);
});

test("a season mostly in unrated leagues is rated on its rated games, flagged partial", () => {
  const card = buildCard(SPEC, { name: "X", position: "C", birthDate: "2009-03-01", draft: null, stats: [
    { season: 2025, type: "reg", league: "OHL", team: "T", gp: 20, g: 5, a: 5, pts: 10 },
    { season: 2025, type: "reg", league: "U18 AAA", team: "T", gp: 30, g: 30, a: 30, pts: 60 },
    { season: 2025, type: "reg", league: "Hlinka Gretzky Cup", team: "C", gp: 5, g: 3, a: 3, pts: 6 }] }, 2026);
  assert.equal(card.draftYear, 2027);
  const d1 = card.seasons[0];
  assert.equal(d1.year, 2025);
  close(d1.pts84, 10 * SPEC.factors.ohl / 20 * 84 * SPEC.era["2025"]);
  assert.equal(d1.unrated, undefined);
  assert.equal(d1.partial, "rated on 20 of 50 games: the rest in leagues without a factor");   // the event doesn't count
  assert.ok(d1.nhler > 0 && d1.star <= d1.nhler);
});

test("league names from the NHL and Elite Prospects map to model keys", () => {
  for (const [name, key] of [["WHL", "whl"], ["HockeyAllsvenskan", "allsvenskan"], ["J20 Nationell", "u20-nationell"],
    ["j20-nationell", "u20-nationell"], ["U20 SM-liiga", "u20-sm-sarja"], ["Czechia U20", "czechia-u20"], ["Big Ten", "ncaa"],
    ["WJC-20", "wjc-20"], ["Liiga", "liiga"], ["NHL", "nhl"], ["shl", "shl"]])
    assert.equal(leagueKey(SPEC, name), key, name);
  for (const name of ["WJC-20 D1A", "16U AAA", "", null]) assert.equal(leagueKey(SPEC, name), null, name);
});

test("positions and draft eligibility", () => {
  assert.equal(positionGroup("C"), "F"); assert.equal(positionGroup("LW/RW"), "F");
  assert.equal(positionGroup("D"), "D"); assert.equal(positionGroup("G"), null);
  assert.equal(firstEligibleDraft("2005-07-17"), 2023);   // Bedard
  assert.equal(firstEligibleDraft("2007-09-15"), 2025);   // 18 on the cut-off
  assert.equal(firstEligibleDraft("2007-09-16"), 2026);
});

test("Elite Prospects rows normalize to the same shape", () => {
  const p = epPlayer({ id: 1, name: "A B", dateOfBirth: "2008-01-02", position: "C", nationality: { name: "Sweden" } },
    [{ season: { slug: "2025-2026" }, league: { slug: "j20-nationell" }, teamName: "Frölunda HC J20",
       regularStats: { GP: 40, G: 20, A: 25, PTS: 45 }, postseasonStats: { GP: 4, G: 1, A: 2, PTS: 3 } },
     { season: { slug: "2025-2026" }, league: { slug: "shl" }, teamName: "Frölunda HC", regularStats: { GP: 0 } }],
    [{ year: 2026, round: 1, overall: 5, team: { name: "Team" }, draftType: { slug: "nhl-entry-draft" } }]);
  assert.equal(p.stats.length, 2);   // a season with no games is dropped
  assert.deepEqual(p.stats[1], { season: 2025, league: "j20-nationell", team: "Frölunda HC J20", type: "po", gp: 4, g: 1, a: 2, pts: 3 });
  assert.equal(p.draft.overall, 5);
  assert.equal(startYear(20222023), 2022); assert.equal(startYear("2022-23"), 2022); assert.equal(startYear({ startYear: 2019 }), 2019);
});

test("league photos: names match across sites, seasons by HockeyTech's naming", () => {
  assert.equal(nameKey("Massé, Maxim"), "maxim masse");        // the QMJHL writes Last, First
  assert.equal(nameKey("Juraj Slafkovský"), "juraj slafkovsky");
  assert.equal(nameKey("Ryan O'Reilly"), "ryan oreilly");
  const seasons = [{ season_id: "1", season_name: "2025-26 Pre-Season" }, { season_id: "2", season_name: "2025 - 26 Regular Season" },
    { season_id: "3", season_name: "2026 Playoffs" }, { season_id: "4", season_name: "2024-25 | Regular Season" }];
  assert.equal(hockeytechSeason(seasons, 2025), "2");
  assert.equal(hockeytechSeason(seasons, 2024), "4");
  assert.equal(hockeytechSeason(seasons, 2023), null);
  assert.equal(nhlPlayer({ ...landing, headshot: "https://assets.nhle.com/mugs/nhl/default-skater.png" }).headshot, null);
});

test("league photos are cached until the month changes", () => {
  assert.equal(untilNextMonth(new Date("2026-10-22T16:00:00Z")), (10 * 24 - 16) * 3600);   // to Nov 1, 00:00 UTC
  assert.equal(untilNextMonth(new Date("2026-12-31T23:00:00Z")), 3600);                   // across the new year
  assert.equal(untilNextMonth(new Date("2026-02-28T23:59:30Z")), 60);                     // never under a minute
});

test("duplicate NHL stints are dropped", () => {
  const dup = { ...landing, seasonTotals: [...landing.seasonTotals, landing.seasonTotals.at(-1)] };
  assert.equal(nhlPlayer(dup).stats.length, nhlPlayer(landing).stats.length);
});

test("the API rejects bad parameters without calling upstream", async () => {
  const call = async (path, qs, env = {}) => {
    const res = await onRequestGet({ request: new Request(`https://x.dev/api/${path}?${qs}`), env, params: { path: [path] } });
    return [res.status, await res.json()];
  };
  assert.deepEqual(await call("sources", ""), [200, { ep: false }]);
  assert.equal((await call("player", "src=nhl&id=../../etc"))[0], 400);
  assert.equal((await call("draft", "year=20x5"))[0], 400);
  assert.equal((await call("league", "league=ohl&season=2025"))[0], 400);   // needs Elite Prospects
  assert.equal((await call("nope", ""))[0], 404);
  assert.deepEqual(await call("search", "q=a"), [200, []]);
  assert.equal((await call("photo", "name=x&seasons=ohl:2025"))[0], 400);
  assert.equal((await call("photo", "name=Some%20One&born=June&seasons=ohl:2025"))[0], 400);
  assert.equal((await call("photo", "name=Some%20One&nhl=https://evil.example/x.png"))[0], 400);   // only NHL headshot URLs
  for (const u of ["https://evil.example/ohl/240x240/1.jpg", "https://assets.leaguestat.com/ohl/240x240/1.jpg/../../x",
                   "http://assets.leaguestat.com/ohl/240x240/1.jpg", "https://assets.nhle.com/logos/x.svg",
                   "https://liiga-backend-prod.s3.eu-north-1.amazonaws.com/x.png", ""])   // the relay only fetches card photos
    assert.equal((await call("img", `u=${encodeURIComponent(u)}`))[0], 400, u);
  assert.deepEqual(await call("photo", "name=Some%20One&seasons=echl:2025,ohl:20x5"), [200, { url: null }]);   // nothing to look up
});

test("a season under way is the latest once it's rated", () => {
  const stats = n => [{ season: 2025, type: "reg", league: "OHL", team: "A", gp: 60, g: 30, a: 40, pts: 70 },
    { season: 2026, type: "reg", league: "NHL", team: "B", gp: n, g: 0, a: 0, pts: 0 }];
  const card = n => buildCard(SPEC, { name: "Y", position: "D", birthDate: "2007-10-01", draft: null, stats: stats(n) }, 2026);
  assert.equal(card(5).latest.label, "DY");     // under the 10 games a season needs to be rated
  assert.equal(card(14).latest.label, "D+1");
});

test("the era table restates old seasons in 2025-26 scoring and leaves the reference season alone", () => {
  assert.equal(SPEC.era["2025"], 1);
  assert.ok(SPEC.era["2011"] > 1.10 && SPEC.era["2011"] < 1.20);   // 2011-12 scored about 13% less than 2025-26
  assert.ok(SPEC.era["2021"] < 1.0);                                // 2021-22 scored a little more
});

test("a country gets its flag however a league site writes it", () => {
  for (const se of ["SE", "SWE", "Sweden", "sweden"]) assert.equal(countryCode(se), "se");
  const want = { SUI: "ch", CHE: "ch", GER: "de", DEN: "dk", LAT: "lv", SLO: "si", "South Korea": "kr", "Cayman Islands": "ky",
    "Czech Republic": "cz", "United States": "us", Scotland: "gb-sct", nan: "", "N/A": "", "": "" };
  for (const [name, code] of Object.entries(want)) assert.equal(countryCode(name), code, name);
  assert.equal(countryCode("XX"), null);
  const prospects = JSON.parse(readFileSync(new URL("../prospects.json", import.meta.url), "utf-8")).players;
  assert.deepEqual([...new Set(Object.values(prospects).map(p => p.nation))].filter(n => countryCode(n) === null), []);
});
