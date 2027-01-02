// NHLe prospect cards: the browser side of the models. The numbers all come from nhle-model.json,
// which web/build.py writes from the scripts, training/fit.py and training/coefficients.json.
//
// A season is pooled the way training/fit.py pools it for the fit: regular season and playoffs in
// every league with a factor, into pts/84 = sum(points x factor) / sum(games) x 84, a playoff game
// counting as spec.po_weight[group] games. The World Juniors
// that model uses are not pooled: each is its own term, played + per_pts84 x (NHLe pts/84 there), and
// for the WJC-20 both move with the player's age at the tournament.
// A season gets probabilities with 10+ regular-season games in rated leagues. The models were fit only on
// seasons with at least half their league games in leagues with a factor (tournaments and short events aside);
// a season under that is still rated, on its rated games alone, and flagged partial.

export const SEASONS = [-1, 0, 1, 2, 3, 4, 5];
export const label = rel => rel === 0 ? "DY" : rel < 0 ? `D${rel}` : `D+${rel}`;
const sigmoid = x => 1 / (1 + Math.exp(-x));

/** The model's league key for an NHL API name or Elite Prospects slug, or null without a factor. */
export function leagueKey(spec, name) {
  const raw = String(name || "").trim().toLowerCase();
  const key = spec.aliases[raw] ?? spec.aliases[raw.replace(/\s+/g, "-")];
  return key && key in spec.factors ? key : null;
}
const isEvent = (spec, name) => {
  const raw = String(name || "").trim().toLowerCase();
  return spec.events.includes(raw) || spec.events.includes(raw.replace(/\s+/g, "-"));
};

/**
 * The World Juniors log-odds for one outcome. ``wjc`` maps a tournament to its NHLe pts/84; for the
 * WJC-20 both terms also move by ``ageTerms`` per year of ``age`` (at the tournament) from ``center``.
 */
export function wjcLogOdds(terms, ageTerms, wjc, age, center) {
  return Object.entries(wjc || {}).reduce((t, [k, x]) => {
    if (!terms[k]) return t;
    const [pa, wa] = ageTerms?.[k] ?? [0, 0], a = age - center;
    return t + terms[k][0] + pa * a + (terms[k][1] + wa * a) * x;
  }, 0);
}

/** P(NHLer) and P(star). ``age`` is at the WJC-20 (default: the model's typical age there). */
/** The curve a model's coefficient multiplies, and its inverse. */
export const shape = (x, kind) => kind === "log" ? Math.log1p(Math.max(x, 0)) : kind === "sqrt" ? Math.sqrt(Math.max(x, 0)) : x;
const unshape = (v, kind) => kind === "log" ? Math.expm1(v) : kind === "sqrt" ? Math.max(v, 0) ** 2 : v;

export function probabilities(spec, group, rel, pts84, wjc = {}, age = null, classAge = 0, height = null) {
  const m = spec.models[group][String(rel)];
  const a = age ?? m.wjc_age_typical ?? spec.wjc_age_center;
  const x = m.x_cap != null ? Math.min(pts84, m.x_cap) : pts84;   // no extrapolating past the training data
  const lo = k => m[k][0] + m[k][1] * shape(x, m.shape?.[k]) + wjcLogOdds(m.wjc[k], m.wjc_age[k], wjc, a, spec.wjc_age_center)
    + (m.class_age?.[k] ?? 0) * classAge + (m.height?.[k] ?? 0) * heightTerm(spec, group, height);
  const nhler = sigmoid(lo("nhler"));
  return { nhler, star: Math.min(sigmoid(lo("star")), nhler) };
}

/** Inches from the average height of his position, up to the model's limit either way; 0 without a height. */
export function heightTerm(spec, group, height) {
  const max = spec.height_max ?? 0;
  const center = spec.height_center?.[group];   // missing in a model file from before heights
  return height > 0 && center ? Math.max(-max, Math.min(max, height - center)) : 0;
}

/** Age in years on January 1 of ``year`` (the World Juniors), or null without a birth date. */
export function ageOnJan1(birthDate, year) {
  const born = Date.parse(birthDate);
  return Number.isNaN(born) ? null : (Date.UTC(year, 0, 1) - born) / (365.25 * 86400e3);
}

/** Years older than the middle of his draft class: -0.5 (born September 15, the youngest) to +0.5; 0 without a date. */
export function classAge(birthDate) {
  const born = Date.parse(birthDate);
  if (Number.isNaN(born)) return 0;
  return (Date.UTC(firstEligibleDraft(birthDate) - 18, 8, 15) - born) / (365.25 * 86400e3) - 0.5;
}

/** "F" or "D" from any position code (C, LW, R, D, "C/LW", ...); null for goalies. */
export function positionGroup(pos) {
  const p = String(pos || "").toUpperCase();
  if (p.startsWith("G")) return null;
  return p.split("/")[0] === "D" ? "D" : "F";
}

/** First draft a player is eligible for: 18 by September 15 of the draft year. */
export function firstEligibleDraft(birthDate) {
  const [y, m, d] = String(birthDate).split("-").map(Number);
  return y + 18 + (m > 9 || (m === 9 && d > 15) ? 1 : 0);
}

/**
 * The card for one player. ``player`` is what /api/player returns:
 *   { name, position, birthDate, draft: {year, round, overall, team} | null,
 *     stats: [{ season: start year, type: "reg" | "po", league, team, gp, g, a, pts }] }
 * ``current`` is the start year of the season under way (later seasons are "not yet played").
 */
export function buildCard(spec, player, current) {
  const group = positionGroup(player.position);
  if (!group) return { group: null, seasons: [] };
  // Seasons count from the first draft the player was eligible for, as in training/fit.py: an
  // overage pick's draft year is his first eligible year, not the year he was picked.
  const draftYear = player.birthDate ? firstEligibleDraft(player.birthDate) : player.draft?.year;
  const tournaments = new Set(spec.tournaments);
  const nhlGpThrough = y => player.stats.filter(s => s.season <= y && s.type === "reg" && leagueKey(spec, s.league) === "nhl")
    .reduce((t, s) => t + s.gp, 0);

  const seasons = SEASONS.map(rel => {
    const year = draftYear - 1 + rel, model = spec.models[group][String(rel)];   // DY starts the autumn before the draft
    let leagueGp = 0, ratedGp = 0;
    const rows = player.stats.filter(s => s.season === year).map(s => {
      const key = leagueKey(spec, s.league), tournament = tournaments.has(key);
      if (s.type === "reg" && !tournament && !isEvent(spec, s.league)) { leagueGp += s.gp; if (key) ratedGp += s.gp; }
      let why = null;
      if (!key) why = "no factor";
      else if (tournament && (s.type !== "reg" || !model.tournaments.includes(key))) why = "not in this model";
      return { ...s, key, factor: key ? spec.factors[key] : null, era: spec.era?.[s.season] ?? 1, used: !why && s.gp > 0, why };
    });
    const used = rows.filter(r => r.used && !tournaments.has(r.key));
    const gp = used.reduce((t, r) => t + r.gp, 0);
    const regGp = used.filter(r => r.type === "reg").reduce((t, r) => t + r.gp, 0);
    const out = { rel, label: label(rel), year, rows, gp, regGp, played: gp > 0, future: year > current, inProgress: year === current };
    if (!out.played) return out;
    const poWeight = typeof spec.po_weight === "object" ? spec.po_weight[group] : spec.po_weight ?? 1;
    const w = r => r.type === "po" ? poWeight : 1;
    out.nhlePts = used.reduce((t, r) => t + r.pts * r.era * r.factor * w(r), 0);   // era: points in 2025-26 scoring
    out.pts84 = out.nhlePts / used.reduce((t, r) => t + r.gp * w(r), 0) * 84;
    // Each World Juniors this model uses: NHLe pts/84 at the tournament, its own term in the model.
    out.wjc = {};
    for (const r of rows.filter(r => r.used && tournaments.has(r.key))) {
      const w = out.wjc[r.key] ??= { pts: 0, gp: 0 };
      w.pts += r.pts * r.era; w.gp += r.gp;
    }
    for (const [k, w] of Object.entries(out.wjc)) out.wjc[k] = w.pts * spec.factors[k] / w.gp * 84;
    if (regGp < spec.min_gp) { out.unrated = `under ${spec.min_gp} games in rated leagues`; return out; }
    // Most of the season in leagues without a factor (prep school, U18 AAA...): the fit left such seasons out, but
    // with min_gp games in rated leagues the card still rates it, on those games alone, and says so.
    if (ratedGp < spec.min_coverage * leagueGp) out.partial = `rated on ${ratedGp} of ${leagueGp} games: the rest in leagues without a factor`;
    out.wjcAge = ageOnJan1(player.birthDate, year + 1);
    Object.assign(out, probabilities(spec, group, rel, out.pts84, out.wjc, out.wjcAge, classAge(player.birthDate), player.height));
    // The WJC as NHLe: the league pts/84 that would give the same NHLer odds with no WJC, so the
    // card's line can show a big tournament in the same units as the season.
    if (Object.keys(out.wjc).length) {
      const a = out.wjcAge ?? model.wjc_age_typical ?? spec.wjc_age_center;
      const k = model.shape?.nhler, lo = wjcLogOdds(model.wjc.nhler, model.wjc_age.nhler, out.wjc, a, spec.wjc_age_center);
      // Measured from the league rate the model uses (held at its cap, past which it doesn't extrapolate)
      const base = model.x_cap != null ? Math.min(out.pts84, model.x_cap) : out.pts84;
      out.wjcPts84 = unshape(shape(base, k) + lo / model.nhler[1], k) - base;
      out.adjPts84 = out.pts84 + out.wjcPts84;
    }
    if (model.known && nhlGpThrough(year) >= 200) { out.nhler = 1; out.known = true; }
    // A confirmed star (a star season by on-ice xG, training/stars.json) is 100% from that season on,
    // whatever the draft-relative season; a star is an NHLer too.
    const starFrom = player.src === "nhl" || !player.src ? spec.stars?.[player.id] : undefined;
    if (starFrom != null && year >= starFrom) { out.star = 1; out.nhler = 1; out.starKnown = true; }
    return out;
  });
  // The newest rated season, a season under way included once it's rated (spec.min_gp games)
  const latest = [...seasons].reverse().find(s => s.nhler != null);
  return { group, draftYear, drafted: !!player.draft?.year, seasons, latest };
}

// ── Countries ──────────────────────────────────────────────────────────────────────────────────

// Three-letter codes -> flag code: ISO's (the NHL's) and the IIHF's own where they differ (SUI, GER, LAT...).
const COUNTRY3 = {
  CAN: "ca", USA: "us", SWE: "se", RUS: "ru", FIN: "fi", CZE: "cz", CZS: "cz", SVK: "sk", DEU: "de", GER: "de", CHE: "ch", SUI: "ch",
  BLR: "by", LVA: "lv", LAT: "lv", DNK: "dk", DEN: "dk", NOR: "no", AUT: "at", GBR: "gb", SVN: "si", SLO: "si", KAZ: "kz", FRA: "fr",
  CHN: "cn", ITA: "it", UKR: "ua", BEL: "be", AUS: "au", JPN: "jp", EST: "ee", NGA: "ng", LTU: "lt", NLD: "nl", NED: "nl", THA: "th",
  JAM: "jm", UZB: "uz", POL: "pl", ZAF: "za", RSA: "za", HRV: "hr", CRO: "hr", HUN: "hu", MDA: "md", KOR: "kr", BRA: "br", MEX: "mx",
  ISR: "il", ROU: "ro", SRB: "rs", BGR: "bg", BUL: "bg", GRC: "gr", GRE: "gr", IRL: "ie", ESP: "es", PRT: "pt", POR: "pt", ISL: "is",
  NZL: "nz", ARG: "ar", TWN: "tw", TPE: "tw", HKG: "hk", GEO: "ge", ARM: "am", TUR: "tr", KGZ: "kg", MNG: "mn", MGL: "mn", PHL: "ph",
  PHI: "ph", IND: "in", LUX: "lu", CYM: "ky", CAY: "ky", LBN: "lb", LIB: "lb", EGY: "eg", ARE: "ae", UAE: "ae", BIH: "ba", AZE: "az",
};
// Names that aren't the English ones Intl gives
const COUNTRY_NAMES = { "czech republic": "cz", "u.s.a.": "us", "great britain": "gb", england: "gb-eng", scotland: "gb-sct",
  wales: "gb-wls", "northern ireland": "gb-nir", "korea": "kr", "turkey": "tr", "hong kong": "hk", "bosnia and herzegovina": "ba" };
let isoNames = null;

/** The 2-letter flag code of a country written as a 2- or 3-letter code or an English name; "" when there's none
 *  ("N/A", "nan"), null when it isn't a country we know. */
export function countryCode(country) {
  const s = String(country ?? "").trim(), low = s.toLowerCase();
  if (!s || /^(n\/?a|nan|none|null|unknown|-+)$/.test(low)) return "";
  if (!isoNames) {
    isoNames = {};
    const names = new Intl.DisplayNames(["en"], { type: "region", fallback: "none" }), az = [..."ABCDEFGHIJKLMNOPQRSTUVWXYZ"];
    const old = new Set(["AN", "BU", "CS", "DD", "FX", "NT", "SU", "TP", "YD", "YU", "ZR", "UK", "EU", "EZ", "UN", "XA", "XB", "ZZ", "QO"]);
    for (const a of az) for (const b of az) {
      const name = old.has(a + b) ? null : names.of(a + b);
      if (name) isoNames[name.toLowerCase()] = (a + b).toLowerCase();
    }
  }
  if (low === "uk") return "gb";
  if (low.length === 2) return Object.values(isoNames).includes(low) ? low : null;
  return COUNTRY3[s.toUpperCase()] ?? COUNTRY_NAMES[low] ?? isoNames[low] ?? null;
}
