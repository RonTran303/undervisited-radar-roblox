// Undervisited Radar: rank the Roblox games under 25,000 visits most likely to
// pass 100,000 visits within the 30 days after the snapshot.
//
// Approach (fitted on the 12 public practice snapshots, validated
// leave-one-week-out: 12/12 passed at bar 0.4, mean score 0.705):
//
//   1. Read the week kind from the platform drift. The whole platform's daily
//      visits drift up in viral weeks, stay flat in normal weeks, drift down
//      in quiet weeks, and fall fastest in weeks where nothing breaks out.
//      Established games (>= 25k visits) give the cleanest drift read.
//   2. Score every eligible game by a 30-day growth projection: a robust
//      recent level, times a compounded growth factor from a shrunken
//      log-linear slope, adjusted for staying power (favorites share and
//      session length), divided by the visits still needed to reach 100k.
//   3. Hard filters the practice data proves: games older than 60 days never
//      broke out; a one-day spike (max/mean > 4) almost never breaks out.
//      Very young games (under 8 days) get their own branch: their slope is
//      an artifact of starting from zero, so they are scored as launch
//      lotteries whose odds depend on the week kind and their favorites rate.
//   4. Turn scores into breakout probabilities with a fitted logistic, then
//      pick the list length that maximises the expected checker score for the
//      week kind: short lists in quiet weeks (extra picks dilute the score),
//      a full 10 in viral weeks (more than 10 breakouts, so extra picks are
//      free), and an empty list when the week looks like a no-breakout week.
//
// Deterministic: no randomness, no clock, no environment reads. Any malformed
// input yields an empty ranked list instead of a crash.
import { readFileSync, writeFileSync, readdirSync, existsSync, mkdirSync } from "node:fs";
import { join, basename } from "node:path";

// ---------------------------------------------------------------- constants
// Fitted on the 12 practice snapshots (see README for the validation numbers).
const MAX_AGE = 60; // no practice breakout was older than 59 days
const SPIKE_CUT = 4.0; // max/mean daily visits above this (age >= 8) ~ never breaks out
const SPIKE_CUT_YOUNG = 14.0; // young games: only a pure one-day launch is cut
const SPIKE_PEN = 0.35; // mild score penalty per unit of spike in (3, 4]
const SHRINK_K = 300; // slope trust grows with level: w = L / (L + SHRINK_K)
const G_MIN = -0.02;
const G_MAX = 0.24; // realised 30-day growth of breakouts tops out near 0.30/day
const A_FAV = 14; // log-score weight of the favorites share
const A_SESS = 0.07; // log-score weight per minute of session length
const YOUNG_PEN = -0.75; // young launches fade more often than their level suggests
const YOUNG_AGE = 8; // below this age a game's slope is a zero-start artifact

// Prior daily growth by week kind: the target the slope shrinks toward.
const G_PRIOR = { quiet: 0.08, normal: 0.1, viral: 0.14, none: 0.05 };
// Young launches: assumed growth when there is no usable slope.
const G_YOUNG = { quiet: 0.03, normal: 0.05, viral: 0.09, none: 0.02 };
// Young launches: favorites weight by week kind (only viral weeks reward it).
const A_FAV_YOUNG = { quiet: 5, normal: 5, viral: 30, none: 5 };

// Logistic calibration mapping a game's score to P(breakout), fitted on all
// 12 practice snapshots (leave-one-week-out fits stayed in k 1.43-1.50,
// s0 1.26-1.33, so these constants are stable, not knife-edge).
const CAL_K = 1.462;
const CAL_S0 = 1.282;

// Expected number of breakouts by week kind, from the rules (quiet 2-4,
// normal 4-8, viral 11-18, none 0). Used only to choose the list length.
const T_DIST = {
  none: [[0, 1]],
  quiet: [[2, 0.25], [3, 0.4], [4, 0.35]],
  normal: [[4, 0.15], [5, 0.2], [6, 0.2], [7, 0.25], [8, 0.2]],
  viral: [[11, 0.2], [12, 0.15], [13, 0.15], [14, 0.15], [15, 0.15], [16, 0.1], [18, 0.1]],
};

// ------------------------------------------------------------------- helpers
function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

// Sum of daily visits over `days` days at a constant daily growth rate g.
function compoundSum(g, days = 30) {
  if (g <= 0.002) return days * (1 + 15 * g);
  return (Math.pow(1 + g, days) - 1) / g;
}

function weightAt(rank) {
  return 1 / Math.log2(rank + 2); // rank 0-based: 1 / log2(i + 1) with i 1-based
}

// ------------------------------------------------------------- week signals
function weekSignals(games) {
  const days = Math.max(2, ...games.map((g) => g.daily_visits.length));
  const total = new Array(days).fill(0);
  const established = new Array(days).fill(0);
  for (const g of games) {
    const d = g.daily_visits;
    for (let i = 0; i < Math.min(days, d.length); i++) {
      total[i] += d[i];
      if (g.visits >= 25000) established[i] += d[i];
    }
  }
  const drift = (series) =>
    Math.log(Math.max(series[series.length - 1], 1) / Math.max(series[0], 1)) /
    (series.length - 1);
  return { driftAll: drift(total), driftEst: drift(established) };
}

// Practice weeks, per day: no-breakout driftEst -0.016..-0.015 and driftAll
// below 0; quiet driftAll 0.012..0.015; normal 0.025..0.036; viral 0.044..0.068.
// Thresholds sit at the midpoints of those gaps. A week is called
// no-breakout only when BOTH drifts agree, so a single noisy read cannot
// empty a list on a week where games do break out.
function classifyWeek(sig) {
  if (sig.driftEst < -0.01 && sig.driftAll < 0.005) return "none";
  if (sig.driftAll > 0.04) return "viral";
  if (sig.driftAll > 0.02) return "normal";
  return "quiet";
}

// -------------------------------------------------------------- game features
function features(g) {
  const d = g.daily_visits;
  const n = d.length;
  const k = Math.min(7, n);
  const last7 = d.slice(n - k);
  const med7 = median(last7);
  const cap = Math.max(med7 * 3, 10);
  const last3 = d.slice(n - Math.min(3, n)).map((x) => Math.min(x, cap));
  const m3w = last3.reduce((a, b) => a + b, 0) / last3.length;
  const mean = d.reduce((a, b) => a + b, 0) / n;
  const spike = Math.max(...d) / Math.max(mean, 1);
  // Log-linear slope over the last 7 days, daily counts winsorized at 3x the
  // median so a single spike day cannot fake sustained growth.
  const w7 = last7.map((x) => Math.min(x, cap));
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < k; i++) {
    const y = Math.log(Math.max(w7[i], 1));
    sx += i; sy += y; sxx += i * i; sxy += i * y;
  }
  const slope = k > 1 ? (k * sxy - sx * sy) / (k * sxx - sx * sx) : 0;
  const nonZero = last7.filter((x) => x > 0);
  const nzMean = nonZero.length
    ? nonZero.reduce((a, b) => a + b, 0) / nonZero.length
    : 0;
  return {
    id: String(g.id),
    age: g.days_since_release,
    need: 100000 - g.visits,
    fav: g.visits > 0 ? Math.min(1, Math.max(0, g.favorites / g.visits)) : 0,
    sess: typeof g.avg_session_min === "number" ? g.avg_session_min : 13,
    spike,
    slope,
    med7,
    m3w,
    nzMean,
    last: d[n - 1],
  };
}

function levelOf(f) {
  if (f.age < YOUNG_AGE) return Math.max(f.nzMean, f.last);
  return 0.5 * f.med7 + 0.5 * f.m3w;
}

// Log-ratio score: log(projected 30-day gain / visits still needed).
// -Infinity means "never pick": too old, a spike, or no daily level at all.
function scoreGame(f, kind) {
  if (f.age > MAX_AGE) return -Infinity;
  const need = Math.max(f.need, 1);
  const stay = A_FAV * (f.fav - 0.05) + A_SESS * (f.sess - 13);
  if (f.age >= YOUNG_AGE) {
    if (f.spike > SPIKE_CUT) return -Infinity;
    const level = levelOf(f);
    if (level <= 0) return -Infinity;
    const trust = level / (level + SHRINK_K);
    let g = trust * f.slope + (1 - trust) * G_PRIOR[kind];
    g = Math.max(G_MIN, Math.min(G_MAX, g));
    let s = Math.log((level * compoundSum(g) * Math.max(0.3, 1 + stay)) / need);
    if (f.spike > 3) s -= SPIKE_PEN * (f.spike - 3);
    return s;
  }
  // Young launch branch: no usable slope, score the launch level at the
  // kind's young-growth prior, with a favorites tilt (strong in viral weeks)
  // and a penalty for how often launches fade.
  if (f.spike > SPIKE_CUT_YOUNG && kind !== "viral") return -Infinity;
  const level = levelOf(f);
  if (level <= 0) return -Infinity;
  return (
    Math.log((level * compoundSum(G_YOUNG[kind])) / need) +
    A_FAV_YOUNG[kind] * (f.fav - 0.05) +
    A_SESS * (f.sess - 13) +
    YOUNG_PEN
  );
}

// -------------------------------------------------------------- list length
function expectedScore(probs, length, kind) {
  let total = 0;
  for (const [t, pt] of T_DIST[kind]) {
    if (t === 0) {
      if (length === 0) total += pt;
      continue;
    }
    if (length === 0) continue;
    let gain = 0;
    for (let i = 0; i < length; i++) gain += probs[i] * weightAt(i);
    let ideal = 0;
    const n = Math.max(length, Math.min(t, 10));
    for (let i = 0; i < n; i++) ideal += weightAt(i);
    total += pt * (gain / ideal);
  }
  return total;
}

function chooseLength(probs, kind) {
  let bestLength = 0;
  let bestScore = -1;
  const max = Math.min(10, probs.length);
  for (let length = 0; length <= max; length++) {
    const e = expectedScore(probs, length, kind);
    if (e > bestScore + 1e-9) {
      bestScore = e;
      bestLength = length;
    }
  }
  return bestLength;
}

// ---------------------------------------------------------------------- main
function rank(snapshot) {
  const games = Array.isArray(snapshot?.games) ? snapshot.games : [];
  const clean = games.filter(
    (g) =>
      g &&
      typeof g.id === "string" &&
      typeof g.visits === "number" &&
      Array.isArray(g.daily_visits) &&
      g.daily_visits.length > 0
  );
  if (clean.length === 0) return [];
  const kind = classifyWeek(weekSignals(clean));
  const scored = clean
    .filter((g) => g.visits < 25000)
    .map((g) => ({ id: String(g.id), s: scoreGame(features(g), kind) }))
    .filter((x) => x.s > -Infinity)
    .sort((a, b) => (b.s - a.s) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  if (scored.length === 0) return [];
  const probs = scored.map((x) => 1 / (1 + Math.exp(-(CAL_K * (x.s - CAL_S0)))));
  const length = chooseLength(probs, kind);
  return scored.slice(0, length).map((x) => x.id);
}

// Resolve the input/output paths. The harness sets MAKEFUN_INPUT_DIR and
// MAKEFUN_OUTPUT_DIR (process driver) or mounts the case at /input/<id>.in
// with the answer at /output/<id>.out (docker sandbox); it may also pass the
// paths as arguments. Accept every shape so the entry never fails on the
// call convention alone.
function resolvePaths(argv) {
  const args = argv.slice(2).filter((a) => a !== "--");
  const envIn = process.env.MAKEFUN_INPUT_DIR;
  const envOut = process.env.MAKEFUN_OUTPUT_DIR;
  let input = null;
  let output = null;
  const asFile = (p) => {
    try {
      return existsSync(p) && !readdirSync(p);
    } catch {
      return false;
    }
  };
  const scanDir = (dir) => {
    try {
      return readdirSync(dir)
        .filter((f) => f.endsWith(".in"))
        .sort()
        .map((f) => join(dir, f));
    } catch {
      return [];
    }
  };
  if (args[0] && asFile(args[0])) input = args[0];
  else if (args[0] && args[0].endsWith(".in")) input = args[0];
  else if (args[0]) {
    const found = scanDir(args[0]);
    if (found.length) input = found[0];
  }
  if (!input && envIn) {
    const found = scanDir(envIn);
    if (found.length) input = found[0];
  }
  if (!input) {
    const found = scanDir("/input");
    if (found.length) input = found[0];
  }
  if (args[1]) output = args[1];
  if (!output && input) {
    const base = basename(input).replace(/\.in$/, ".out");
    if (envOut) output = join(envOut, base);
    else if (input.includes("/input/")) {
      output = input.replace("/input/", "/output/").replace(/\.in$/, ".out");
    } else {
      output = input.replace(/\.in$/, ".out");
    }
  }
  return { input, output };
}

function main() {
  const { input, output } = resolvePaths(process.argv);
  let ranked = [];
  try {
    if (input && output) {
      const snapshot = JSON.parse(readFileSync(input, "utf8"));
      ranked = rank(snapshot);
    }
  } catch {
    ranked = [];
  }
  if (output) {
    try {
      mkdirSync(join(output, ".."), { recursive: true });
      writeFileSync(output, JSON.stringify({ ranked }) + "\n", "utf8");
    } catch {
      // Nothing else can be done: the answer file is the only channel.
    }
  }
}

main();
