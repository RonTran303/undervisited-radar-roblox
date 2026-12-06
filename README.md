# Undervisited Radar — Rank the Next Roblox Breakout

A fitted breakout forecaster for Roblox games under 25,000 visits. Given one
snapshot (`{"snapshot_date", "games": [...]}`), it ranks the eligible games
most likely to pass 100,000 visits within the following 30 days.

## How it works

1. **Week kind from platform drift.** The whole platform's daily visits drift
   up in viral weeks, stay flat in normal weeks, drift down in quiet weeks,
   and fall fastest in weeks where nothing breaks out. Established games
   (≥ 25,000 visits) give the cleanest drift read.
2. **30-day growth projection per game.** Robust recent level (median of the
   last 7 days blended with the winsorized last-3-day mean) × a compounded
   growth factor from a shrunken log-linear slope, adjusted for staying power
   (favorites share and session length), divided by the visits still needed
   to reach 100,000.
3. **Hard filters the practice data proves.** Games older than 60 days never
   broke out in the 12 practice snapshots; a one-day spike (max/mean > 4)
   almost never breaks out. Very young games (under 8 days) get their own
   branch: their slope is a zero-start artifact, so they are scored as launch
   lotteries whose odds depend on the week kind and their favorites rate.
4. **Adaptive list length.** Scores become breakout probabilities through a
   fitted logistic; the list length maximises the expected checker score for
   the week kind — short lists in quiet weeks, a full 10 in viral weeks, and
   an empty list when the week looks like a no-breakout week.

## Validation (leave-one-week-out on the 12 practice snapshots)

- **12/12 passed at bar 0.4** (the dev bar), 12/12 at 0.2, 7/12 at 0.6;
  mean checker score 0.705. All three no-breakout weeks correctly returned
  an empty list, and no breakout week ever returned one.
- Placebo controls lose clearly: shuffling each game's daily-visits order
  drops the mean to 0.179 (1/12 pass); shuffling favorites/session across
  games drops breakout weeks to 0/9 passed.
- The brief's example scores 1.000 (`["g114"]`).

All fitted constants are hardcoded in `main.ts`; the program reads no data
files, uses no network, and is fully deterministic (two runs on the same
input write byte-identical output).

## Run

```sh
node main.ts <input.in> <output.out>
# or, with a case mounted under /input, with no arguments:
node main.ts
```

Node.js 22, standard library only. Runs in well under 0.5 s per snapshot.
