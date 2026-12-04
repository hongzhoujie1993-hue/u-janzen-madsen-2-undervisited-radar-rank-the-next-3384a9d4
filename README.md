# Undervisited Radar

Ranks the Roblox games under 25,000 visits most likely to pass 100,000
visits within the 30 days after a snapshot.

## Run

The grader runs it as `python3 main.py` with the snapshot mounted at
`/input/<id>.in`; the answer is written to `/output/<id>.out` as
`{"ranked": ["g123", ...]}` (at most 10 ids, or an empty list). Locally:

```sh
mkdir -p /tmp/in /tmp/out
cp <snapshot>.in /tmp/in/p01.in
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
cat /tmp/out/p01.out
```

Python 3.13, standard library only, no network, deterministic.

## How it picks

A game must gain `100000 - visits` in 30 days, so each eligible game gets
an estimated chance of clearing that bar, and the list is ranked by that
chance:

- **Steady growers** (a full history, positive slope): the daily rate is
  assumed to keep compounding for a predicted number of days, then level
  off. How long growth lasts is predicted from the early slope (growth
  already visible in week one keeps going), the game's age (games older
  than ~45 days have stopped growing in every practice week), and
  staying-power signals (favorites share, session length, both capped).
  A game with almost no favorites (under 3%) gets an extra penalty: in
  the practice weeks those stop growing almost immediately.
- **New launches** (four or fewer days of history): lottery tickets. Their
  30-day gain per last-day visit is roughly lognormal, fatter in a strong
  week; the week kind is judged from the steady growers. A launch whose
  first day is huge is usually a one-day spike that fades, so it is
  scored far down.
- **One-day spikes**: scored at their pre-spike base level, whether the
  spike is already fading or still sitting at its peak.
- **Flat games**: a late riser is possible but rare, so they get a wide,
  low chance and only fill the last slots of a strong week.

The list keeps about as many picks as the expected number of breakouts.
When the platform is drifting down and the steady growers are weak, the
week looks like one where nothing breaks out, and the answer is an empty
list. Repeated ids are dropped defensively: an answer that repeats an id
fails the whole test.

## Verification

`makefun grade-local` on the kit's 13 public examples: 13/13 passed,
100/100 points, both executions byte-identical. Per-case checker scores
(bar 0.4, except ex1 at 1.0): ex1 1.00, p01 0.61, p02 0.61, p03 0.77,
p04 0.55, p05 0.64, p06 0.59, p07 0.55, p08 0.94, p09 0.86, p10–p12 1.00
(empty lists on the three no-breakout weeks).
