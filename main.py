#!/usr/bin/env python3
"""Undervisited Radar: rank the games most likely to pass 100,000 visits.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} to /output/<id>.out.
Only games under 25,000 total visits may be picked, at most 10, and an
empty list is a valid answer.

How it decides, in brief: a game has to gain (100000 - visits) in 30 days.
For each eligible game we estimate the chance it clears that bar, from the
shape of its last two weeks of daily visits plus its favorites share and
session length, then we rank by that chance and keep about as many picks as
the expected number of breakouts. When the whole snapshot looks like a
week in which nothing will break out, we answer with an empty list.

Standard library only, no network, no randomness, deterministic.
"""

import json
import math
import os
import sys

TARGET = 100000          # visits a game must reach to "break out"
ELIGIBLE_MAX = 25000     # only games below this many visits may be picked
HORIZON = 30             # days after the snapshot the breakout is judged over
MAX_PICKS = 10

# -- growth model for steady growers -------------------------------------
# A steady grower is assumed to keep compounding at its recent daily rate
# for D more days and then level off. D is predicted from the early slope
# (growth already visible in the first week keeps going), the game's age
# (games older than ~45 days have stopped growing in every practice week),
# and its staying-power signals (favorites share, session length), both
# capped because their effect saturates. Coefficients were fitted on the
# 12 public practice snapshots.
D_INTERCEPT = 3.62
D_EARLY_SLOPE = 19.14
D_LATE_SLOPE = 0.63
D_OLD_GAME = -8.57
D_FAVORITES = 47.28
D_SESSION = 0.19
D_LOW_FAVORITES = -6.0    # extra penalty: almost no favorites means
                          # growth stops almost immediately
LOW_FAVORITES = 0.03
OLD_AGE_DAYS = 45
FAVORITES_CAP = 0.10
SESSION_CAP = 20.0
GROWTH_CAP = 0.25        # daily compounding rate, capped

# The predicted gain is only an estimate, so a grower's breakout chance is
# the lognormal tail: P(actual gain >= needed) with the prediction debiased
# and a spread that reflects how noisy the growth-duration estimate is.
GROWER_BIAS = 0.25
GROWER_SPREAD = 0.65

# -- new launches ---------------------------------------------------------
# A game with only a few days of history is a lottery ticket: its 30-day
# gain divided by its last day's visits is roughly lognormal, and the
# distribution is fatter in a strong week. The week kind is judged from
# the steady growers (see below), never from the launches themselves.
# A launch whose first day is huge (over ~1500) is almost always a one-day
# spike that fades, so its distribution is shifted sharply down.
LAUNCH_KIND = {
    "viral": (3.81, 1.35),
    "normal": (3.47, 1.09),
    "quiet": (3.38, 0.84),
    "none": (3.11, 0.58),
}
KIND_VIRAL_MASS = 6.0
KIND_NORMAL_MASS = 2.0
KIND_QUIET_MASS = 1.0
LAUNCH_MAX_DAYS = 4
LAUNCH_BIG_DAY = 1500.0
LAUNCH_BIG_PENALTY = 1.1
LAUNCH_BIG_SPREAD = 0.7
LAUNCH_FAVORITES_WEIGHT = 0.5

# -- flat games and spikes -------------------------------------------------
# A flat game that breaks out is a late riser: rare, and nothing in its
# series predicts it, so it gets a wide, low distribution. A one-day spike
# that is already fading (or a spike still sitting at its peak after a flat
# history) is scored at its pre-spike base level, not at the spike.
FLAT_SLOPE = 0.03
FLAT_MU = 1.0
FLAT_SPREAD = 1.6
SPIKE_SHARE = 0.55       # last two days' share of the 14-day total
SPIKE_RATIO = 8.0        # peak vs the median of the days before it
SPIKE_FADE = 0.75        # last day below this fraction of the peak

# -- list size and the empty answer ---------------------------------------
# Keep about as many picks as the expected number of breakouts (at least 2
# when we pick at all), and only picks whose chance clears this floor.
MIN_CHANCE = 0.05
MIN_PICKS = 2
# A no-breakout week shows as a falling platform (established games'
# daily visits drifting down) together with weak steady growers. When
# both point that way, or the expected breakout count is tiny, answer [].
EMPTY_DRIFT = 0.97
EMPTY_GROW_MASS = 1.5
EMPTY_TOTAL_MASS = 0.8


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def log_slope(daily, first, last):
    """Slope of log(daily visits) over days [first, last), nonzero days only."""
    pts = [(i, math.log(daily[i])) for i in range(first, last) if daily[i] > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = n * sxx - sx * sx
    if den == 0:
        return 0.0
    return (n * sxy - sx * sy) / den


def features(game):
    """Everything the model needs about one game, computed once."""
    dv = [float(v) for v in game.get("daily_visits", [])]
    n = len(dv)
    nz = sum(1 for v in dv if v > 0)
    nonzero = [v for v in dv if v > 0]
    half = max(1, n // 2)
    peak = max(dv) if dv else 0.0
    peak_at = dv.index(peak) if dv else -1
    others = [v for i, v in enumerate(dv) if i != peak_at and v > 0]
    base = median(others)
    # A spike already fading: the peak sits in the last few days and the
    # most recent day is well below it, while the peak towers over the base.
    fading = (
        nz >= 7
        and n - 1 - peak_at <= 3
        and dv
        and dv[-1] < SPIKE_FADE * peak
        and peak > 4.0 * max(base, 1.0)
    )
    # A spike still at its peak: the last two days dwarf the whole history.
    late_spike = False
    spike_base = 0.0
    if nz >= 10 and sum(dv) > 0:
        before = median(dv[:-2])
        if sum(dv[-2:]) > SPIKE_SHARE * sum(dv) and max(dv[-2:]) > SPIKE_RATIO * max(before, 1.0):
            late_spike = True
            spike_base = before
    visits = float(game.get("visits", 0))
    return {
        "id": game.get("id"),
        "visits": visits,
        "nz": nz,
        "slope": log_slope(dv, 0, n),
        "early_slope": log_slope(dv, 0, half),
        "late_slope": log_slope(dv, half, n),
        "fading": fading,
        "late_spike": late_spike,
        "spike_base": spike_base,
        "base": base,
        "recent": median([v for v in dv[-3:] if v > 0]) if any(v > 0 for v in dv[-3:]) else 0.0,
        "last_day": nonzero[-1] if nonzero else 0.0,
        "median_day": median(nonzero),
        "favorites": (float(game.get("favorites", 0)) / visits) if visits else 0.0,
        "session": float(game.get("avg_session_min", 0.0)),
        "days": int(game.get("days_since_release", 1) or 1),
    }


def grower_projection(f):
    """Predicted 30-day total for a steady grower, or None if not one."""
    if f["nz"] <= LAUNCH_MAX_DAYS or f["fading"] or f["late_spike"]:
        return None
    if f["slope"] < FLAT_SLOPE:
        return None
    duration = (
        D_INTERCEPT
        + D_EARLY_SLOPE * f["early_slope"]
        + D_LATE_SLOPE * f["late_slope"]
        + (D_OLD_GAME if f["days"] > OLD_AGE_DAYS else 0.0)
        + D_FAVORITES * min(f["favorites"], FAVORITES_CAP)
        + D_SESSION * min(f["session"], SESSION_CAP)
        + (D_LOW_FAVORITES if f["favorites"] < LOW_FAVORITES else 0.0)
    )
    duration = min(max(duration, 0.0), float(HORIZON))
    rate = min(max(f["slope"], 0.0), GROWTH_CAP)
    level = f["recent"] if f["recent"] > 0 else f["median_day"]
    if level <= 0:
        return None
    if rate <= 0.0:
        gain = level * HORIZON
    else:
        grown = (1.0 + rate) ** duration
        rising = ((grown - 1.0) / rate) * (1.0 + rate)
        gain = level * (rising + (HORIZON - duration) * grown)
    return f["visits"] + gain


def breakout_chance(f, needed, level, mu, spread):
    """P(multiplier >= needed / level) for log(multiplier) ~ N(mu, spread)."""
    if level <= 0 or needed <= 0:
        return 0.0
    return 1.0 - norm_cdf((math.log(needed / level) - mu) / spread)


def rank_snapshot(snapshot):
    games = snapshot.get("games", []) if isinstance(snapshot, dict) else []
    eligible = []
    seen_ids = set()
    for g in games:
        # A snapshot lists each id once; keep the first occurrence so a
        # repeated id can never reach the answer (which would fail the test).
        if float(g.get("visits", 0)) < ELIGIBLE_MAX and g.get("id") not in seen_ids:
            seen_ids.add(g.get("id"))
            eligible.append(g)
    if not eligible:
        return []

    # Platform drift: established games' mean daily visits, last week
    # against the week before. In a viral week the whole platform drifts
    # up; in a week where nothing breaks out it drifts down.
    big = [g for g in games if float(g.get("visits", 0)) >= ELIGIBLE_MAX]
    drift = 1.0
    if big:
        recent = 0.0
        prior = 0.0
        for g in big:
            dv = g.get("daily_visits", []) or []
            recent += sum(dv[-7:])
            prior += sum(dv[max(0, len(dv) - 14):max(0, len(dv) - 7)])
        if prior > 0:
            drift = recent / prior

    feats = {g.get("id"): features(g) for g in eligible}

    # Pass 1: steady growers only. Their total breakout chance both ranks
    # them and tells us what kind of week this is.
    grower = {}
    grow_mass = 0.0
    for g in eligible:
        f = feats[g.get("id")]
        projected = grower_projection(f)
        if projected is None:
            continue
        level = f["recent"] if f["recent"] > 0 else f["median_day"]
        if level <= 0:
            continue
        gain = max(projected - f["visits"], 1.0)
        mu = math.log(gain / level) - GROWER_BIAS
        needed = max(TARGET - f["visits"], 1.0)
        p = breakout_chance(f, needed, level, mu, GROWER_SPREAD)
        grower[g.get("id")] = (p, projected)
        grow_mass += p

    if grow_mass >= KIND_VIRAL_MASS:
        kind = "viral"
    elif grow_mass >= KIND_NORMAL_MASS:
        kind = "normal"
    elif grow_mass >= KIND_QUIET_MASS:
        kind = "quiet"
    else:
        kind = "none"
    launch_mu, launch_spread = LAUNCH_KIND[kind]

    # Pass 2: every eligible game's breakout chance, by archetype.
    scored = []
    total_mass = grow_mass
    for g in eligible:
        gid = g.get("id")
        f = feats[gid]
        needed = max(TARGET - f["visits"], 1.0)
        if gid in grower:
            scored.append((grower[gid][0], grower[gid][1], gid))
            continue
        if f["nz"] == 0:
            continue
        if f["nz"] <= LAUNCH_MAX_DAYS:
            level = f["last_day"]
            if level <= 0:
                continue
            mu = launch_mu + LAUNCH_FAVORITES_WEIGHT * max(0.0, f["favorites"] - 0.045) * 10.0
            spread = launch_spread
            if level > LAUNCH_BIG_DAY:
                mu -= LAUNCH_BIG_PENALTY
                spread = LAUNCH_BIG_SPREAD
            p = breakout_chance(f, needed, level, mu, spread)
            scored.append((p, f["visits"] + level * math.exp(mu), gid))
            total_mass += p
        elif f["fading"] or f["late_spike"]:
            level = f["spike_base"] if f["late_spike"] else f["base"]
            if level <= 0:
                continue
            p = breakout_chance(f, needed, level, FLAT_MU, FLAT_SPREAD)
            scored.append((p, f["visits"] + level * math.exp(FLAT_MU), gid))
            total_mass += p
        else:
            # Flat: a late riser is possible but rare.
            level = f["recent"] if f["recent"] > 0 else f["median_day"]
            if level <= 0:
                continue
            p = breakout_chance(f, needed, level, FLAT_MU, FLAT_SPREAD)
            scored.append((p, f["visits"] + level * math.exp(FLAT_MU), gid))
            total_mass += p

    # No-breakout week? A falling platform plus weak steady growers, or an
    # expected breakout count too small to trust, means: say nothing.
    if (drift < EMPTY_DRIFT and grow_mass < EMPTY_GROW_MASS) or total_mass < EMPTY_TOTAL_MASS:
        return []

    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    keep = min(MAX_PICKS, max(MIN_PICKS, int(round(total_mass))))
    return [gid for p, _, gid in scored if p >= MIN_CHANCE][:keep]


def load_snapshot(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        names = []
    inputs = [name for name in names if name.endswith(".in")]
    if not inputs:
        # No mounted input directory (local debugging): read stdin instead.
        text = sys.stdin.read()
        if not text.strip():
            return 0
        ranked = rank_snapshot(json.loads(text))
        sys.stdout.write(json.dumps({"ranked": ranked}) + "\n")
        return 0
    os.makedirs(output_dir, exist_ok=True)
    for name in inputs:
        case_id = name[:-3]
        try:
            snapshot = load_snapshot(os.path.join(input_dir, name))
            ranked = rank_snapshot(snapshot)
        except Exception:
            ranked = []
        out_path = os.path.join(output_dir, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
