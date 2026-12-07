#!/usr/bin/env python3
"""Fit Bradley-Terry ratings (Elo) to the pool round-robin results.

    python3 pool_elo.py roundrobin.jsonl [--anchor 000] [--labels labels.json]

Reads paired checkpoint-match JSONL (one line per match:
a, b, wins, losses, draws) and prints a rating table with standard errors.

Why Bradley-Terry rather than sequential Elo updates: the pool is scored in an
arbitrary order and pairs may repeat, so an update rule that depends on match
order would give a different answer for the same data. The BT maximum-likelihood
fit is order-independent -- a property of the result set, not of the schedule.

Draws count as half a win to each side, the standard Elo convention.

Ratings are identifiable only up to an additive constant, so the anchor is
pinned to 0 and everything is relative to it.

READ THE STANDARD ERRORS. At 50 games per pair the sampling noise on a member's
rating is around +/-30 Elo (1 sd), and more for a member that has only played two
opponents. A single milestone moving "up 25 Elo" is not evidence of anything. An
independent review measured that a real +30 Elo gain shows up as an apparent DROP
about 21% of the time at this sample size, so a success gate read off point
estimates alone will fire on noise in both directions.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

SCALE = 400.0 / math.log(10.0)   # Elo points per natural-log unit of strength


def load(path: Path):
    """Sum results per ordered pair, discarding exact replays.

    Replays are discarded because the evaluator is deterministic: its opening
    book and both agent seeds are pure functions of the iteration number, so
    re-running a pair reproduces the same games bit-for-bit. Summing them would
    double that pair's weight in the likelihood and double its apparent game
    count -- overstating the evidence and dragging every other member's estimate
    toward one replayed pair. Genuinely new games would need a new seed, which
    the evaluator does not currently accept.
    """
    wins: dict[tuple[str, str], float] = defaultdict(float)
    players: set[str] = set()
    kept = 0
    dropped = 0
    seen_exact: set[tuple] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        a, b = str(d["a"]), str(d["b"])
        w, l = float(d["wins"]), float(d["losses"])
        dr = float(d.get("draws") or 0.0)
        key = (a, b, w, l, dr, d.get("sims"), d.get("pairs"))
        if key in seen_exact:
            dropped += 1
            continue
        seen_exact.add(key)
        players.update((a, b))
        wins[(a, b)] += w + dr / 2.0
        wins[(b, a)] += l + dr / 2.0
        kept += 1
    return wins, sorted(players), kept, dropped


def fit(wins, players, iters: int = 20000, tol: float = 1e-12):
    """Minorisation-maximisation for Bradley-Terry."""
    idx = {p: i for i, p in enumerate(players)}
    n = len(players)
    total_wins = [0.0] * n
    for (x, y), w in wins.items():
        total_wins[idx[x]] += w
    pair_games = defaultdict(float)          # symmetric games between i and j
    for (x, y), w in wins.items():
        i, j = idx[x], idx[y]
        key = (min(i, j), max(i, j))
        pair_games[key] += w

    def nij(i, j):
        return pair_games[(min(i, j), max(i, j))]

    strength = [1.0] * n
    for _ in range(iters):
        new = list(strength)
        for i in range(n):
            denom = 0.0
            for j in range(n):
                if i == j:
                    continue
                g = nij(i, j)
                if g > 0:
                    denom += g / (strength[i] + strength[j])
            if denom > 0 and total_wins[i] > 0:
                new[i] = total_wins[i] / denom
            elif total_wins[i] == 0:
                new[i] = 1e-9
        gm = math.exp(sum(math.log(max(s, 1e-300)) for s in new) / n)
        new = [s / gm for s in new]
        delta = max(abs(a - b) for a, b in zip(new, strength))
        strength = new
        if delta < tol:
            break
    return strength, total_wins, nij, idx


def std_errors(strength, nij, idx, players, anchor):
    """Asymptotic standard errors in ELO units, from the BT information matrix.

    I[i][i] = sum_j n_ij p_ij (1-p_ij);  I[i][j] = -n_ij p_ij (1-p_ij)
    The anchor's row/column is dropped (its rating is fixed, not estimated) and
    the remainder inverted. Returns None for a member whose rating is not
    identified (no games, or an unbeaten/winless record).
    """
    n = len(players)
    free = [i for i in range(n) if players[i] != anchor]
    m = len(free)
    if m == 0:
        return {}
    pos = {i: k for k, i in enumerate(free)}
    info = [[0.0] * m for _ in range(m)]
    for i in free:
        for j in range(n):
            if i == j:
                continue
            g = nij(i, j)
            if g <= 0:
                continue
            si, sj = strength[i], strength[j]
            p = si / (si + sj) if (si + sj) > 0 else 0.5
            wgt = g * p * (1.0 - p)
            info[pos[i]][pos[i]] += wgt
            if j in pos:
                info[pos[i]][pos[j]] -= wgt
    # Invert by Gauss-Jordan; singular rows mean an unidentified member.
    aug = [row[:] + [1.0 if k == r else 0.0 for k in range(m)] for r, row in enumerate(info)]
    singular = set()
    for c in range(m):
        piv = max(range(c, m), key=lambda r: abs(aug[r][c]))
        if abs(aug[piv][c]) < 1e-12:
            singular.add(c)
            continue
        aug[c], aug[piv] = aug[piv], aug[c]
        pv = aug[c][c]
        aug[c] = [v / pv for v in aug[c]]
        for r in range(m):
            if r != c and abs(aug[r][c]) > 0:
                f = aug[r][c]
                aug[r] = [v - f * w for v, w in zip(aug[r], aug[c])]
    out = {}
    for i in free:
        k = pos[i]
        if k in singular:
            out[players[i]] = None
            continue
        var = aug[k][m + k]
        out[players[i]] = SCALE * math.sqrt(var) if var > 0 else None
    out[anchor] = 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--anchor", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--json", action="store_true",
                    help="emit one JSON object per rated member instead of a table, "
                         "for publishing into a run's timeline")
    args = ap.parse_args()

    wins, players, kept, dropped = load(Path(args.results))
    if not players:
        print("no results")
        return 1

    anchor = args.anchor or players[0]
    if anchor not in players:
        print(f"anchor {anchor!r} is not in the results; members are {players}")
        return 2

    strength, total_wins, nij, idx = fit(wins, players)
    se = std_errors(strength, nij, idx, players, anchor)

    labels = {}
    if args.labels and Path(args.labels).exists():
        labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    name = lambda p: labels.get(p, f"iter-{p}")

    # Connectivity FIRST, and seeded from the anchor: ratings in a component that
    # never meets the anchor are not on the anchor's scale at all, and printing
    # them interleaved in one ranking invites exactly the comparison that is not
    # licensed.
    comp = {anchor}
    frontier = [anchor]
    while frontier:
        cur = frontier.pop()
        for q in players:
            if q not in comp and nij(idx[cur], idx[q]) > 0:
                comp.add(q)
                frontier.append(q)
    orphans = [p for p in players if p not in comp]
    if orphans:
        print("WARNING: these checkpoints share no chain of opponents with the "
              f"anchor, so their Elo is NOT identified on this scale and they are "
              f"excluded from the table: {[name(p) for p in orphans]}\n")

    base = math.log(max(strength[idx[anchor]], 1e-300))
    rated = [p for p in players if p in comp]
    elo = {p: (math.log(max(strength[idx[p]], 1e-300)) - base) * SCALE for p in rated}

    def games_of(p):
        return sum(nij(idx[p], idx[q]) for q in players if q != p)

    if args.json:
        # Machine-readable, for publishing Elo into a run's timeline so the
        # dashboard can plot it. Unidentified members (unbeaten/winless) are
        # emitted with identified=false and no point estimate consumer should
        # plot them as a value.
        for p in sorted(rated, key=lambda q: -elo[q]):
            g = games_of(p)
            w = total_wins[idx[p]]
            ident = not (g > 0 and (abs(w - g) < 1e-9 or w < 1e-9))
            print(json.dumps({
                "member": p,
                "label": name(p),
                "elo": round(elo[p], 1) if ident else None,
                "eloBound": None if ident else round(elo[p], 1),
                "sd": (round(se[p], 1) if se.get(p) is not None else None) if ident else None,
                "games": int(g),
                "score": round(w / g, 4) if g else None,
                "opponents": sum(1 for q in players if q != p and nij(idx[p], idx[q]) > 0),
                "identified": ident,
                "anchor": anchor,
            }))
        return 0

    order = sorted(rated, key=lambda p: -elo[p])
    width = max(len(name(p)) for p in rated)
    print(f"{'checkpoint':<{width}}  {'Elo':>8}  {'+/-1sd':>7}  {'games':>6}  {'score':>6}  opp")
    print("-" * (width + 44))
    for p in order:
        g = games_of(p)
        w = total_wins[idx[p]]
        sc = (w / g * 100.0) if g else float("nan")
        opp = sum(1 for q in players if q != p and nij(idx[p], idx[q]) > 0)
        # An undefeated or winless record puts the MLE at +/-infinity. The number
        # the iteration cap happens to stop at is an artefact -- it moves by
        # hundreds of Elo with the iteration count and the pool size -- so it is
        # reported as a bound rather than as an estimate.
        undefeated = g > 0 and abs(w - g) < 1e-9
        winless = g > 0 and w < 1e-9
        if undefeated:
            cell, err = f">+{elo[p]:.0f}", "unident"
        elif winless:
            cell, err = f"<{elo[p]:.0f}", "unident"
        else:
            cell = f"{elo[p]:>+8.1f}"
            e = se.get(p)
            err = f"{e:.0f}" if e is not None else "n/a"
        tag = ""
        if undefeated:
            tag = "  (undefeated: unbounded above)"
        elif winless:
            tag = "  (winless: unbounded below)"
        print(f"{name(p):<{width}}  {cell:>8}  {err:>7}  {g:>6.0f}  {sc:>5.1f}%  {opp:>2}{tag}")

    print(f"\n{kept} matches used"
          + (f", {dropped} exact replay(s) discarded" if dropped else "")
          + f", {len(rated)} checkpoints rated, anchor {name(anchor)} = 0 Elo")
    print("Standard errors are asymptotic (BT information matrix). Treat any gap "
          "smaller than ~2 sd as unresolved.")
    return 3 if orphans else 0


if __name__ == "__main__":
    raise SystemExit(main())
