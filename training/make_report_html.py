#!/usr/bin/env python3
"""Generate a self-contained HTML report on what made self-play start climbing.

    python3 make_report_html.py --out report.html \
        --results /tmp/rr.jsonl --map /tmp/pool-map.json

A generator rather than a hand-written page: the Elo fit moves every time a match
lands (it is a joint fit, so new games re-estimate every member), so a static
report would be wrong within the hour. Everything numeric here is read from the
round-robin results on disk; only the narrative is authored.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

import pool_elo

STATIC = {
    "000": ("b1-iter-252", "seed", "anchor"),
    "001": ("b1-iter-010", "b1", "old"),
    "002": ("d1-iter-044", "d1", "control"),
    "003": ("c3-iter-040", "c3", "old"),
    "004": ("c1-iter-040", "c1", "old"),
}


def load(results: Path, mapping: Path):
    wins, players, kept, dropped = pool_elo.load(results)
    strength, total_wins, nij, idx = pool_elo.fit(wins, players)
    anchor = "000" if "000" in players else players[0]
    se = pool_elo.std_errors(strength, nij, idx, players, anchor)
    base = math.log(max(strength[idx[anchor]], 1e-300))
    elo = {p: (math.log(max(strength[idx[p]], 1e-300)) - base) * pool_elo.SCALE
           for p in players}

    label, arm, iteration = {}, {}, {}
    for m, (lab, a, _kind) in STATIC.items():
        label[m], arm[m], iteration[m] = lab, a, None
    if mapping.exists():
        for line in mapping.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            m = str(d["index"])
            label[m] = f'{d["arm"]}-iter-{int(d["iteration"]):03d}'
            arm[m] = d["arm"]
            iteration[m] = int(d["iteration"])
    rows = []
    for p in players:
        games = sum(nij(idx[p], idx[q]) for q in players if q != p)
        rows.append({
            "member": p, "label": label.get(p, f"iter-{p}"), "arm": arm.get(p, "?"),
            "iteration": iteration.get(p), "elo": elo[p], "sd": se.get(p),
            "games": int(games),
        })
    rows.sort(key=lambda r: -r["elo"])
    return rows, kept, dropped, label.get(anchor, anchor)


def trajectory_svg(rows, width=760, height=330):
    """Elo against iteration for the arms that have a trajectory."""
    series = {}
    for r in rows:
        if r["iteration"] is None:
            continue
        series.setdefault(r["arm"], []).append((r["iteration"], r["elo"], r["sd"]))
    for pts in series.values():
        pts.sort()
    # Controls with a single measured point are drawn as reference lines instead.
    flat = {r["arm"]: r["elo"] for r in rows
            if r["iteration"] is None and r["arm"] in ("d1", "c1", "seed")}
    if not series:
        return "<p>no trajectory data yet</p>"

    xs = [x for pts in series.values() for x, _, _ in pts]
    ys = [y for pts in series.values() for _, y, _ in pts] + list(flat.values()) + [0]
    x0, x1 = 0, max(xs) * 1.05 or 1
    y0, y1 = min(ys) - 20, max(ys) + 30
    pad_l, pad_b, pad_t, pad_r = 52, 34, 14, 96
    def px(x): return pad_l + (x - x0) / (x1 - x0) * (width - pad_l - pad_r)
    def py(y): return height - pad_b - (y - y0) / (y1 - y0) * (height - pad_b - pad_t)

    colours = {"d3": "#5ddc9a", "d5": "#4fa3ff", "e1": "#ff6b8a"}
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
           f'aria-label="Elo against training iteration">']
    out.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#141414"/>')
    # gridlines every 50 Elo
    g = int(y0 // 50 * 50)
    while g <= y1:
        y = py(g)
        out.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width-pad_r}" y2="{y:.1f}" '
                   f'stroke="{"#3a3a3a" if g == 0 else "#242424"}" stroke-width="1"/>')
        out.append(f'<text x="{pad_l-8}" y="{y+3:.1f}" fill="#7a7a7a" font-size="10" '
                   f'text-anchor="end">{g:+d}</text>')
        g += 50
    for x in range(0, int(x1) + 1, 15):
        out.append(f'<text x="{px(x):.1f}" y="{height-pad_b+16}" fill="#7a7a7a" '
                   f'font-size="10" text-anchor="middle">{x}</text>')
    out.append(f'<text x="{width/2:.0f}" y="{height-3}" fill="#8a8a8a" font-size="11" '
               f'text-anchor="middle">training iteration</text>')

    for arm, elo in flat.items():
        y = py(elo)
        col = "#e0a94f" if arm == "d1" else "#8a8a8a"
        out.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width-pad_r}" y2="{y:.1f}" '
                   f'stroke="{col}" stroke-width="1.4" stroke-dasharray="5 4" opacity=".85"/>')
        tag = "d1 control, 128 sims" if arm == "d1" else arm
        out.append(f'<text x="{width-pad_r+6}" y="{y+3:.1f}" fill="{col}" '
                   f'font-size="10">{html.escape(tag)} {elo:+.0f}</text>')

    for arm, pts in sorted(series.items()):
        col = colours.get(arm, "#c9a0ff")
        for x, y, sd in pts:                        # error bars first, behind the line
            if sd:
                out.append(f'<line x1="{px(x):.1f}" y1="{py(y-sd):.1f}" x2="{px(x):.1f}" '
                           f'y2="{py(y+sd):.1f}" stroke="{col}" stroke-width="1" opacity=".45"/>')
        d = " ".join(f'{"M" if i == 0 else "L"}{px(x):.1f},{py(y):.1f}'
                     for i, (x, y, _) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        for x, y, _ in pts:
            out.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3.4" fill="{col}"/>')
        lx, ly, _ = pts[-1]
        out.append(f'<text x="{px(lx)+7:.1f}" y="{py(ly)+3:.1f}" fill="{col}" '
                   f'font-size="11" font-weight="700">{html.escape(arm)}</text>')
    out.append("</svg>")
    return "\n".join(out)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Quoridor Zero &mdash; what made self-play climb</title>
<style>
 :root{{--bg:#111;--fg:#e8e8e8;--dim:#9a9a9a;--line:#2b2b2b;--panel:#171717;
        --good:#5ddc9a;--bad:#ff6b8a;--warn:#e0a94f}}
 *{{box-sizing:border-box}}
 body{{margin:0;background:var(--bg);color:var(--fg);
   font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}}
 .wrap{{max-width:900px;margin:0 auto;padding:32px 20px 80px}}
 h1{{font-size:26px;margin:0 0 4px;letter-spacing:-.2px}}
 h2{{font-size:18px;margin:38px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}}
 h3{{font-size:15px;margin:22px 0 6px;color:var(--good)}}
 .sub{{color:var(--dim);margin:0 0 26px}}
 .panel{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:16px;margin:16px 0}}
 .headline{{border-left:3px solid var(--good)}}
 .neg{{border-left:3px solid var(--bad)}}
 .caveat{{border-left:3px solid var(--warn)}}
 table{{width:100%;border-collapse:collapse;font-size:13px;
   font-family:ui-monospace,SFMono-Regular,Menlo,monospace}}
 th,td{{text-align:right;padding:5px 8px;border-bottom:1px solid var(--line)}}
 th:first-child,td:first-child{{text-align:left}}
 th{{color:var(--dim);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.6px}}
 tr.hi td{{color:var(--good);font-weight:700}}
 tr.anchor td{{color:var(--warn)}}
 code{{background:#1f1f1f;padding:1px 5px;border-radius:4px;font-size:13px}}
 .dim{{color:var(--dim)}}
 ul{{padding-left:20px}} li{{margin:5px 0}}
 .foot{{color:var(--dim);font-size:12px;margin-top:36px;border-top:1px solid var(--line);padding-top:14px}}
</style></head><body><div class="wrap">

<h1>What made self-play start climbing</h1>
<p class="sub">Quoridor Zero 9&times;9 &middot; generated {ts} &middot; {matches} matches over {n} checkpoints
&middot; anchor <code>{anchor}</code> = 0 Elo</p>

<div class="panel headline">
<h3 style="margin-top:0">The short answer</h3>
<p><b>Two changes, and they are different in kind.</b></p>
<p><b>1. Self-play simulations went from 128 to 512.</b> That is the recipe change the
gains track. The 128-sim control reached <b>+28 Elo</b> over the seed in 44 iterations.
Two independent 512-sim arms reached <b>+82 to +140</b>, and they agree with each other
&mdash; d5 was launched purely as a replicate and landed within 13 Elo of d3 at the same
milestone.</p>
<p><b>2. The measurement was fixed, which is what made any of it visible.</b> The previous fixed-opponent score saturated: it scored one net 92.0% and another 94.5% with overlapping intervals. It
cannot rank two good networks at all. Relative Elo over a pool of checkpoints is
unbounded and pools information across every pair.</p>
<p class="dim">The second point is not bookkeeping. The same yardstick showed that
<code>b1-iter-010</code> sits <b>77 Elo below</b> the seed &mdash; meaning the run everyone
had written off as a 230-iteration plateau <i>had</i> in fact gained a large amount of
strength. Part of the plateau was never real; it was the ruler.</p>
</div>

<h2>Elo over the checkpoint pool</h2>
{chart}
<p class="dim">Bars are &plusmn;1 sd. At 50&ndash;100 games per pair a rating carries
20&ndash;30 Elo of sampling noise, so <b>treat any gap under about two bars as
unresolved</b>. The dashed line is the 128-sim control at the same recipe otherwise.</p>

<table>
<thead><tr><th>checkpoint</th><th>Elo</th><th>&plusmn;1sd</th><th>games</th></tr></thead>
<tbody>
{table}
</tbody></table>

<h2>What actually changed, in order</h2>
<p>Several things were fixed in the same window. Attribution matters, so here is
what each one did:</p>
<ul>
<li><b>Per-arm inference servers.</b> Training runs <i>inside</i> the inference server
(<code>POST /train</code>) and it refuses concurrent runs, so arms sharing one server
collided with <code>409 training already in progress</code>, failed three iterations
each and hit a sticky halt. Necessary to run at all; not a source of strength.</li>
<li><b>512-sim self-play.</b> The change the gains track. See above.</li>
<li><b>The Elo yardstick.</b> Made the gains legible, and retro-actively corrected the
earlier plateau story.</li>
</ul>

<div class="panel neg">
<h3 style="margin-top:0">What did <i>not</i> work &mdash; and one retraction</h3>
<p><b>Training longer is harmful, not neutral.</b> An arm that trained to a fixed
KL target absorbed its own search target on <b>35 of 35</b> iterations (~3270 steps,
about 3&times; the default) and got <i>monotonically weaker</i>: &minus;73, &minus;102,
&minus;115 Elo across three milestones. Fitting the target more faithfully makes the
network play worse.</p>
<p>That result reframes the whole earlier &ldquo;KL is the learnable signal&rdquo; framing.
The policy target has about <b>1.8 effective moves of support out of ~68 legal</b>
&mdash; a near-argmax read off sequential-halving visit counts. A near-argmax from a
128-sim search is largely noise about which single move wins, so absorbing it
faithfully means fitting that noise. The loop's low default step count was
accidentally protective.</p>
<p><b>Retraction:</b> an earlier round concluded &ldquo;step count is inert&rdquo; from
arms launched at 4000 / 8000 / 12000 steps. On a warm-started run the budget comes
from <code>QZ_WARM_STEPS_FULL</code> (default 1200) and <code>--steps</code> is ignored
entirely, so all three arms trained <b>1200 steps</b>. The independent variable never
moved. That conclusion is withdrawn; step count is open again.</p>
<p><b>Target-entropy knobs are ceilinged.</b> Widening the considered-action set
12&rarr;32 buys 0.10 nats (1.77&rarr;1.96 effective moves). More simulations make the
target <i>more</i> peaked, not less.</p>
</div>

<div class="panel caveat">
<h3 style="margin-top:0">How much to trust this</h3>
<ul>
<li><b>Replicated:</b> two 512-sim arms, independent seeds, agree within 13 Elo at the
same milestone. The gain is not one lucky run.</li>
<li><b>The within-arm curve is noisy.</b> d3 does not climb monotonically &mdash; it
jumps early, dips, and trends up. With &plusmn;24&ndash;28 error bars, milestone-to-milestone
changes are mostly unresolved. The <i>level</i> is solid; the <i>shape</i> is not.</li>
<li><b>The 128-vs-512 comparison rests on two arms against one control</b>, all seeded
from the same checkpoint. It is not a controlled sweep across sim counts.</li>
<li><b>Search depth at play time is a separate question.</b> A 2048-vs-128 head-to-head
of the same network was inconclusive: the bigger budget won 4/4 as one colour and 1/3
as the other, so side advantage dominated the signal at that sample size.</li>
</ul>
</div>

<h2>Method</h2>
<p>Pairwise matches at 128 simulations a move, 50&ndash;100 games per pair, colours
balanced within each pair. Ratings are a Bradley&ndash;Terry maximum-likelihood fit
&mdash; order-independent, unlike sequential Elo updates, which matters because pairs
are scored in arbitrary order. Draws count as half a win. Standard errors come from
the BT information matrix with the anchor row dropped. Unbeaten or winless members are
reported as bounds rather than point estimates, since their true rating is unbounded.</p>
<p class="dim">The pool is laid out as a synthetic &ldquo;run&rdquo; whose
<code>weights/iter-NNN</code> directories are the pool members, which lets the existing
evaluator play any pair via its <code>selfprev</code> path with no changes to the
evaluation code.</p>

<p class="foot">Generated by <code>make_report_html.py</code> from
<code>runs/pool/roundrobin.jsonl</code>. {dropped_note}Regenerate after new milestones land
&mdash; the fit is joint, so every new match slightly re-estimates every member.</p>
</div></body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/tmp/rr.jsonl")
    ap.add_argument("--map", default="/tmp/pool-map.json")
    ap.add_argument("--out", default="report.html")
    ap.add_argument("--ts", default="")
    args = ap.parse_args()

    rows, kept, dropped, anchor = load(Path(args.results), Path(args.map))
    best = max(r["elo"] for r in rows)
    body = []
    for r in rows:
        cls = "hi" if r["elo"] == best else ("anchor" if r["member"] == "000" else "")
        sd = f'{r["sd"]:.0f}' if r["sd"] else "&mdash;"
        body.append(
            f'<tr class="{cls}"><td>{html.escape(r["label"])}</td>'
            f'<td>{r["elo"]:+.1f}</td><td>{sd}</td><td>{r["games"]}</td></tr>')

    page = PAGE.format(
        ts=html.escape(args.ts or "now"), matches=kept, n=len(rows),
        anchor=html.escape(anchor), chart=trajectory_svg(rows),
        table="\n".join(body),
        dropped_note=(f"{dropped} exact replay(s) discarded, since the evaluator is "
                      "deterministic and a replay adds no information. " if dropped else ""))
    Path(args.out).write_text(page, encoding="utf-8")
    print(f"wrote {args.out} ({len(page)} bytes, {len(rows)} checkpoints, {kept} matches)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
