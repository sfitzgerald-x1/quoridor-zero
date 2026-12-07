#!/usr/bin/env python3
"""Local training-monitor dashboard.

Serves a single self-contained page on 127.0.0.1 that plots the contents of
run/runlog.jsonl and run/timeline.jsonl. Read-only: it never writes to, moves,
or truncates the files it reads. Standard library only (plus Plotly from CDN).

    PORT=8787 REFRESH_SECONDS=30 python3 dashboard.py
"""

import json
import os
import posixpath
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Loopback by default so an unconfigured run is never reachable off-machine.
# Override only if you want it bound to a specific interface you trust; binding
# a wildcard address would expose it to every network the machine joins.
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8787"))
REFRESH_SECONDS = int(os.environ.get("REFRESH_SECONDS", "30"))
RUN_DIR = os.environ.get("RUN_DIR", "run")
RUNLOG = os.path.join(RUN_DIR, "runlog.jsonl")
TIMELINE = os.path.join(RUN_DIR, "timeline.jsonl")

# Reference lines on the policy-target panels. Measurements, not preferences:
# 75.5% is the top1 == top2 fraction measured on a live qz6 iteration-13 shard
# under visit-count targets, 5% is the W1 acceptance threshold for completed-Q
# targets, and 2.26 nats is the entropy of the sequential-halving ladder at
# sims=128 / considered=16 -- the constant six runs of policy cross-entropy
# turned out to be pinned to.
TIE_OBSERVED = 75.5
TIE_ACCEPT = 5.0
LADDER_ENTROPY = 2.26


# ---------------------------------------------------------------- data loading

def scrub(value):
    """Reduce anything path-shaped to its final component.

    The runlog records where weights were written. That is machine-local noise
    with no value on a chart, so it never leaves this process intact.
    """
    if isinstance(value, str):
        if value.startswith(("/", "~", "\\\\")) or (len(value) > 2 and value[1] == ":"):
            return posixpath.basename(value.replace("\\", "/")) or "(path)"
        return value
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value


def read_jsonl(path):
    """Return (rows, note). Missing file, empty file and a torn trailing line
    are all normal here -- the writer appends while we read."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            raw = fh.read()
    except FileNotFoundError:
        return [], "not created yet"
    except OSError as exc:
        return [], "unreadable: %s" % exc.__class__.__name__

    rows, skipped = [], 0
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            skipped += 1          # partial write at the tail, or a torn line
            continue
        if isinstance(obj, dict):
            rows.append(scrub(obj))

    if not rows:
        return [], "empty" if not skipped else "no complete records yet"
    note = "" if not skipped else "%d incomplete line(s) skipped" % skipped
    return rows, note


def latest_per_iteration(rows):
    """Keep only the last row for each iteration, in iteration order.

    A restart, a resumed run, or a throwaway smoke run appends its own rows to
    the same log, so an iteration number can legitimately appear more than once.
    Plotting every row puts two points at the same x and silently misreports the
    run. The later row is the authoritative one; ordering by iteration keeps the
    x-axis monotonic even if the file is not.
    """
    seen = {}
    for row in rows:
        key = row.get("iteration")
        if key is None:
            continue
        seen[key] = row
    return [seen[k] for k in sorted(seen)]


def payload():
    runlog, runlog_note = read_jsonl(RUNLOG)
    timeline, timeline_note = read_jsonl(TIMELINE)
    runlog = latest_per_iteration(runlog)
    timeline = latest_per_iteration(timeline)
    return {
        "runlog": runlog,
        "timeline": timeline,
        "readAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "notes": {"runlog": runlog_note, "timeline": timeline_note},
        "refreshSeconds": REFRESH_SECONDS,
        "gates": {"tieObserved": TIE_OBSERVED, "tieAccept": TIE_ACCEPT,
                  "ladderEntropy": LADDER_ENTROPY},
    }


# ----------------------------------------------------------------------- page

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>training monitor</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  :root { --bg:#111; --fg:#ddd; --dim:#888; --line:#2a2a2a; --panel:#161616;
          --warn:#4a2a12; --warnfg:#ffb86c; }
  * { box-sizing:border-box; }
  body { margin:0; padding:16px; background:var(--bg); color:var(--fg);
         font:13px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif; }
  h1 { font-size:15px; font-weight:600; margin:0 0 2px; }
  h2 { font-size:13px; font-weight:600; margin:0 0 8px; color:var(--fg); }
  .sub { color:var(--dim); margin-bottom:12px; }
  .controls { display:flex; gap:14px; align-items:center; flex-wrap:wrap;
              padding:8px 10px; background:var(--panel); border:1px solid var(--line);
              border-radius:6px; margin-bottom:12px; }
  .controls label { color:var(--dim); }
  button, select, input { background:#1d1d1d; color:var(--fg); border:1px solid #333;
                          border-radius:4px; padding:3px 8px; font:inherit; cursor:pointer; }
  button:hover { background:#262626; }
  #err { color:#ff7b72; min-height:16px; margin-bottom:10px; }
  #err:empty { display:none; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:12px; }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:10px; }
  .panel .head { display:flex; justify-content:space-between; align-items:center; }
  .plot { width:100%; height:350px; }
  .panel.full { position:fixed; inset:8px; z-index:50; margin:0; overflow:auto; }
  .panel.full .plot { height:calc(100vh - 90px); }
  table { border-collapse:collapse; width:100%; margin-top:6px; }
  th, td { padding:4px 8px; border-bottom:1px solid var(--line); text-align:right;
           white-space:nowrap; }
  th:first-child, td:first-child, th.l, td.l { text-align:left; }
  th { color:var(--dim); font-weight:600; cursor:pointer; user-select:none;
       position:sticky; top:0; background:var(--panel); }
  th:hover { color:var(--fg); }
  .scroll { max-height:420px; overflow:auto; border:1px solid var(--line);
            border-radius:6px; background:var(--panel); }
  tr.flag td { background:var(--warn); color:var(--warnfg); }
  .none { color:var(--dim); padding:10px; font-style:italic; }
  section { margin-top:18px; }
</style></head>
<body>
<h1>training monitor</h1>
<div class="sub">run/runlog.jsonl &middot; run/timeline.jsonl &middot; read-only, local</div>

<div class="controls">
  <button id="refresh">refresh now</button>
  <label><input type="checkbox" id="auto" checked style="cursor:pointer"> auto-refresh</label>
  <label>every <input id="every" type="number" min="5" step="5" value="30" style="width:60px"> s</label>
  <span class="sub" id="updated" style="margin:0"></span>
  <span class="sub" id="counts" style="margin:0"></span>
</div>
<div id="err"></div>

<div class="grid">
  <div class="panel" id="p-strength"><div class="head"><h2>strength vs opponents</h2>
    <button onclick="expand('p-strength')">expand</button></div><div class="plot" id="c-strength"></div></div>
  <div class="panel" id="p-loss"><div class="head"><h2>training loss (end of iteration)</h2>
    <button onclick="expand('p-loss')">expand</button></div><div class="plot" id="c-loss"></div></div>
  <div class="panel" id="p-health"><div class="head"><h2>data health &mdash; collapse indicator</h2>
    <button onclick="expand('p-health')">expand</button></div><div class="plot" id="c-health"></div></div>
  <div class="panel" id="p-support"><div class="head"><h2>policy target support &mdash; nonzero vs legal</h2>
    <button onclick="expand('p-support')">expand</button></div><div class="plot" id="c-support"></div></div>
  <div class="panel" id="p-floor"><div class="head"><h2>policy target floor &mdash; top-tie &amp; entropy</h2>
    <button onclick="expand('p-floor')">expand</button></div><div class="plot" id="c-floor"></div></div>
  <div class="panel" id="p-thru"><div class="head"><h2>throughput</h2>
    <button onclick="expand('p-thru')">expand</button></div><div class="plot" id="c-thru"></div></div>
</div>

<section><h2>milestone results</h2><div class="scroll" id="t-milestones"></div></section>
<section><h2>recent iterations (last 20)</h2><div class="scroll" id="t-iters"></div></section>

<script>
var REFRESH = __REFRESH__;
var LAYOUT = {
  paper_bgcolor: '#161616', plot_bgcolor: '#161616',
  font: { color: '#ddd', size: 11,
          family: '-apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif' },
  // b must cover the x-axis title AND the legend below it. The legend sits at
  // negative y (outside the plot area), and Plotly does not grow the margin to
  // fit it, so too small a value here clips the legend clean off.
  margin: { l: 52, r: 18, t: 10, b: 70 },
  xaxis: { gridcolor: '#242424', zerolinecolor: '#2f2f2f', title: 'iteration' },
  yaxis: { gridcolor: '#242424', zerolinecolor: '#2f2f2f' },
  legend: { orientation: 'h', yanchor: 'top', y: -0.20, x: 0, xanchor: 'left',
            font: { size: 10 }, bgcolor: 'rgba(0,0,0,0)' },
  hovermode: 'x unified'
};
var CFG = { displayModeBar: false, responsive: true };

function layout(over) {
  var L = JSON.parse(JSON.stringify(LAYOUT));
  for (var k in (over || {})) {
    if (k === 'yaxis' || k === 'xaxis') { for (var j in over[k]) L[k][j] = over[k][j]; }
    else L[k] = over[k];
  }
  // A right-hand axis needs its own tick labels and title outside the plot area.
  // The default right margin is sized for no y2 and clips both.
  if (L.yaxis2) L.margin.r = 58;
  return L;
}

// Field names drift between runs; take the first key that is actually present.
function pick(o, keys, dflt) {
  if (!o) return dflt;
  for (var i = 0; i < keys.length; i++) {
    var v = o[keys[i]];
    if (v !== undefined && v !== null && v !== '') return v;
  }
  return dflt;
}
// Absent must survive as null all the way to the renderer. Number() alone does
// NOT do that: Number(undefined) is NaN, but Number(null) and Number('') are
// both 0, so a missing field routed through a helper that already returned null
// came out as a hard zero -- and a zero on, say, top1 == top2 reads as "the
// target bug is fixed here" for every row written before it was measured.
function num(v) {
  if (v === null || v === undefined || v === '') return null;
  var n = Number(v);
  return isFinite(n) ? n : null;
}
function pct(v) { var n = num(v); if (n === null) return null; return n <= 1.001 ? n * 100 : n; }
function fmt(v, d) { var n = num(v); return n === null ? '' : n.toFixed(d === undefined ? 2 : d); }

function iterOf(r, i) { var v = num(pick(r, ['iteration', 'iter', 'i'])); return v === null ? i : v; }

function zeroShare(r) {
  var direct = pick(r, ['zeroFraction', 'zeroFrac', 'zFraction', 'zeroShare']);
  if (direct !== undefined && direct !== null) return pct(direct);
  var z = pick(r, ['zCounts', 'zDistribution', 'zDist', 'zHistogram']);
  if (z && typeof z === 'object') {
    var total = 0, zero = 0;
    for (var k in z) { var n = num(z[k]); if (n === null) continue; total += n; if (k === '0' || k === 0) zero += n; }
    if (total > 0) return 100 * zero / total;
  }
  return null;
}

// Policy-target health, written by the finalize step. One accessor each, shared
// by the charts and the iteration table, so a field rename lands in one place.
// Every one of them returns null when the field is absent -- rows written before
// finalize emitted these have none, and they must read as MISSING, not as 0.
function targetEntropy(r) { return num(pick(r, ['meanTargetEntropy', 'targetEntropy', 'meanPolicyTargetEntropy'])); }
function nonzeroTargets(r) { return num(pick(r, ['meanNonzeroTarget', 'meanNonzeroTargets', 'nonzeroTargets'])); }
function legalMoves(r) { return num(pick(r, ['meanLegal', 'meanLegalMoves', 'legalMoves'])); }
function topTiePct(r) { return pct(pick(r, ['topTieFraction', 'top1EqTop2Fraction', 'tieFraction'])); }
function nzOverLegal(r) {
  var nz = nonzeroTargets(r), lg = legalMoves(r);
  if (nz === null && lg === null) return '';   // blank cell, never '0 / 0'
  return (nz === null ? '?' : nz.toFixed(1)) + ' / ' + (lg === null ? '?' : lg.toFixed(1));
}

function series(rows, fn, gapped) {
  var x = [], y = [];
  rows.forEach(function (r, i) {
    var v = fn(r, i);
    var missing = (v === null || v === undefined);
    // Default: drop the point entirely, which is what the pre-existing panels
    // have always done. Gapped: keep the x and push null, so Plotly draws a
    // real break instead of a straight line through iterations nobody measured.
    if (!missing) { x.push(iterOf(r, i)); y.push(v); }
    else if (gapped) { x.push(iterOf(r, i)); y.push(null); }
  });
  return { x: x, y: y };
}
function trace(rows, fn, name, color, dash, gapped) {
  var s = series(rows, fn, gapped);
  return { x: s.x, y: s.y, name: name, type: 'scatter', mode: 'lines+markers',
           line: { color: color, width: 2, dash: dash || 'solid' }, marker: { size: 5 },
           // Gapped traces must NOT bridge their nulls: on the target panels an
           // unmeasured stretch drawn as a smooth ramp is precisely the false
           // reassurance these panels exist to remove.
           connectgaps: !gapped };
}
function hline(xs, y, name, color) {
  if (!xs.length) xs = [0, 1];
  var lo = Math.min.apply(null, xs), hi = Math.max.apply(null, xs);
  return { x: [lo, hi], y: [y, y], name: name, type: 'scatter',
           mode: 'lines+text', text: ['', name], textposition: 'top left',
           textfont: { color: color, size: 9 },
           line: { color: color, width: 1.5, dash: 'dot' },
           hoverinfo: 'skip', showlegend: false, _ref: true };
}
// Number of REAL points in a trace. `y.length` stopped meaning this when
// gapped traces arrived: they keep the x and push null, so an all-null series
// has y.length === rowCount. Every 'does this have data' test must count
// non-null entries instead, or a panel with nothing measured renders as empty
// axes rather than saying so.
function hasPoints(t) {
  if (!t || !t.y) return 0;
  var n = 0;
  for (var i = 0; i < t.y.length; i += 1) if (t.y[i] !== null && t.y[i] !== undefined) n += 1;
  return n;
}
function draw(id, traces, over) {
  var any = traces.some(function (t) { return !t._ref && hasPoints(t); });
  var el = document.getElementById(id);
  if (!any) { el.innerHTML = '<div class="none">no data yet</div>'; return; }
  // _ref is ours, not Plotly's; strip it so Plotly does not warn on it.
  var clean = traces.map(function (t) {
    var c = {}; for (var k in t) if (k !== '_ref') c[k] = t[k]; return c;
  });
  Plotly.react(el, clean, layout(over), CFG);
}

function expand(id) {
  var p = document.getElementById(id);
  p.classList.toggle('full');
  var plot = p.querySelector('.plot');
  if (plot && plot.data) Plotly.Plots.resize(plot);
}
document.addEventListener('keydown', function (e) {
  if (e.key !== 'Escape') return;
  var f = document.querySelector('.panel.full');
  if (f) expand(f.id);
});

// ------------------------------------------------------------------- tables
function table(host, cols, rows, flag) {
  var el = document.getElementById(host);
  if (!rows.length) { el.innerHTML = '<div class="none">no data yet</div>'; return; }
  var h = '<table><thead><tr>';
  cols.forEach(function (c, i) { h += '<th data-i="' + i + '"' + (c.l ? ' class="l"' : '') + '>' + c.t + '</th>'; });
  h += '</tr></thead><tbody>';
  rows.forEach(function (r) {
    h += '<tr' + (flag && flag(r) ? ' class="flag"' : '') + '>';
    cols.forEach(function (c) {
      var v = r[c.k];
      h += '<td' + (c.l ? ' class="l"' : '') + '>' + (v === null || v === undefined ? '' : v) + '</td>';
    });
    h += '</tr>';
  });
  el.innerHTML = h + '</tbody></table>';
  var dir = {};
  el.querySelectorAll('th').forEach(function (th) {
    th.onclick = function () {
      var i = +th.dataset.i, body = el.querySelector('tbody');
      dir[i] = !dir[i];
      var sorted = Array.prototype.slice.call(body.rows).sort(function (a, b) {
        var x = a.cells[i].textContent, y = b.cells[i].textContent;
        var nx = parseFloat(x), ny = parseFloat(y);
        var c = (!isNaN(nx) && !isNaN(ny)) ? nx - ny : x.localeCompare(y);
        return dir[i] ? -c : c;
      });
      sorted.forEach(function (tr) { body.appendChild(tr); });
    };
  });
}

function wld(o) {
  if (!o) return '';
  return [pick(o, ['wins', 'w'], 0), pick(o, ['losses', 'l'], 0), pick(o, ['draws', 'd'], 0)].join('-');
}
function side(o) { return o ? (pick(o, ['w'], 0) + '-' + pick(o, ['l'], 0) + '-' + pick(o, ['d'], 0)) : ''; }

// -------------------------------------------------------------------- render
function render(d) {
  var rl = d.runlog || [], tl = d.timeline || [], g = d.gates || {};

  // Milestones are appended in the order they finish, and backfills arrive out
  // of order (25 landing after 50). Unsorted, the strength line doubles back on
  // itself and reads as a collapse-and-recovery that never happened.
  tl = tl.slice().sort(function (a, b) { return iterOf(a, 0) - iterOf(b, 0); });

  // 1. strength
  var xs = tl.map(iterOf);
  // Weakest opponent first. Against the deterministic engine the
  // network scored 0% at every milestone, which cannot distinguish "improving
  // slowly" from "not improving at all". Random and depth-1 are here to give the
  // curve somewhere to move while the strong opponents are still out of reach.
  //
  // 'vs self' is the one series with neither a ceiling nor a floor: the network
  // against an earlier checkpoint of itself sits on the 50% line when nothing is
  // improving and leaves it exactly when the run is hill climbing. Read it
  // against the 'even' gridline, not against the gates.
  //
  // A trace is only drawn where the series exists, so milestones scored before
  // these opponents were added -- and fast milestones, which skip the
  // deterministic engine entirely -- leave a GAP rather than a misleading zero.
  draw('c-strength', [
    trace(tl, function (r) { return pct(pick(r.vsRandom, ['score'])); }, 'vs random', '#7ee787'),
    trace(tl, function (r) { return pct(pick(r.vsDepth1, ['score'])); }, 'vs depth 1', '#c9a0ff'),
    trace(tl, function (r) { return pct(pick(r.vsSelfPrev, ['score'])); }, 'vs self (earlier ckpt)', '#ff7bb0'),
    trace(tl, function (r) { return pct(pick(r.vsClassical, ['score'])); }, 'vs deterministic engine', '#ffb454'),
    hline(xs, 50, 'even', '#4a4a4a')
  ], { yaxis: { range: [0, 100], title: 'score %', gridcolor: '#242424' } });

  // 2. loss
  draw('c-loss', [
    trace(rl, function (r) { return num(pick(r, ['trainPolicyEnd', 'policyLossEnd', 'policyEnd', 'lossPolicyEnd'])); },
          'policy loss', '#4fa3ff'),
    trace(rl, function (r) { return num(pick(r, ['trainValueEnd', 'valueLossEnd', 'valueEnd', 'lossValueEnd'])); },
          'value loss', '#ff7bb0')
  ], { yaxis: { title: 'loss', gridcolor: '#242424' } });

  // 3. data health
  draw('c-health', [
    trace(rl, function (r) { return pct(pick(r, ['drawRate', 'draw_rate', 'draws'])); }, 'draw rate %', '#ffb454'),
    trace(rl, zeroShare, 'z=0 share %', '#a371f7'),
    hline(rl.map(iterOf), 94, 'observed collapse 94%', '#ff7b72')
  ], { yaxis: { range: [0, 100], title: '%', gridcolor: '#242424' } });

  // 4. policy target support
  //
  // Mean nonzero target entries against mean legal moves, on ONE axis, because
  // the GAP between them is the whole story. Under visit-count targets the
  // Gumbel considered set pinned ~8 nonzero entries against ~40 legal moves:
  // the target said nothing whatsoever about the other 32. A completed-Q target
  // is a distribution over every legal move, so the two lines should converge.
  //
  // Rows finalized before these fields existed carry no value here; pick() and
  // num() return null, and these traces are GAPPED -- they keep the x and push
  // null, so the line breaks rather than reading a zero or ramping smoothly
  // through unmeasured iterations. A false zero here would say the support was
  // empty, and a false zero on top-tie below would say the bug was fixed.
  var tNonzero = trace(rl, nonzeroTargets, 'nonzero target entries (mean)', '#4fa3ff', null, true);
  var tLegal = trace(rl, legalMoves, 'legal moves (mean)', '#7ee787', null, true);
  // Shade the gap -- but only when BOTH series have points. 'tonexty' against an
  // empty trace fills to the axis instead, drawing a band nobody measured.
  if (hasPoints(tNonzero) && hasPoints(tLegal)) {
    tLegal.fill = 'tonexty';
    tLegal.fillcolor = 'rgba(255,123,114,0.13)';
  }
  draw('c-support', [tNonzero, tLegal],
       { yaxis: { title: 'moves per position', rangemode: 'tozero', gridcolor: '#242424' } });

  // 5. policy target floor
  //
  // top1 == top2 is the headline. Sequential halving hands its two finalists the
  // same visit count whichever one won, so 75.5% of qz6 positions had a target
  // with no argmax at all; under completed-Q targets it belongs near zero.
  //
  // H(target) is the floor the policy cross-entropy cannot fall below. It has to
  // VARY by iteration: clustering on the ladder constant is the failure
  // signature, and it is invisible in CE alone. CE sits on the same nats axis
  // beside it so the gap between the two lines reads as the KL -- the per-step
  // version of the number train.py now logs. (CE is measured over the replay
  // window and H over this iteration's own records, so read the gap as the
  // trend it is, not as an exact KL.)
  var xr = rl.map(iterOf);
  var tTie = trace(rl, topTiePct, 'top1 == top2 %', '#ff7b72', null, true);
  var tEnt = trace(rl, targetEntropy, 'H(target) nats', '#ffb454', null, true);
  tEnt.yaxis = 'y2';
  var tCE = trace(rl, function (r) {
    return num(pick(r, ['trainPolicyEnd', 'policyLossEnd', 'policyEnd', 'lossPolicyEnd']));
  }, 'policy CE end nats', '#4fa3ff', 'dot');
  tCE.yaxis = 'y2';
  var refLadder = hline(xr, g.ladderEntropy, 'ladder floor ' + g.ladderEntropy + ' nats', '#8a8a8a');
  refLadder.yaxis = 'y2';
  draw('c-floor', [
    tTie,
    hline(xr, g.tieObserved, 'qz6 visit targets ' + g.tieObserved + '%', '#ff7b72'),
    hline(xr, g.tieAccept, 'W1 acceptance ' + g.tieAccept + '%', '#7ee787'),
    tEnt, tCE, refLadder
  ], { yaxis: { range: [0, 100], title: 'top1 == top2 %', gridcolor: '#242424' },
       yaxis2: { title: 'nats', overlaying: 'y', side: 'right', rangemode: 'tozero',
                 gridcolor: 'rgba(0,0,0,0)' } });

  // 6. throughput
  draw('c-thru', [
    trace(rl, function (r) { return num(pick(r, ['seconds', 'wallSeconds', 'elapsedSeconds', 'durationSeconds'])); },
          'seconds / iteration', '#7ee787'),
    (function () {
      var t = trace(rl, function (r) { return num(pick(r, ['games', 'gamesPlayed', 'numGames'])); },
                    'games / iteration', '#4fa3ff');
      t.yaxis = 'y2'; return t;
    })()
  ], { yaxis: { title: 'seconds', gridcolor: '#242424' },
       yaxis2: { title: 'games', overlaying: 'y', side: 'right', gridcolor: 'rgba(0,0,0,0)' } });

  // milestone table
  table('t-milestones', [
    { t: 'iter', k: 'it' }, { t: 'timestamp', k: 'ts', l: 1 },
    { t: 'random W-L-D', k: 'rw' }, { t: 'random %', k: 'rs' },
    { t: 'depth1 W-L-D', k: 'dw' }, { t: 'depth1 %', k: 'ds' },
    { t: 'self W-L-D', k: 'sw' }, { t: 'self %', k: 'ss' }, { t: 'self base', k: 'sb', l: 1 },
    { t: 'classical W-L-D', k: 'cw' }, { t: 'classical %', k: 'cs' },
    { t: 'classical A / B', k: 'cab', l: 1 },
    { t: 'opp fails', k: 'of' }, { t: 'wall s', k: 'ws' }
  ], tl.map(function (r, i) {
    var c = r.vsClassical || {};
    var rd = r.vsRandom || {}, d1 = r.vsDepth1 || {}, sp = r.vsSelfPrev || {};
    var of = [c, rd, d1, sp].reduce(function (a, o) {
      return a + num(pick(o, ['opponentFailures'], 0));
    }, 0);
    return {
      it: iterOf(r, i), ts: pick(r, ['ts', 'timestamp', 'time'], ''),
      rw: wld(rd), rs: fmt(pct(pick(rd, ['score'])), 1),
      dw: wld(d1), ds: fmt(pct(pick(d1, ['score'])), 1),
      // A skipped selfprev (iteration 0, or the baseline checkpoint not on disk)
      // carries a reason and no score; show the reason rather than a blank.
      sw: wld(sp), ss: fmt(pct(pick(sp, ['score'])), 1),
      sb: sp.skipped ? ('skipped: ' + sp.skipped)
                     : (sp.baselineIteration === undefined ? '' : 'iter ' + sp.baselineIteration),
      cw: wld(c), cs: fmt(pct(pick(c, ['score'])), 1),
      cab: side(c.asA) + ' / ' + side(c.asB),
      of: of, ws: fmt(pick(r, ['wallSeconds', 'seconds'])), _flag: of > 0
    };
  }).reverse(), function (r) { return r._flag; });

  // recent iterations
  table('t-iters', [
    { t: 'iter', k: 'it' }, { t: 'timestamp', k: 'ts', l: 1 },
    { t: 'games', k: 'g' }, { t: 'positions', k: 'p' },
    { t: 'draw %', k: 'dr' }, { t: 'z=0 %', k: 'z0' },
    { t: 'policy end', k: 'pe' }, { t: 'value end', k: 've' },
    { t: 'H(target)', k: 'ht' }, { t: 'nonzero / legal', k: 'nzl' }, { t: 'top-tie %', k: 'tt' },
    { t: 'promoted', k: 'pr', l: 1 }, { t: 'gate', k: 'gs' }, { t: 'sec', k: 's' }
  ], rl.slice(-20).map(function (r, i) {
    var pr = pick(r, ['promoted', 'promote', 'didPromote']);
    return {
      it: iterOf(r, i), ts: pick(r, ['timestamp', 'ts', 'time'], ''),
      g: pick(r, ['games', 'gamesPlayed'], ''), p: pick(r, ['positions', 'numPositions'], ''),
      dr: fmt(pct(pick(r, ['drawRate', 'draw_rate'])), 1), z0: fmt(zeroShare(r), 1),
      pe: fmt(pick(r, ['trainPolicyEnd', 'policyLossEnd']), 4),
      ve: fmt(pick(r, ['trainValueEnd', 'valueLossEnd']), 4),
      // fmt() renders null as an empty cell, so an iteration finalized before
      // these fields existed shows blank -- a 0.0 in top-tie % would read as
      // "the target bug was fixed here", which for historical rows is a lie.
      ht: fmt(targetEntropy(r), 3), nzl: nzOverLegal(r), tt: fmt(topTiePct(r), 1),
      pr: pr === undefined ? '' : (pr ? 'yes' : 'no') +
          (pick(r, ['promoteReason']) ? ' (' + pick(r, ['promoteReason']) + ')' : ''),
      gs: fmt(pct(pick(r, ['gateScore', 'evalScore', 'gate'])), 1),
      s: fmt(pick(r, ['seconds', 'wallSeconds']), 0)
    };
  }).reverse());

  var n = d.notes || {};
  var parts = ['runlog ' + rl.length + (n.runlog ? ' (' + n.runlog + ')' : ''),
               'timeline ' + tl.length + (n.timeline ? ' (' + n.timeline + ')' : '')];
  document.getElementById('counts').textContent = '\\u00b7 ' + parts.join('  \\u00b7  ');
  document.getElementById('updated').textContent = 'last updated ' + new Date().toLocaleTimeString();
}

var timer = null;
function load() {
  fetch('data.json', { cache: 'no-store' })
    .then(function (r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
    .then(function (d) { document.getElementById('err').textContent = ''; render(d); })
    .catch(function (e) {
      // Keep the last good render on screen; report the failure beside it.
      document.getElementById('err').textContent =
        'fetch failed at ' + new Date().toLocaleTimeString() + ': ' + e.message;
    });
}
function schedule() {
  if (timer) clearInterval(timer);
  var s = Math.max(5, +document.getElementById('every').value || REFRESH);
  if (document.getElementById('auto').checked) timer = setInterval(load, s * 1000);
}
document.getElementById('refresh').onclick = load;
document.getElementById('auto').onchange = schedule;
document.getElementById('every').onchange = schedule;
document.getElementById('every').value = REFRESH;
load();
schedule();
</script>
</body></html>
"""


# --------------------------------------------------------------------- server

class Handler(BaseHTTPRequestHandler):
    server_version = "training-monitor"
    sys_version = ""

    def _send(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        try:
            if path in ("/", "/index.html"):
                self._send(PAGE.replace("__REFRESH__", str(REFRESH_SECONDS)).encode("utf-8"),
                           "text/html; charset=utf-8")
            elif path in ("/data.json", "/data"):
                self._send(json.dumps(payload()).encode("utf-8"),
                           "application/json; charset=utf-8")
            else:
                self.send_error(404, "not found")
        except BrokenPipeError:
            pass

    def log_message(self, fmt, *args):
        print("%s %s" % (self.log_date_time_string(), fmt % args), flush=True)


def main():
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print("training monitor on http://%s:%d  (refresh %ds)" % (HOST, PORT, REFRESH_SECONDS), flush=True)
    print("reading %s and %s" % (RUNLOG, TIMELINE), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
