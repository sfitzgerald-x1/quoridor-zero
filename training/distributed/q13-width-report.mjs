// Q13 report: which root width is tuned for a 256-simulation budget.
//
// Every arm plays the SAME weights at the SAME sims against the SAME opponent
// (maxConsidered 6, the incumbent that production self-play runs), so the Elo
// column is directly "what switching the width would buy" and the arms are
// rankable against each other through their common opponent.
//
// The column that carries the hypothesis is sims/child = sims / maxConsidered.
// Q10's two winners both sat at 21.3 (128/6 and 512/24); if that is the real
// invariant, the peak here is at 12 and not at 24.
import fs from 'fs';

const dir = process.argv[2];
const SIMS = 256;
const BASE_MAXC = 6;
const ARMS = [12, 24, 48];

const m = await import('./a2-lib.mjs');

const rows = [];
for (const maxc of ARMS) {
  const tag = `w${SIMS}-m${maxc}`;
  const s = []; let aw = 0, bw = 0, draws = 0;
  for (const f of fs.readdirSync(dir).filter(x => x.startsWith(tag + '-w') && x.endsWith('.jsonl'))) {
    for (const l of fs.readFileSync(dir + '/' + f, 'utf8').split('\n')) {
      const t = l.trim(); if (!t) continue;
      const r = JSON.parse(t);
      s.push(r.pairScore);
      for (const x of [r.aAsFirst, r.aAsSecond]) {
        if (x === 1) aw++; else if (x === 0) bw++; else draws++;
      }
    }
  }
  rows.push({ maxc, s, aw, bw, draws, st: s.length ? m.pairedMatchStats(s) : null });
}

console.log(`\n=== Q13: root width at ${SIMS} sims, each vs the incumbent maxConsidered=${BASE_MAXC} ===`);
console.log('(same pool-iter-085 weights on both sides; only maxConsidered differs)\n');
console.log('maxc   sims/child   record     Elo vs maxc6        CI            pairs');
for (const r of rows) {
  const spc = (SIMS / r.maxc).toFixed(1);
  if (!r.st) { console.log(String(r.maxc).padStart(4) + '   ' + spc.padStart(10) + '    (not finished)'); continue; }
  console.log(
    String(r.maxc).padStart(4) + '   ' + spc.padStart(10) + '   ' +
    String(r.aw + '-' + r.bw).padStart(8) + '   ' +
    String(r.st.eloDelta.toFixed(1)).padStart(12) + '   [' +
    r.st.eloCi95[0].toFixed(0) + ', ' + r.st.eloCi95[1].toFixed(0) + ']' +
    (r.st.significant ? ' SIG' : '').padEnd(5) + '   ' +
    String(r.s.length).padStart(5));
}

console.log('\nAnchors from Q10 (same instrument, other budgets):');
console.log('  128 sims: maxc 24 vs 6 = -129 [-180,-82] SIG   (24 -> 5.3 sims/child)');
console.log('  512 sims: maxc 24 vs 6 = +154 [76,250] SIG     (24 -> 21.3 sims/child)');
console.log('  512 sims: maxc 68 vs 6 = +104 [34,184] SIG     (68 -> 7.5 sims/child)');

// Pre-registered reading. Written before the run so the outcome cannot pick it.
const done = rows.filter(r => r.st);
if (done.length === ARMS.length) {
  const best = done.reduce((a, b) => (b.st.eloDelta > a.st.eloDelta ? b : a));
  const m12 = done.find(r => r.maxc === 12), m24 = done.find(r => r.maxc === 24);
  console.log('\nPRE-REGISTERED READING');
  console.log(`  best arm: maxc ${best.maxc} at ${best.st.eloDelta.toFixed(1)} Elo`);
  if (best.st.eloDelta <= 0 && best.st.eloCi95[1] < 0)
    console.log('  => CONFIRMED-NARROW: 256 is still budget-starved; maxc 6 stays. The 128 regime' +
                '\n     extends further than the sign flip suggested, and the crossover is above 256.');
  else if (best.maxc === 12 && m12.st.eloDelta > m24.st.eloDelta)
    console.log('  => CONFIRMED sims/child~21: the peak tracks the budget linearly (128->6, 256->12,' +
                '\n     512->24). Width should be SCALED with sims, not held at a constant.');
  else if (best.maxc >= 24)
    console.log('  => REFUTED toward wide: the optimum does not scale linearly with the budget;' +
                '\n     24 is good at both 256 and 512, so it is closer to an absolute preference.');
  else
    console.log('  => MIXED: peak is interior but not where the linear rule put it; report the curve.');
  console.log('  NOTE: an arm whose CI spans 0 has not resolved -- rank on it only with that caveat.');
}
