// The fork must be the original when the lifeline is off, and must do exactly one thing
// when it is on.
//
//   node distributed/lifeline-search.test.mjs
//
// A forked search that has drifted from the engine's reports a difference that is really
// the drift, and it reports it in the units the experiment cares about -- blunders and
// Elo -- so it would be believed. This file exists so that cannot happen: the fork and
// the engine's own gumbelRootSearch are run over the SAME engine-generated states with
// the SAME seeded RNG, and required to agree byte for byte with the lifeline off.
//
// Every state is engine-produced (random self-play with the uniform stub). Hand-built
// positions are illegal states in this game -- the campaign has paid for that once.
import { lifelineRootSearch } from './lifeline-search.mjs';

const eng = await import('../../js/normal-duel-engine.mjs');
const search = await import('../../js/normal-duel-gumbel-search.mjs');
const { createLcg32 } = await import('../../js/lcg32.mjs');

const CONFIG = {
  ruleset: 'normal-duel-v1', rows: 9, columns: 9,
  start: { A: { r: 8, c: 4 }, B: { r: 0, c: 4 } },
  goalRows: { A: 0, B: 8 }, initialStock: { A: 10, B: 10 },
  jumpRule: 'permissive-adjacent-exit-v1', repetitionThreshold: 3, plyCap: 200,
  firstPlayer: 'A',
};
const checked = eng.validateConfig(CONFIG);

let failures = 0;
const check = (name, got, want) => {
  const ok = JSON.stringify(got) === JSON.stringify(want);
  if (ok) console.log(`ok   ${name}`);
  else { failures += 1; console.log(`FAIL ${name}\n       got  ${JSON.stringify(got)}\n       want ${JSON.stringify(want)}`); }
};

// --- states, from the engine ----------------------------------------------------------
const FAST = process.env.Q0_FAST === '1';
function harvest(nGames, seed0) {
  const out = [];
  for (let g = 0; g < nGames; g += 1) {
    const game = search.selfPlayGame({ config: checked, simulations: 8, maxConsidered: 6, seed: (seed0 + g) >>> 0 });
    let st = eng.createInitialState(checked);
    for (const ply of game.plies) {
      if (st.ply >= 6) out.push(st);
      st = eng.applyAction(checked, st, eng.decodeAction(checked, ply.actionCode));
    }
  }
  return out;
}
const states = harvest(FAST ? 4 : 14, 61000);
check('harvested states from engine self-play', states.length > 40, true);

// A deterministic, position-dependent evaluator. Not the uniform stub: with a flat policy
// every candidate ties, the lifeline's protected move is whatever tie-breaks first, and
// the comparison below would pass for the wrong reason.
function makeEvaluate(salt) {
  return (cfg, state) => {
    const legal = eng.legalActionCodes(cfg, state);
    const policy = new Float32Array(209);
    let sum = 0;
    for (const code of legal) {
      const h = Math.imul((state.positionKey.length * 2654435761) ^ (code + salt), 2246822519) >>> 0;
      const w = 0.05 + (h % 1000) / 1000;
      policy[code] = w; sum += w;
    }
    for (const code of legal) policy[code] /= sum;
    const hv = Math.imul(state.positionKey.length ^ salt, 2654435761) >>> 0;
    return { policy, value: ((hv % 2000) / 1000) - 1 };
  };
}

// --- 1. OFF IS THE ORIGINAL, proven against the engine's own search ---------------------
{
  let compared = 0, identical = 0;
  for (const st of states) {
    for (const sims of [16, 64, 128]) {
      const mine = lifelineRootSearch({
        config: checked, state: st, evaluate: makeEvaluate(7),
        simulations: sims, maxConsidered: 6, random: createLcg32(12345), lifeline: false,
      });
      const theirs = search.gumbelRootSearch({
        config: checked, state: st, evaluate: makeEvaluate(7),
        simulations: sims, maxConsidered: 6, random: createLcg32(12345),
      });
      compared += 1;
      const same = mine.actionCode === theirs.actionCode
        && JSON.stringify([...mine.visitCounts].sort()) === JSON.stringify([...theirs.visitCounts].sort())
        && JSON.stringify(Array.from(mine.improvedPolicy)) === JSON.stringify(Array.from(theirs.improvedPolicy));
      if (same) identical += 1;
    }
  }
  check(`the fork reproduces the engine's search exactly with the lifeline off (${compared} comparisons)`,
        identical === compared, true);
}

// --- 2. WHERE the raw-policy choice is actually lost -----------------------------------
// The first draft of this file asserted "the lifeline changes at least some decisions".
// It does not, and that is the finding rather than a bug: score = gumbel + log(policy),
// so the policy argmax carries the largest logit into every ranking and at
// maxConsidered=6 it is essentially never cut. If the argmax is never evicted, eviction
// cannot be the mechanism behind P0's blunders -- and a lifeline against eviction cannot
// repair them. The decomposition below is what the probe actually measures.
{
  let n = 0, notConsidered = 0, evicted = 0, survivedLost = 0, won = 0;
  for (const st of states) {
    const r = lifelineRootSearch({ config: checked, state: st, evaluate: makeEvaluate(3),
      simulations: 64, maxConsidered: 6, random: createLcg32(999), diagnose: true });
    const d = r.diagnostics; n += 1;
    if (!d.argmaxConsidered) notConsidered += 1;
    else if (d.argmaxEvicted) evicted += 1;
    else if (d.argmaxWon) won += 1;
    else survivedLost += 1;
  }
  check('every root decision falls into exactly one bucket',
        notConsidered + evicted + survivedLost + won, n);
  // NO RATE IS ASSERTED HERE. This evaluator's policy is near-flat by construction, and
  // a flat policy gives the argmax almost no logit advantage, so these proportions say
  // nothing about a trained net -- they would only pin the fixture. The production
  // decomposition is measured by distributed/q0-mechanism.mjs against a served checkpoint.
  // What IS structural, and is asserted: the buckets partition the decisions, and the
  // lifeline zeroes exactly one of them.
  check('some decision is lost before the final ranking (the probe has something to measure)',
        notConsidered + evicted > 0, true);
  console.log(`     (of ${n}: not-considered ${notConsidered}, evicted ${evicted}, `
            + `survived-but-lost ${survivedLost}, won ${won})`);
  // With the lifeline on, the buckets must be unchanged except that evicted goes to zero
  // -- it is the only thing this fork touches.
  let evictedOn = 0;
  for (const st of states) {
    const r = lifelineRootSearch({ config: checked, state: st, evaluate: makeEvaluate(3),
      simulations: 64, maxConsidered: 6, random: createLcg32(999), lifeline: true, diagnose: true });
    if (r.diagnostics.argmaxEvicted) evictedOn += 1;
  }
  check('the lifeline drives evictions to zero (its whole job)', evictedOn, 0);
  // And the sting in the tail, measured above: driving evictions to zero changed NO final
  // decision on this fixture. A move rescued from a halving cut still has to win the last
  // comparison, and it did not. That is why Q0's readout is the decomposition rather than
  // a lifeline match -- a lifeline can only repair the `evicted` bucket, and only when the
  // rescued move would then go on to win.
}

// --- 3. it cannot win by fiat -----------------------------------------------------------
// The final cut to a single survivor is untouched, so a protected move that ranks last on
// score + sigma(q) at the end must still lose. If the lifeline ever forced a win it would
// be a policy-argmax player wearing a search's name.
{
  let forced = 0;
  for (const st of states.slice(0, FAST ? 10 : 40)) {
    const ev = makeEvaluate(5);
    const on = lifelineRootSearch({ config: checked, state: st, evaluate: ev,
      simulations: 64, maxConsidered: 6, random: createLcg32(4242), lifeline: true });
    const e = ev(checked, st);
    let best = -Infinity, argmax = -1;
    for (const code of eng.legalActionCodes(checked, st)) if (e.policy[code] > best) { best = e.policy[code]; argmax = code; }
    if (on.actionCode === argmax) forced += 1;
  }
  check('the protected move does not always win (the last cut is real)',
        forced < (FAST ? 10 : 40), true);
}

console.log(failures === 0 ? '\nall ok' : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
