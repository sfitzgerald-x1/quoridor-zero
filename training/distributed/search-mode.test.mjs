// The knob must select a genuinely different search, and the default must not move.
//
//   node distributed/search-mode.test.mjs
//
// Asserting "the flag is wired" is not enough here: the two searches share a signature
// and both return an actionCode, so a selector that silently returned the same
// implementation twice would pass every shape check while reproducing the bug this file
// exists to prevent. The discriminator is WORK DONE -- distinct network evaluations, and
// the depth the search reports.
import { loadSearch, SEARCH_MODES } from './search-mode.mjs';

const eng = await import('../../js/normal-duel-engine.mjs');
const gumbelMod = await import('../../js/normal-duel-gumbel-search.mjs');
const { createLcg32 } = await import('../../js/lcg32.mjs');
const { A2_CONFIG } = await import('./a2-lib.mjs');
const checked = eng.validateConfig(A2_CONFIG);

let failures = 0;
const check = (n, ok) => { if (ok) console.log(`ok   ${n}`); else { failures += 1; console.log(`FAIL ${n}`); } };

function makeEval(seen) {
  return (cfg, state) => {
    seen.add(state.positionKey + '|' + state.ply);
    const legal = eng.legalActionCodes(cfg, state);
    const policy = new Float32Array(209); let sum = 0;
    for (const c of legal) {
      const h = Math.imul((state.positionKey.length * 2654435761) ^ (c + 11), 2246822519) >>> 0;
      const w = 0.05 + (h % 1000) / 1000; policy[c] = w; sum += w;
    }
    for (const c of legal) policy[c] /= sum;
    const hv = Math.imul(state.positionKey.length ^ 5, 2654435761) >>> 0;
    return { policy, value: ((hv % 2000) / 1000) - 1 };
  };
}

// Engine-generated states, never hand-built.
const states = [];
{
  const game = gumbelMod.selfPlayGame({ config: checked, simulations: 8, maxConsidered: 6, seed: 8123 });
  let st = eng.createInitialState(checked);
  for (const ply of game.plies) { if (st.ply >= 8) states.push(st); st = eng.applyAction(checked, st, eng.decodeAction(checked, ply.actionCode)); }
}
check('harvested engine states', states.length > 10);
const sample = states.slice(0, 12);

const G = await loadSearch('gumbel');
const P = await loadSearch('puct');

// --- 1. the default is the incumbent, exactly -----------------------------------------
{
  let identical = 0;
  for (const st of sample) {
    const mine = G.run({ config: checked, state: st, evaluate: makeEval(new Set()),
      simulations: 128, maxConsidered: 6, random: createLcg32(77) });
    const theirs = gumbelMod.gumbelRootSearch({ config: checked, state: st, evaluate: makeEval(new Set()),
      simulations: 128, maxConsidered: 6, random: createLcg32(77) });
    if (mine.actionCode === theirs.actionCode
      && JSON.stringify(Array.from(mine.improvedPolicy)) === JSON.stringify(Array.from(theirs.improvedPolicy))) identical += 1;
  }
  check('gumbel mode is byte-identical to calling the engine directly', identical === sample.length);
  check('the default mode is gumbel', (await loadSearch()).mode === 'gumbel');
}

// --- 2. puct does strictly more work, and it is a TREE ---------------------------------
{
  const gSeen = new Set(), pSeen = new Set();
  let gDepth = 0, pDepth = 0;
  for (const st of sample) {
    G.run({ config: checked, state: st, evaluate: makeEval(gSeen), simulations: 128, maxConsidered: 6, random: createLcg32(31) });
    const pr = P.run({ config: checked, state: st, evaluate: makeEval(pSeen), simulations: 128, maxConsidered: 6, random: createLcg32(31) });
    pDepth = Math.max(pDepth, pr.maxDepthReached ?? 0);
  }
  check('puct evaluates far more distinct states than gumbel', pSeen.size > gSeen.size * 3);
  // The structural claim, not a proxy for it: gumbel reports no depth beyond the root's
  // children; puct descends.
  check('puct reports a depth beyond one ply', pDepth > 1);
  console.log(`     (gumbel ${gSeen.size} distinct evals, puct ${pSeen.size}, puct maxDepth ${pDepth})`);
}

// --- 3. sims is inert for gumbel and live for puct -------------------------------------
// The measurement that started this: if a future change makes gumbel scale, or puct stop
// scaling, that is a different search than the one these results were read on.
{
  const cnt = async (s, sims) => { const seen = new Set();
    for (const st of sample) s.run({ config: checked, state: st, evaluate: makeEval(seen), simulations: sims, maxConsidered: 6, random: createLcg32(9) });
    return seen.size; };
  const g8 = await cnt(G, 8), g512 = await cnt(G, 512);
  const p8 = await cnt(P, 8), p128 = await cnt(P, 128);
  check('gumbel does the same work at 8 and 512 sims (the inert knob)', g8 === g512);
  check('puct does more work at 128 than at 8 sims (the live knob)', p128 > p8 * 2);
  console.log(`     (gumbel ${g8} -> ${g512}; puct ${p8} -> ${p128})`);
}

// --- 3b. the native tree, when a built wasm is reachable --------------------------------
// Run the native checks when the repository's WASM candidate has been built.
{
  let W = null;
  try { W = await loadSearch('wasm-puct'); } catch { /* no wasm here */ }
  if (!W) {
    console.log('ok   (no built wasm on this host -- native-tree checks skipped, not failed)');
  } else {
    check('the native tree exposes an ASYNC pump', W.needsAsync === true && typeof W.runAsync === 'function');
    let evals = 0;
    const st = sample[0];
    const res = await W.runAsync({ config: checked, state: st, simulations: 64, maxConsidered: 6,
      seed: 4242, cPuct: 1.4,
      evaluateAsync: async (features, mask, policyOut) => {
        evals += 1;
        if (features.length !== 810) throw new Error('bad feature length');
        let n = 0;
        for (let c = 0; c < 209; c += 1) { policyOut[c] = mask[c] > 0 ? 1 : 0; if (mask[c] > 0) n += 1; }
        for (let c = 0; c < 209; c += 1) policyOut[c] /= n;
        return 0.0;
      } });
    check('it returns a legal action', eng.legalActionCodes(checked, st).includes(res.actionCode));
    // ONE evaluation per simulation. The JS reference under the harness's replay loop made
    // roughly four times this, because each replay round explores a tree built on
    // not-yet-cached values and touches states the converged tree never visits.
    check('it evaluates about once per simulation, not several times',
          evals <= 70 && evals >= 60);
    console.log(`     (native tree: ${evals} evaluations for 64 simulations)`);
  }
}

// --- 4. refusals -----------------------------------------------------------------------
{
  let threw = false;
  try { await loadSearch('mcts'); } catch { threw = true; }
  check('an unknown mode is refused, not silently defaulted', threw);
  check('both modes describe themselves for the runlog',
        G.describe(512, 6).includes('INERT') && P.describe(512, 6).includes('tree'));
}

console.log(failures === 0 ? '\nall ok' : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
