// Q5's flag must follow the NET, not the seat, and must actually remove the search.
//
//   node distributed/q5-search-vs-prior.test.mjs
//
// The trap this pins: a pair is two games with the seats swapped. A policy-only flag
// keyed on the SEAT would give each net one searched game and one unsearched one, so the
// pair score would average away exactly the difference Q5 exists to measure -- and it
// would return a tidy ~0.500 that looks like a real null result.
import { repoRoot } from '../paths.mjs';
import { readFileSync } from 'node:fs';

const src = readFileSync(new URL('./ab-match.mjs', import.meta.url), 'utf8');
let failures = 0;
const check = (name, ok) => { if (ok) console.log(`ok   ${name}`); else { failures += 1; console.log(`FAIL ${name}`); } };

check('the policy-only branch keys on the moving NET, not the seat',
      /const policyOnly = mover === A \? POLICY_ONLY_A : POLICY_ONLY_B;/.test(src));
check('there is no seat-keyed variant left behind',
      !/moverIsA/.test(src));
check('the branch skips the search entirely (no gumbelRootSearch inside it)',
      /if \(policyOnly\) \{[\s\S]{0,600}?continue;\n    \}/.test(src)
      && !/if \(policyOnly\) \{[\s\S]{0,600}?gumbelRootSearch/.test(src));
check('it still advances the game and counts the ply',
      /if \(policyOnly\) \{[\s\S]{0,600}?applyAction[\s\S]{0,200}?plies \+= 1;/.test(src));
check('argmax is taken over LEGAL actions only',
      /if \(policyOnly\) \{[\s\S]{0,600}?legalActionCodes/.test(src));

// And the flags must be independent: setting one must not set the other.
const ENGINE_ROOT = repoRoot;
if (ENGINE_ROOT) {
  const eng = await import('../../js/normal-duel-engine.mjs');
  check('the engine loads (the harness this guards is runnable)', typeof eng.createInitialState === 'function');
}
check('the two flags are read from distinct arguments',
      /policy-only-a/.test(src) && /policy-only-b/.test(src));

// --- the searcher is a property of the PLAYER ------------------------------------------
// A single match-wide searcher cannot express "tree versus depth-1". With the same
// weights on both sides it is a net playing itself, and the tell is quiet: every pair
// splits exactly and both games of a pair run to the same ply count, which reads as a
// clean 0.500 null rather than as a broken experiment. Caught on live interim data.
check('the searcher is chosen per moving net, not once per match',
      /result = \(mover === A \? searcherA : searcherB\)\.run\(/.test(src));
check('there is no match-wide searcher left behind',
      !/^\s*const searcher = await loadSearch/m.test(src));
check('per-side overrides exist and fall back to --search',
      /search-a/.test(src) && /search-b/.test(src)
      && /const SEARCH_A = args\['search-a'\] \?\? SEARCH_BOTH;/.test(src));
check('both sides describe themselves in the summary',
      /searchA: searcherA\.describe/.test(src) && /searchB: searcherB\.describe/.test(src));

// --- sims is per side too ---------------------------------------------------------------
// A sims LADDER is a match between two budgets. A single match-wide value cannot express
// it, and the failure is silent in the same way the searcher's was: both sides get the
// same budget and the result reads as a clean tie.
check('sims is chosen per moving net', /const moverSims = mover === A \? SIMS_A : SIMS_B;/.test(src));
check('the search is run with the mover\'s budget, not the match-wide one',
      /simulations: moverSims,/.test(src) && !/simulations: SIMS,/.test(src));
check('the replay loop is bounded by the MOVER\'s budget',
      /for \(let round = 0; round < moverSims \+ 8; round \+= 1\)/.test(src));
check('per-side sims fall back to --sims', /Number\(args\['sims-a'\] \?\? SIMS\)/.test(src));
check('both budgets are recorded in the summary', /simsA: SIMS_A, simsB: SIMS_B/.test(src));

// --- root width is per side too, and the rule behind all four --------------------------
check('maxConsidered is chosen per moving net',
      /const moverMaxc = mover === A \? MAXC_A : MAXC_B;/.test(src));
check('both search paths use the mover\'s width, not the match-wide one',
      !/maxConsidered: MAXC,/.test(src) && (src.match(/maxConsidered: moverMaxc/g) || []).length === 2);
check('per-side width falls back to --maxc', /Number\(args\['maxc-a'\] \?\? MAXC\)/.test(src));
check('both widths are recorded in the summary', /maxConsideredA: MAXC_A, maxConsideredB: MAXC_B/.test(src));
check('the policy-only flags are RECORDED in the summary',
      /policyOnlyA: POLICY_ONLY_A, policyOnlyB: POLICY_ONLY_B/.test(src));
check('a search-free side is described as such, overriding its searcher name',
      /searchDescB: POLICY_ONLY_B \? 'raw policy argmax \(NO SEARCH\)'/.test(src));
check('the opening index is HASHED, not added',
      /mixSeed\(SEED_BASE \+ p\) % BOOK\.length/.test(src) && !/\(SEED_BASE \+ p\) % BOOK\.length/.test(src.replace(/mixSeed\(SEED_BASE \+ p\)/g, 'X')));
// A bare `(SEED_BASE + p) % BOOK.length` gives ZERO rotation whenever the worker
// stride is divisible by the book size. A run drew only 2 of 200 openings
// under that condition, confounding a width comparison by 60 Elo.
{
  // EXTRACTED VERBATIM from ab-match.mjs, never retyped -- the same rule
  // distributed/playout-cap.test.mjs states for its own selector. An inlined twin tests
  // itself: sabotaging the shipping mixSeed back to `return value >>> 0` (the original
  // 2-of-200 bug) left this whole suite green, because the check ran the copy.
  const block = src.match(/\/\/ QZ_MIXSEED_BEGIN[^\n]*\n([\s\S]*?)\/\/ QZ_MIXSEED_END/);
  if (!block) { console.error('FAIL: could not extract mixSeed; markers drifted'); process.exit(1); }
  const mixSeed = new Function(`${block[1]}; return mixSeed;`)();
  const seen = new Set();
  for (let i = 0; i < 64; i += 1) for (let p = 0; p < 2; p += 1) seen.add(mixSeed(330000000 + i * 10000 + p) % 200);
  check(`64 workers striding by 10000 draw many openings, not two (${seen.size} of 200)`, seen.size > 50);
}
check('batch width exists per side',
      /BATCH_A = Number\(args\['batch-a'\]/.test(src) && /BATCH_B = Number\(args\['batch-b'\]/.test(src));
check('virtual loss exists per side',
      /VLOSS_A = Number\(args\['vl-a'\]/.test(src) && /VLOSS_B = Number\(args\['vl-b'\]/.test(src));
check('batch and virtual loss are chosen per moving net',
      /moverBatch = mover === A \? BATCH_A : BATCH_B/.test(src)
      && /moverVloss = mover === A \? VLOSS_A : VLOSS_B/.test(src));
check('the batch settings are RECORDED in the summary',
      /batchA: BATCH_A, batchB: BATCH_B/.test(src)
      && /virtualLossA: VLOSS_A, virtualLossB: VLOSS_B/.test(src));
check('the search description carries them too',
      /describe\(SIMS_A, MAXC_A, CPUCT_A, BATCH_A, VLOSS_A\)/.test(src));
check('cPuct is chosen per moving net', /const moverCpuct = mover === A \? CPUCT_A : CPUCT_B;/.test(src));
check('no search call uses the match-wide cPuct', !/cPuct: CPUCT,/.test(src));
// The invariant, stated once: every PLAYER property is per side. If a fifth one is added
// match-wide, this is the check that should have caught it.
for (const [a, b] of [['SEARCH_A', 'SEARCH_B'], ['SIMS_A', 'SIMS_B'],
                      ['MAXC_A', 'MAXC_B'], ['POLICY_ONLY_A', 'POLICY_ONLY_B'],
                      ['CPUCT_A', 'CPUCT_B']]) {
  check(`player property ${a}/${b} exists per side`, src.includes(a) && src.includes(b));
}

console.log(failures === 0 ? '\nall ok' : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
