// Playout-cap randomisation: what it selects, and that OFF is off.
//
// Run: node distributed/playout-cap.test.mjs
//
// The selector is EXTRACTED VERBATIM from batched-selfplay.mjs between its QZ_PCR
// markers and evaluated here, never retyped. the historical option-forwarding test was
// written with a retyped copy and a mutation of the shipping code left it green.
//
// What matters about this knob is not the arithmetic, it is that a corpus written with
// it on is HONESTLY DIFFERENT and a corpus written with it off is BIT-IDENTICAL to
// before. Section 5c's whole design rests on D1 and D2 differing in exactly one thing.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const src = readFileSync(join(HERE, 'batched-selfplay.mjs'), 'utf8');
const m = src.match(/\/\/ QZ_PCR_BEGIN[^\n]*\n([\s\S]*?)\/\/ QZ_PCR_END/);
if (!m) { console.error('FAIL: could not extract the PCR block; markers drifted'); process.exit(1); }
const BLOCK = m[1];
if (!/shardIsDeep/.test(BLOCK)) { console.error('FAIL: extracted block has no selector'); process.exit(1); }

let failures = 0;
const check = (label, got, want) => {
  const ok = JSON.stringify(got) === JSON.stringify(want);
  if (!ok) { console.log(`FAIL ${label}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`); failures += 1; }
  else console.log(`ok   ${label}`);
};

// Evaluate the real block under a controlled env, and hand back its selector.
function selector(env) {
  const saved = { ...process.env };
  Object.assign(process.env, env);
  for (const k of ['SIMS_HI', 'SIMS_HI_FRACTION']) if (!(k in env)) delete process.env[k];
  // eslint-disable-next-line no-eval
  const fn = eval(`${BLOCK}; shardIsDeep`);
  process.env = saved;
  return fn;
}

// --- 1. OFF is off, and off must be unconditional -----------------------------------
{
  const f = selector({});
  const deep = Array.from({ length: 200 }, (_, i) => f(i)).filter(Boolean).length;
  check('SIMS_HI unset selects no shard', deep, 0);
  const g = selector({ SIMS_HI_FRACTION: '0.9' });
  check('a fraction alone, with no SIMS_HI, still selects none',
        Array.from({ length: 200 }, (_, i) => g(i)).filter(Boolean).length, 0);
  const h = selector({ SIMS_HI: '2048', SIMS_HI_FRACTION: '0' });
  check('fraction 0 selects none', Array.from({ length: 200 }, (_, i) => h(i)).filter(Boolean).length, 0);
}

// --- 2. the fraction is honoured, over the shard count we actually launch -----------
{
  const f = selector({ SIMS_HI: '2048', SIMS_HI_FRACTION: '0.25' });
  const n = 3800;                        // 100 iterations' worth of 38-shard fleets
  const deep = Array.from({ length: n }, (_, i) => f(i)).filter(Boolean).length;
  const frac = deep / n;
  check('~25% of shards over a large sample', frac > 0.22 && frac < 0.28, true);
  const fleet = Array.from({ length: 38 }, (_, i) => f(i)).filter(Boolean).length;
  console.log(`     (a single 38-shard fleet gets ${fleet} deep shards)`);
  check('a single fleet gets at least one deep shard', fleet >= 1, true);
  check('and is not all-deep', fleet < 38, true);
}

// --- 3. deterministic, so a rerun of a shard is the same depth -----------------------
{
  const f = selector({ SIMS_HI: '2048', SIMS_HI_FRACTION: '0.25' });
  const g = selector({ SIMS_HI: '2048', SIMS_HI_FRACTION: '0.25' });
  const a = Array.from({ length: 100 }, (_, i) => f(i));
  const b = Array.from({ length: 100 }, (_, i) => g(i));
  check('same INDEX, same answer across evaluations', a, b);
}

// --- 4. NOT a stride ----------------------------------------------------------------
// Openings are assigned by INDEX * GAMES, so a stride selector would correlate depth
// with a fixed slice of the opening book -- deep search always on the same positions.
{
  const f = selector({ SIMS_HI: '2048', SIMS_HI_FRACTION: '0.25' });
  const picked = Array.from({ length: 400 }, (_, i) => i).filter((i) => f(i));
  const gaps = picked.slice(1).map((x, i) => x - picked[i]);
  const distinct = new Set(gaps).size;
  check('selection is not evenly spaced (more than 2 distinct gaps)', distinct > 2, true);
  const mod4 = new Set(picked.map((x) => x % 4)).size;
  check('and does not collapse onto one residue class', mod4 > 1, true);
}

// --- 5. the hash is UNIFORM, not merely right-on-average -----------------------------
// The aggregate fraction at one threshold is a weak test: a hash whose low bits are
// rounding noise can still cross 0.25 about a quarter of the time while being badly
// non-uniform, and it was -- the first cut selected 13 of 38 where 9-10 was expected and
// the fraction case still passed once a stray `>>> 0` was in play. Bucket the raw hash
// instead: `% 1000` reads exactly the bits that float multiplication destroys.
{
  const raw = eval(`${BLOCK}
    (function (index) {
      let h = Math.imul(index + 1, 2654435761) >>> 0;
      h ^= h >>> 15; h = Math.imul(h, 2246822519) >>> 0; h ^= h >>> 13; h >>>= 0;
      return h % 1000;
    })`);
  const n = 10000, buckets = new Array(10).fill(0);
  for (let i = 0; i < n; i += 1) buckets[Math.floor(raw(i) / 100)] += 1;
  const expect = n / 10;
  const worst = Math.max(...buckets.map((b) => Math.abs(b - expect) / expect));
  check('every decile of the hash is within 15% of uniform', worst < 0.15, true);
  if (worst >= 0.15) console.log('     buckets:', buckets.join(' '));
}

// --- 6. the selection is actually WIRED to the driver --------------------------------
// M4: computing SIMS_THIS and then passing SIMS to the driver leaves every check above
// green while every shard runs shallow. The selector is worthless if nothing reads it.
{
  check('options.simulations reads SIMS_THIS', /simulations:\s*SIMS_THIS/.test(src), true);
  check('SIMS_THIS is derived from the selection', /const SIMS_THIS\s*=\s*DEEP\s*\?\s*SIMS_HI\s*:\s*SIMS/.test(src), true);
  check('the shard stats line stamps what ran', /simsThis:\s*SIMS_THIS/.test(src), true);
  check('and no stale `simulations: SIMS,` remains', /simulations:\s*SIMS,/.test(src), false);
}

if (failures) { console.log(`\nFAIL (${failures})`); process.exit(1); }
console.log('\nall playout-cap checks passed');
