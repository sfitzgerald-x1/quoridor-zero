// Opening-book rotation: off is off, on varies per iteration, and BOTH workers agree.
//
// Run: node distributed/book-rotation.test.mjs
//
// The opening index was (INDEX * GAMES + g) -- shard and game only, no iteration term --
// so every iteration of a run drew the SAME roots in the SAME order. With 200 openings
// and 1216 games that is 200 neighbourhoods explored 6x each, iteration 1 through 30, for
// the whole campaign. It also capped any book at the 1216 openings the index can reach,
// so widening the book alone leaves the surplus unused.
//
// Both helpers are EXTRACTED VERBATIM from the two workers and compared to each other:
// they document that game g of a shard uses the same opening as game g of the other path,
// and that parity is why either can serve as a reference for the other. A rotation that
// diverged between them would break it silently.
import { openingBook } from '../paths.mjs';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const grab = (f) => {
  const src = readFileSync(join(HERE, f), 'utf8');
  const m = src.match(/const BOOK_ROTATE = [\s\S]*?\n}\n/);
  if (!m) { console.error(`FAIL: could not extract the rotation helper from ${f}`); process.exit(1); }
  return m[0];
};
const A = grab('batched-selfplay.mjs');
const B = grab('cluster-selfplay.mjs');

let failures = 0;
const check = (label, got, want) => {
  if (JSON.stringify(got) !== JSON.stringify(want)) {
    console.log(`FAIL ${label}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`); failures += 1;
  } else console.log(`ok   ${label}`);
};

// --- the two workers must be byte-identical here -------------------------------------
check('both workers carry the same rotation helper', A === B, true);

function rot(block, { seedBase, on }) {
  const env = on ? "'1'" : 'undefined';
  return eval(`(() => { const process = { env: { BOOK_ROTATE: ${env} } };
    const SEED_BASE = ${seedBase};
    ${block}
    return bookRotation; })()`);
}

// --- 1. OFF is off, unconditionally --------------------------------------------------
{
  const f = rot(A, { seedBase: 500001, on: false });
  check('unset -> rotation 0 (bit-identical to before)', [f(200), f(4000)], [0, 0]);
}

// --- 2. ON varies per ITERATION ------------------------------------------------------
// SEED_BASE is ITER*1000000 + 500001. A bare `+ SEED_BASE` would rotate by ZERO for any
// book size dividing 1000000 -- 2000 and 4000 both do -- which is why it is hashed.
{
  const seeds = [1, 2, 3, 10, 29, 30].map((it) => it * 1000000 + 500001);
  for (const size of [2000, 4000]) {
    const rots = seeds.map((s) => rot(A, { seedBase: s, on: true })(size));
    check(`size ${size}: rotation differs across iterations`, new Set(rots).size > 1, true);
    check(`size ${size}: a bare += would have given all-zero`, seeds.map((s) => s % size).every((x) => x === 500001 % size), true);
    check(`size ${size}: every rotation is in range`, rots.every((r) => Number.isInteger(r) && r >= 0 && r < size), true);
  }
}

// --- 3. the point of it: a 4000 book becomes reachable -------------------------------
// Without rotation the index tops out at INDEX*GAMES+g = 1215, so 2784 of 4000 openings
// are never drawn no matter how many iterations run.
{
  const SIZE = 4000, SHARDS = 38, GAMES = 32;
  const reach = (on) => {
    const seen = new Set();
    for (let it = 1; it <= 30; it += 1) {
      const r = rot(A, { seedBase: it * 1000000 + 500001, on })(SIZE);
      for (let i = 0; i < SHARDS; i += 1)
        for (let g = 0; g < GAMES; g += 1) seen.add((r + i * GAMES + g) % SIZE);
    }
    return seen.size;
  };
  const off = reach(false), on = reach(true);
  check('without rotation, only 1216 of 4000 roots are ever drawn', off, 1216);
  check('with rotation, the whole book is reachable', on > 3000, true);
  console.log(`     (30 iterations reach ${off} roots off, ${on} on)`);
}

// --- 4. the rotation is actually WIRED into the opening index ------------------------
// Computing a rotation and then indexing without it leaves every check above green while
// the book behaves exactly as before -- the same failure mode that let playout-cap
// randomisation pass its suite and do nothing for 18 GPU-hours.
{
  const bs = readFileSync(join(HERE, 'batched-selfplay.mjs'), 'utf8');
  const cs = readFileSync(join(HERE, 'cluster-selfplay.mjs'), 'utf8');
  check('batched-selfplay indexes with the rotation',
        /openings\[\(BOOK_ROT \+ INDEX \* GAMES \+ g\) % book\.openings\.length\]/.test(bs), true);
  check('cluster-selfplay indexes with the rotation',
        /openings\[\(bookRotation\(book\.openings\.length\) \+ INDEX \* GAMES \+ g\) % book\.openings\.length\]/.test(cs), true);
  check('no un-rotated index survives in either worker',
        /openings\[\(INDEX \* GAMES \+ g\)/.test(bs) || /openings\[\(INDEX \* GAMES \+ g\)/.test(cs), false);
  check('the shard stats stamp the book size and rotation',
        /bookSize: book\.openings\.length, bookRotation: BOOK_ROT/.test(bs), true);
}

// --- 5. the book FILENAME is a knob, and the default is unchanged --------------------
// A hardcoded filename made the book unwidenable: book4000.json could be generated,
// staged and sha-verified on the shared volume and still never opened. Staged-but-not-wired is the
// recurring failure here -- SIMS_HI, the worker files, and this.
{
  const bs = readFileSync(join(HERE, 'batched-selfplay.mjs'), 'utf8');
  const cs = readFileSync(join(HERE, 'cluster-selfplay.mjs'), 'utf8');
  for (const [name, src] of [['batched-selfplay', bs], ['cluster-selfplay', cs]]) {
    check(`${name} reads BOOK_FILE, not a literal`,
          /readFileSync\(BOOK_FILE/.test(src), true);
    check(`${name} defaults to the repository opening book`,
          /const BOOK_FILE = process\.env\.BOOK_FILE \|\| openingBook/.test(src), true);
    check(`${name} has no hardcoded book200 path left`,
          /\$\{ROOT\}\/book200\.json/.test(src), false);
  }
  check('the shard stats stamp which book was used', /bookFile: BOOK_FILE/.test(bs), true);
}

if (failures) { console.log(`\nFAIL (${failures})`); process.exit(1); }
console.log('\nall book-rotation checks passed');
