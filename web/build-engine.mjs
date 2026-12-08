// Rebuild the search engine (../rust/normal-duel-wasm) to WebAssembly, into engine/, and record it in
// engine/BUILT.json.
//   npm run engine
// Needs Rust with the wasm32-unknown-unknown target and wasm-bindgen-cli 0.2.126, as the repository README
// describes. It runs the same two commands as ../scripts/build-normal-duel-wasm.mjs, in a target folder of
// its own, with one difference: a release build keeps the full path of every source file that can panic,
// which would publish the folders of whoever built it. So the compiler is told to write neutral names in
// their place (--remap-path-prefix), and afterwards the files are searched for those folders and for any
// home folder at all: the build fails if one is found.
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

const HERE = path.dirname(fileURLToPath(import.meta.url)), REPO = path.resolve(HERE, '..');
const WASM_BINDGEN_VERSION = '0.2.126';
const TARGET = path.join(REPO, 'rust/target/web-engine');
const INPUT = path.join(TARGET, 'wasm32-unknown-unknown/release/quoridor_zero_normal_duel_wasm.wasm');
const OUTPUT = path.join(TARGET, 'wasm-bindgen');
const HOME = homedir(), CARGO_HOME = process.env.CARGO_HOME || path.join(HOME, '.cargo'), RUSTUP_HOME = process.env.RUSTUP_HOME || path.join(HOME, '.rustup');
const exe = process.platform === 'win32' ? 'wasm-bindgen.exe' : 'wasm-bindgen';
const WASM_BINDGEN = process.env.WASM_BINDGEN_BIN?.trim() || (existsSync(path.join(CARGO_HOME, 'bin', exe)) ? path.join(CARGO_HOME, 'bin', exe) : exe);

function run(command, args, env) {
  const r = spawnSync(command, args, { cwd: REPO, encoding: 'utf8', env: { ...process.env, ...env }, stdio: ['ignore', 'pipe', 'inherit'] });
  if (r.error) throw new Error(`${command} could not start: ${r.error.message}`);
  if (r.status !== 0) throw new Error(`${command} ${args.join(' ')} failed (exit ${r.status})`);
  return r.stdout.trim();
}
const sha = (file) => createHash('sha256').update(readFileSync(file)).digest('hex');

const bindgen = run(WASM_BINDGEN, ['--version']);
if (bindgen !== `wasm-bindgen ${WASM_BINDGEN_VERSION}`) throw new Error(`needs wasm-bindgen ${WASM_BINDGEN_VERSION}, found ${bindgen || 'none'}`);
const rustc = run('rustc', ['--version']);

// The commit whose rust/ is being built. A tree with changes under rust/ is not that commit, and is refused.
let commit = process.env.ENGINE_COMMIT?.trim();
if (!commit) {
  if (run('git', ['status', '--porcelain', '--', 'rust'])) throw new Error('rust/ has uncommitted changes: commit them first, so BUILT.json can name what was built');
  commit = run('git', ['rev-parse', 'HEAD']);
}
if (!/^[0-9a-f]{40}$/.test(commit)) throw new Error(`not a commit: ${commit}`);

// The most general folder first: where two match, the compiler takes the one given last.
const remaps = [[HOME, '/_'], [RUSTUP_HOME, '/rustup'], [CARGO_HOME, '/cargo'], [REPO, '/quoridor-zero']];
const flags = [process.env.RUSTFLAGS || '', ...remaps.map(([from, to]) => `--remap-path-prefix=${from}=${to}`)].join(' ').trim();
run('cargo', ['build', '--manifest-path', 'rust/Cargo.toml', '--package', 'quoridor-zero-normal-duel-wasm', '--release', '--target', 'wasm32-unknown-unknown', '--locked'],
  { RUSTFLAGS: flags, CARGO_TARGET_DIR: TARGET });
mkdirSync(OUTPUT, { recursive: true });
run(WASM_BINDGEN, ['--target', 'web', '--out-dir', OUTPUT, '--out-name', 'quoridor_zero_normal_duel', INPUT]);

const built = [['quoridor_zero_normal_duel.js', 'normal-duel-wasm.mjs'], ['quoridor_zero_normal_duel_bg.wasm', 'normal-duel-wasm_bg.wasm']];
const banned = [...new Set([...remaps.map(([from]) => from), '/Users/', '/home/', '/root/', ':\\Users\\'])];
for (const [from] of built) {
  const bytes = readFileSync(path.join(OUTPUT, from)).toString('latin1');
  for (const b of banned) if (bytes.includes(b)) throw new Error(`${from} contains the path "${b}": not copied. The path remapping above has missed a folder.`);
}
for (const [from, to] of built) copyFileSync(path.join(OUTPUT, from), path.join(HERE, 'engine', to));

writeFileSync(path.join(HERE, 'engine/BUILT.json'), JSON.stringify({
  what: 'The search engine as WebAssembly, built from rust/normal-duel-wasm in this repository by web/build-engine.mjs. Do not edit by hand.',
  builtFromCommit: commit,
  builtWith: { rustc, wasmBindgen: bindgen },
  rebuild: 'From web/: npm run engine (needs Rust with the wasm32-unknown-unknown target and wasm-bindgen-cli 0.2.126, as the repository README describes). Rebuild whenever rust/ changes. The build of the page (build.mjs) refuses engine files whose sha256 is not the one written here.',
  files: Object.fromEntries(built.map(([, to]) => [to, sha(path.join(HERE, 'engine', to))]))
}, null, 2) + '\n');
console.log(`engine/ rebuilt from ${commit.slice(0, 12)} with ${rustc}; no local path in it`);
