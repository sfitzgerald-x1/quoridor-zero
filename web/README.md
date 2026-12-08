# Play Quoridor Zero in the browser

The play page: the board, the rules engine, the search and the network, all running in the visitor's
browser. Nothing is evaluated on a server. It is the same game as [`play/`](../play), which runs the
network in PyTorch on your own machine; this one runs it with ONNX Runtime Web. The build is a folder
of plain files that any static host can serve, under any path.

## Build and run it locally

Needs Node 22 or newer. From this folder:

```sh
npm ci
npm run build      # writes dist/
npm run serve      # serves dist/ at http://127.0.0.1:8787/
```

The build needs no Rust and no Python. It:

- copies the page from `src/`;
- copies the rules engine (`../js/normal-duel-engine.mjs`), the root-width table and the network guard
  from the repository, and the search engine's WebAssembly from `engine/`;
- copies ONNX Runtime Web from `node_modules` (three builds: processor only, and two for WebGPU; one of
  them is over 25 MiB, which some hosts refuse for a single file, so it is written in two parts, which
  the page joins);
- fetches the published `weights.bin` from Hugging Face, checks its sha256, and writes it as half floats
  (8.9 MB), checking that file's sha256 too;
- writes `manifest.json`: every large file the page loads, with its size and sha256.

The large files are written under names that carry a checksum of their contents
(`model/weights.f16.<checksum>.bin`, `ort/<version>-<checksum>/`), and only those are meant to be cached
for long: a new build asks for new names, so a returning visitor is never handed an old file.

## Options of the build

All are empty unless given, after `--`: `npm run build -- --base /games/quoridor/`. An option the build
does not know, or a value it cannot use, stops it.

| option | what it does |
|---|---|
| `--base /some/path/` | The path the page will be served under (default `/`). The page is built into that folder of `dist/`, so `dist/` can be served as it is, and the headers file is written for that path. |
| `--canonical URL` | The page's own address, written as its canonical link and `og:url`. |
| `--site-name TEXT` | Written as `og:site_name`. |
| `--back-href URL --back-text TEXT` | A link above the title, back to wherever the page is linked from. Both or neither. |
| `--body-end FILE` | A file of HTML, put in just before `</body>` as it is: a host's own script, for one. It is TRUSTED: the build neither escapes nor checks it, and whatever it holds runs as part of the page. Give it only a file you wrote. |

With none of them the page names no site and loads nothing from anywhere but its own folder. The
values of the other options are escaped where they are written into the page, and no character in
them has a special meaning to the build. `npm test` at the top of the repository checks this
(`tests/web-page.test.mjs`), without building anything.

## Hosting it

`dist/` is plain files; serve it from any static host.

- **The path.** The page uses only relative addresses, so it works under any path. `--base` exists so
  that `dist/` mirrors the path and so that the headers file names it. Serve the page's address with its
  closing slash (`/games/quoridor/`, not `/games/quoridor`), or the relative addresses point one folder up.
- **Threads.** The network uses several processor threads only if the page is cross-origin isolated,
  which takes two response headers on everything under the base path:
  `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`. Without them
  the page runs on one thread (or on the graphics processor), and still works. Under those headers the
  page can load from other origins only what those origins allow to be embedded; keep that in mind for
  whatever `--body-end` adds.
- **Caching.** `model/` and `ort/` hold only checksum-named files and can be cached for as long as you
  like (the headers file says a week). Everything else should be revalidated on every visit, which is
  most hosts' default.
- **The headers file.** The build writes `dist/_headers` with those rules, in the form several static
  hosts read. On a host that does not read it, set the headers the host's own way; the file is then
  only a list of what to set.
- **File size.** No file in `dist/` is over 25 MiB.
- **https.** The page checks its files' checksums with the browser's `crypto.subtle`, which browsers
  offer only on https pages and on localhost. Elsewhere it loads without that check.

## What is checked, and what is not

By the build (it stops on a mismatch):

- the search engine's two files in `engine/` against the sha256 recorded in `engine/BUILT.json`;
- the graph `model/quoridor-zero-v1.onnx` against the sha256 written in `build.mjs`;
- the downloaded `weights.bin` against its published sha256, and the half-float file made from it against
  the sha256 written in `build.mjs`;
- ONNX Runtime Web only as far as `npm ci` does: against the integrity hashes in `package-lock.json`.

By the page, each time it loads:

- the weights, the graph and the runtime's WebAssembly file against the sha256 in `manifest.json`
  (where the browser offers `crypto.subtle`, that is on any https page or on localhost);
- the network's answer for the opening position against `model/selftest.json`.

Not checked by anything:

- that `engine/` really was built from the commit `engine/BUILT.json` names. That file is a record
  written by `npm run engine`, not a proof; the build checks only that the files are the ones recorded.
- the page's own scripts, the rules engine, the search engine and the runtime's JavaScript when the page
  loads them. They come from the same host as the page and are trusted as the page is.
- the manifest itself: it is the list the page trusts.

## What is in here

| path | what |
|---|---|
| `src/index.html`, `play.css`, `play.js` | the page: the board, your moves, the controls |
| `src/engine-worker.js` | the opponent, in a Web Worker: the search, the network, the self-test |
| `src/_headers` | the headers file's template: cross-origin isolation (for threads) and caching |
| `src/THIRD-PARTY.txt`, `notices/` | the licences and notices of everything the page is made of |
| `engine/` | the search engine built to WebAssembly, and `BUILT.json`, the record of what it was built from |
| `build-engine.mjs` | rebuilds `engine/` (`npm run engine`; needs Rust, see the repository README) |
| `model/quoridor-zero-v1.onnx` | the network as an ONNX graph with no weights in it (`model/build_graph.py` writes it) |
| `model/selftest.json` | the opening position's value and two logits, which the page checks itself against on load |
| `build.mjs` | the build |
| `page.mjs` | the part of the build that reads the options and fills them into the page |
| `serve.mjs` | a small server for trying `dist/` on your own machine (`npm run serve`) |

## How the page runs the network

- On load it fetches the runtime and the weights, with a progress line, checks each against the
  manifest's sha256, and runs the opening position: the value and two logits must match the published
  network's (`model/selftest.json`) or the page says the network failed its self-test.
- The floor is WebAssembly with SIMD on one thread: it needs nothing else of the browser. With
  cross-origin isolation (see "Hosting it") it uses threads. Where the browser has WebGPU it times the
  graphics processor against the processor and keeps the faster.
- When something fails: a graphics processor that fails while starting, fails its self-test, or stops
  answering in the middle of a game is replaced by the processor without being asked, and the game is
  kept. If the engine's worker dies, if nothing is heard from it for 30 seconds while it is starting or
  20 while a move is awaited, if the network fails in the middle of a move on the processor, or if it
  cannot be loaded, the page says so and offers "Try again". Nothing is retried by itself more than once.
- "Try again" starts a new worker on the processor alone, without asking the browser whether it has a
  graphics processor, and keeps the game. It fetches the manifest and the files the manifest lists with a
  checksum (the weights, the graph, the runtime's WebAssembly) past the browser's cache. It does not do
  that for scripts (the worker, the rules and search modules, the runtime's JavaScript) nor for the
  search engine's WebAssembly: those are loaded as the browser ordinarily loads them.
- The search is the one `play/play-server.mjs` runs: Gumbel root selection, `cPuct` 1.25, the measured
  root width, and the network guard.
- `?backend=wasm` forces the processor; `?threads=N` sets the thread count; `?jspi=0` makes a browser that
  could use the smaller WebGPU build take the larger, two-part one (for testing it).

## When something changes

- The Rust engine (`rust/`): commit the change, then `npm run engine`. It rebuilds `engine/` and writes
  `engine/BUILT.json` itself. It also tells the compiler to leave the builder's folder names out of the
  binary, and refuses to copy a file that still has one in it.
- The network: a new graph (`model/build_graph.py`), new numbers in `model/selftest.json` (the opening
  position evaluated with the new network), and the URL and checksums at the top of `build.mjs`.
- ONNX Runtime Web: the version in `package.json`, and its notices file for that version in `notices/`.

## Licences

The page and engine are this repository's (PolyForm Noncommercial 1.0.0) and the weights are CC BY-NC 4.0.
The build copies ONNX Runtime Web (MIT, Microsoft) from npm into the page's `ort/` folder; its notice, with the other
two, is `src/THIRD-PARTY.txt`, which the page links from its foot.
