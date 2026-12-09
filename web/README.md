# Play Quoridor Zero in the browser

The play page: the board, the rules engine, the search and the network, all running in the visitor's
browser. Nothing is evaluated on a server. It is the same game as [`play/`](../play), which runs the
network in PyTorch on your own machine; this one runs it with ONNX Runtime Web. The build is a folder
of plain files that any static host can serve, under any path.

## What a visitor gets

- **The board**, in the middle of the page, played by mouse or by touch; Undo and New game; a choice
  of side.
- **How to play**: a card of six small pictures (the goal, a step, a wall, a wall that is not
  allowed, the jump, the diagonal hop), drawn by the page with the board's own measures, each with a
  line under it; then how a move is made on this page with the hand in use, and when a game is drawn.
  It links to the short rules, [`docs/rules.md`](../docs/rules.md).
- **Strength**: a slider of simulations a move, from 8 to 4096, each stop twice the last, with the
  time a move takes on this device said under it. One more stop, 8192, is offered only while the
  network is running on a graphics processor; if that is lost in the middle of a game the page goes
  on at 4096 and says so. (Whether 8192 plays better than 4096 has not been measured.)
- **Your chance**: a chart of the player's chance of winning after each of the network's moves, as
  the network's own search saw it. It is an estimate, and the page says so.
- **Leaderboard**, only if the build was given a results board (below): a button that opens a card of
  who has won, by the network's strength and by country, and the most recent games.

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
| `--results URL` | The address of a results board: `--results https://example.com/quoridor-results/`. With it the page has a Leaderboard and sends the finished games that count there (see "A results board"). Without it there is no Leaderboard button, and no request about results is ever made. It is published in the page, so it must be a plain `https` address ending in `/`: no name or password in it, no query, no fragment. (`http` is taken only for your own machine, `localhost`, `127.0.0.1` or `[::1]`, for trying a board there.) |

With none of them the page names no site and loads nothing from anywhere but its own folder. The
values of the other options are escaped where they are written into the page, and no character in
them has a special meaning to the build. `npm test` at the top of the repository checks this
(`tests/web-page.test.mjs`), and the page's dealings with a results board
(`tests/web-results.test.mjs`), without building anything or opening a browser.

## A results board (optional)

The page can show, and add to, a board of results kept by a small service of the host's own. This
repository holds the page's half only; the service is the host's to write and run. With no
`--results` none of this exists in the built page's behaviour.

What the page does with the address it was given:

- **Reads** `{address}board` when it loads. If that fails, or the answer is not wholly what is
  described below, there is no Leaderboard button and the page plays as if it had no board.
- **Sends** one finished game to `{address}games`, once, as a `POST` whose body is JSON sent as
  `text/plain`:

      { "v": 1, "net": "quoridor-zero-v1", "moves": [76, 4, ...], "side": "A", "sims": 64, "result": "loss" }

  `net` is the network's name from the page's own manifest; `moves` is the whole game as action
  codes (0 to 208); `side` is the side the person played; `sims` is the weakest strength the network
  played at in that game; `result` is `win`, `loss`, `draw` or `gave-up`, from the person's side.
  That is all the page puts in it: no name, nothing typed, nothing about the device. Like any
  request it also carries what a browser sends with one, the address it comes from among them; the
  page sends both requests without cookies and without a referrer.
- **Does not send** a game in which Undo was used (the card says so, and the page says so at the
  first Undo), nor a game given up (a new game started in the middle of it) before each side has
  moved four times. A game given up after that is sent as `gave-up`. Closing the page sends
  nothing. Nothing is sent if the board says it is closed or is for another network.
- A game that ends, or is given up, before the board has first answered is not sent. (The board is
  asked once, as the page loads, and has 20 seconds to answer.)
- A game in progress is kept in the browser between visits, with whether Undo was used in it and
  whether it was sent. It is taken back whole or not at all: if any part of it is not as this page
  writes it, the page starts a new game and keeps nothing of the old one. One case is let through:
  a game saved by a version of the page from before there was a board, which says nothing of Undo
  or sending, is played on and never sent.

How the page asks, both times: with a deadline of 20 seconds that covers the whole answer, and a
limit of 64 KB on its size. An answer that is late, longer, not JSON, or (for a game sent) not a
success status is treated as no answer: nothing is shown, and nothing is tried again.

What the page expects back. An answer is taken whole or not at all: a field of the wrong type, a
word that is not one of those below, or a number that fails one of the checks below, and the page
treats it as no board (or no receipt). Fields it does not know are passed over. Everything it shows
from the board is set as text; nothing is read as HTML.

This is version 1 (`"v": 1`) and it is fixed. A board that adds a band, a result or a word for
`when` is no longer a version 1 board to a page built before the change, and that page will show no
Leaderboard: such a change needs a new version, and a page that knows it. Every count is a whole
number from 0 to 1,000,000,000.

- From `board`: `{ "v": 1, "network": "...", "games": N, "bands": [...], "recent": [...], "countries": [...] }`.
  - `network`: the network's name, 1 to 64 characters. `games`: the sum of the bands' games.
  - Each of `bands` is `{ "band": "8-32" | "64-128" | "256+", "games", "wins", "draws", "gaveUp" }`,
    whole numbers, with `wins + draws + gaveUp` no more than `games`; no band twice.
  - Each of `recent` is `{ "id", "country", "region", "sims", "result", "when" }`: `id` 1 to 32
    letters, digits, `-` or `_`; `country` two capital letters, or empty (and then `region` is
    empty too); `region` at most 60 characters; `sims` one of the slider's numbers; `result` as
    above; `when` one of `today`, `yesterday`, `this week`, `earlier`. The first ten are shown.
  - Each of `countries` is `{ "country", "games", "wins" }`, `games` at least 1 and `wins` no more
    than it; no country twice. The first twelve are shown.
  - Across the board, these are checked and no more: `games` is the sum of the bands' games; the
    rows in `recent` are no more than `games`; the countries' games together are no more than
    `games`, and their wins together no more than the bands' wins.
  - `"closed": true` stops the page sending. It is `true` or it is not there.
- From `games`: `{ "recorded": true, "id", "network", "band", "games", "wins" }` for a game that was
  kept (`games` and `wins` are that band's, this game among them), or
  `{ "recorded": false, "why": "..." }`. Either may carry `"board"`, the board as it now is. The
  page marks the visitor's own row and says which win it was only when the receipt's `network` is
  the board's. A receipt's `wins` must be no more than its `games`; its numbers are not checked
  against the board it carries.
- `"dev": true` on the board makes the card show the label "Trial only: test games, not the real
  board". It is for a board run on someone's own machine while trying the page; a board in real use
  does not send it, and the page then shows no such label.

The board must allow the page's origin to read it (`Access-Control-Allow-Origin`). Results arrive
from visitors' own browsers: a service can check that a game is legal and how it ended, and cannot
prove who or what made the moves.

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
| `src/results.mjs` | the page's dealings with a results board: the address, how it asks, what it takes from an answer |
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
- The strength slider ends at 4096 unless the network is ready on a graphics processor, when it has
  one more stop, 8192. A choice of 8192 is remembered; on the processor it plays at 4096.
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
