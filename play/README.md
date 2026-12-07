# Play Quoridor Zero locally

Play a 9×9 game against the released 15-block, 128-channel network. Node runs
the rules and WebAssembly search. Python evaluates the search leaves with
PyTorch on MPS, CUDA or CPU, in that order.

## Quickstart

Use Node 22.22.2, Python 3.10 or newer, and Rust with rustup. From the
repository root, set up the local environment and build the search engine.

```sh
npm ci
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.126 --locked
npm run build:normal-duel-wasm-candidate
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r play/requirements.txt
npm run play:fetch-weights
```

The downloader verifies the SHA-256 of `weights/quoridor-zero-v1/model.pt`.
It reuses a verified copy. If verification fails, it reports the expected and
actual hashes and preserves any existing file.

Start inference in the terminal with the activated environment.

```sh
npm run play:infer
```

In a second terminal at the repository root, start the board.

```sh
npm run play:serve
```

Open [the local board](http://127.0.0.1:8177/). Click a marked square to move
or a gap to place a wall. Reach the opposite edge to win. The board saves
in-progress moves in browser storage. Finished results and resignations
are recorded under `play/data/games.jsonl`. Stop each server with Ctrl-C.

## Search budget and latency

The simulations slider sets the work budget for the next network move.
Increasing it gives search more opportunities to evaluate continuations and
usually increases latency. The **+588 Elo** rating comes from the historical
depth-one Gumbel root search at a nominal 128 simulations. Pool member 000
(`b1-iter-252`) anchors the Bradley–Terry scale at 0 Elo. The local board
uses full-tree search.

With the released weights on an Apple M5 Max using MPS, two 128-simulation
opening requests took **0.93 s and 1.16 s** through the board's HTTP API
with default sequential search. Each search evaluated 129 leaves including the
root. Earlier 512-simulation measurements on this hardware ranged from
1.3–1.4 s idle to 2.4–2.9 s with concurrent GPU work. The board shows the
elapsed time for each move on your own machine.

The inference service listens at `127.0.0.1:8099`. The play server's
`/api/health` reports the loaded checkpoint, SHA-256, device and WASM build.
For a different port, use `npm run play:infer -- --port 8100` and
`npm run play:serve -- --infer http://127.0.0.1:8100`.
