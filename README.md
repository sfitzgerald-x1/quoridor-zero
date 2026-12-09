# quoridor-zero

![One whole game between two copies of the network, a move every half second, on the play page's board: blue and orange pawns race to opposite edges and each places all ten of its walls; blue wins in 58 moves.](docs/selfplay.gif)

The network playing itself at 256 simulations a move ([the game](docs/selfplay.json)).

AlphaZero-style self-play for a Quoridor-style board game: a rules engine in JavaScript
and Rust/WebAssembly, Gumbel/PUCT tree search, a PyTorch training pipeline, the research
record of how the strongest network was reached, and a local site for playing against it.

The champion network is published on Hugging Face as
**[scottfitz/quoridor-zero-v1](https://huggingface.co/scottfitz/quoridor-zero-v1)**.

## Play against the network

Needs Node 22, Python 3.10+, and Rust with the `wasm32-unknown-unknown` target. Setup,
once:

```bash
npm ci
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.126 --locked
npm run build:normal-duel-wasm-candidate     # the search engine, as WebAssembly
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -r play/requirements.txt
npm run play:fetch-weights                   # quoridor-zero-v1 from Hugging Face, sha256-checked
```

Then, in two terminals:

```bash
npm run play:infer    # the network, on MPS / CUDA / CPU
```

```bash
npm run play:serve    # the board, at http://127.0.0.1:8177/
```

The simulations slider is the strength dial: more simulations play stronger and slower.
On an Apple M-series GPU, 128 simulations take about a second a move. See
[`play/README.md`](play/README.md).

### In the browser

[`web/`](web) is the same game with the network running in the browser (ONNX Runtime Web: WebAssembly,
and WebGPU where it is faster), so it needs no Python and no server of its own: the build is a folder of
plain files for any static host. To build and run it locally:

```bash
cd web
npm ci
npm run build     # fetches the published weights from Hugging Face, sha256-checked
npm run serve     # http://127.0.0.1:8787/
```

See [`web/README.md`](web/README.md).

## The game

`normal-duel-v1`, specified in [`docs/normal-duel-v1-rules.md`](docs/normal-duel-v1-rules.md)
(for players: [how to play](docs/rules.md)):
a 9×9 board, one pawn each on opposite edges, 10 walls each. A turn is a pawn step (with
jumps over the adjacent opponent) or a wall placement, and no wall may cut either pawn
off from its goal row. First pawn to the far edge wins; threefold repetition and a
200-ply cap are draws. The 209-action space is 81 pawn targets plus 64 horizontal and
64 vertical wall slots.

## What is here

| path | what |
|---|---|
| [`js/`](js) | reference rules engine, perft, network input encoding, JS forward pass, Gumbel and PUCT search |
| [`rust/`](rust) | the engine and search in Rust, compiled to WebAssembly for self-play and play |
| [`scripts/`](scripts) | strength-evaluation harness, distillation from the classical engine, benchmarks, wasm builds, parity tools |
| [`tests/`](tests) | engine contract, perft and trajectory corpora, search, encoding and runtime parity tests |
| [`training/`](training) | network, trainer, weight export, self-play and evaluation drivers, Bradley–Terry pool rating |
| [`play/`](play) | local play server, page and inference server |
| [`web/`](web) | the play page that runs the network in the browser |
| [`docs/`](docs) | rules, engine plan, strength-evaluation method |
| [`docs/research/`](docs/research) | the research record: plans, results, retractions and lessons, in order |

## How the champion was reached

1. A classical alpha-beta engine, then a network bootstrapped by distilling it, because
   self-play from a random network drew 94% of its games by repetition and its value
   signal was too sparse to learn from.
2. PUCT self-play with Gumbel root selection, training the policy toward the Gumbel
   improved policy (after one-hot and visit-count targets were found wanting). Self-play
   moved into Rust with batched leaf evaluation (7× faster per shard).
3. A long plateau, broken by random symmetry augmentation plus a tenfold lower learning
   rate: from a +219 checkpoint, the averaged result of 45 iterations rates +588, where
   135 iterations of the old recipe from the same checkpoint had gained under +20.
4. That Polyak average of iterations 31–45 is **quoridor-zero-v1**: +588 ± 32 on the
   project's Bradley–Terry pool (anchor: pool member 000; measured with the historical
   depth-one root search at 128 simulations), and 73–27 against the previous best.

[`docs/research/RECORD.md`](docs/research/RECORD.md) is the master index, including what
failed and what was retracted.

## Development

```bash
npm test                                  # JavaScript engine, search and harness tests
cargo test --manifest-path rust/Cargo.toml
npm run check:normal-duel-wasm            # build the wasm engine and check it
```

Python training tests are described in [`training/README.md`](training/README.md).

## Licence

The code is released under the [PolyForm Noncommercial License 1.0.0](LICENSE.md) and the
published weights under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Both allow any non-commercial use, including research, study and personal projects. For
commercial use, contact [@sfitzgerald-x1](https://github.com/sfitzgerald-x1).
