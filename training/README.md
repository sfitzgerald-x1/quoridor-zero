# Training Quoridor Zero

The pipeline trains a residual policy/value network for `normal-duel-v1`. A game supplies one record per position: ten 9×9 feature planes, a legal-action mask, a policy distribution over 209 actions, and the outcome from the player-to-move’s perspective (+1 win, −1 loss, 0 draw or truncation). Features include pawn locations, walls, remaining stock, the side to move and wall-aware distances. The convolutional policy head scores 81 pawn destinations and 128 wall placements. The standard value head pools spatial features and predicts a scalar through tanh. The trainer minimizes masked policy cross-entropy and value mean squared error, with weight regularization.

- **Bootstrap.** The classical alpha-beta engine labels its preferred move at each visited position, even when exploration plays a different move. This produced decisive games after untrained self-play drew 94% of its first 1,200 games.
- **Search and replay.** `selfplay-run.mjs` exercises Gumbel root search. The local `orchestrate.mjs` uses tree PUCT for neural self-play, trains on a rolling window and plays both colors against the incumbent. It raises the bootstrap fraction when too many outcome labels are zero. The local JS workers train on search visits. The distributed Rust path also supports Gumbel sequential halving and completed-Q policy improvement. Its moves can be sampled separately from the targets used for training.
- **Symmetry and averaging.** `train.py --augment mirror` samples identity or left–right reflection. `--augment group` also includes goal/side swap and their composition. Each transform moves features, legal masks and policy indices together and preserves mover-relative value. `distributed/polyak-window.py RUN_DIR FIRST LAST OUTPUT.pt` averages the floating checkpoint tensors in a window. The released network averages iterations 31–45 of the L2 run, which used four-way augmentation and learning rate 2e-5.
- **Rating.** `pool_elo.py roundrobin.jsonl --anchor 000` fits Bradley–Terry ratings jointly from match counts (`a`, `b`, `wins`, `draws`, `losses`). A draw gives each side half a point. The anchor fixes the arbitrary rating origin. The champion reached +588.4 ± 32 Elo and beat its predecessor 73–27 in 100 games. The historical pool used depth-one root search. Match scores depend on the search, budget and opening set. [Promotion record](../docs/research/RECORD.md) · [Search audit](../docs/research/Q-HEAD-PLAN.md)

## Setup and tests

Use Python 3.11+ and Node 22. The Python dependencies are PyTorch, NumPy and ONNX for optional graph export. From the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r training/requirements.txt
cd training
for t in test_*.py; do OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python "$t" || exit 1; done
for f in ./*.mjs distributed/*.mjs; do node --check "$f" || exit 1; done
```

Each Python test file is an executable program. These cover the data contracts, model and exported heads, masks, warm starts, augmentation, optimizer state and training guards. Some tests conditionally exercise accelerator or Linux CPU-quota behavior.

## Optional ONNX parity test

From the repository root, activate the Python environment with the training
requirements installed, then run:

```sh
npm install --no-save --package-lock=false onnxruntime-node
npm run prepare:onnx-test
node --test training/distributed/onnx-evaluator.test.mjs
```

Both exporters initialize the same 64-channel, six-block network with PyTorch
seed 0. The ONNX graph, folded weights and manifest go under
`weights/onnx-test/`. The parity test skips when these fixtures or the optional
Node runtime are missing.

## Small single-machine loop

Build the WASM candidate once from the repository root. The [local play setup](../play/README.md) lists the Rust target and matching `wasm-bindgen` CLI. With the Python environment active:

```sh
npm ci
npm run build:normal-duel-wasm-candidate
cd training
node orchestrate.mjs --run-dir run/smoke --python python --device cpu \
  --iterations 2 --workers 1 --games-per-iter 4 \
  --bootstrap-nodes 32 --sims 2 --considered 2 --ply-cap 10 \
  --steps 2 --batch-size 4 --eval-pairs 1 --eval-sims 2 \
  --milestone-every 0 --gate-every 0
```

Iteration zero generates classical bootstrap records. Iteration one adds PUCT self-play, exports a second candidate and plays a paired incumbent match. The small budget exercises the pipeline; the short ply cap gives many zero labels. The local loop trains a 64-channel, six-block network compatible with the scalar JS evaluator. The standalone trainer defaults to the released 128-channel, 15-block architecture. Use `--device mps` or `--device cuda` when supported.

The run directory contains `state.json`, `runlog.jsonl`, replay data and exported checkpoints. Run the same command again to resume for two more iterations. To view the monitor, run `RUN_DIR=run/smoke python dashboard.py` from `training/` and visit `http://127.0.0.1:8787`. The server uses the Python standard library and binds to loopback by default. Its charts load Plotly from a CDN. For a longer run, use a full-game ply cap and enable periodic gates; `milestone-eval.mjs` offers uniform random, depth-one classical search, an earlier checkpoint and a fixed-budget classical engine.

## Distributed compute

The distributed orchestration used for the large runs is not included. It partitioned games into deterministic shards, batched leaf evaluations across games, and handed a moving replay window to a trainer sharing the inference GPU. It recorded the served generation, effective training settings, outcomes and target statistics, isolated failed iterations, and scheduled paired milestone matches and pool rating updates. Resumption, bootstrap annealing and the health gates are described in the [historical loop record](../docs/research/cluster/README.md).

`distributed/` contains the compute programs. `inference-server.py` serves batched inference and training, `batched-selfplay.mjs` writes binary records and repetition windows, and `reanalyse.mjs` reconstructs positions and replaces their search targets. `shard-format.mjs` documents the wire format. The solver and analysis programs measure endgame decisions, target shape, symmetry error and search behavior. For local ONNX inference the Node package `onnxruntime-node` must be resolvable from the training tree or `QZ_ORT_PATH`. A worker can instead use `QZ_INFERENCE_URL` and pin `QZ_REQUIRE_MODEL_VERSION`. The port defaults to the included 4,000-opening `book4000.json`. Some historical matches used a separate 200-opening corpus. To reproduce a particular corpus, set `QZ_BOOK_PATH` for the self-play, bootstrap and evaluation programs (via `paths.mjs`) and pass `--book <path>` to `distributed/ab-match.mjs`, which reads only the flag and otherwise starts every pair from the initial position. Record the book and engine build when comparing results with historical experiments.

## Exporting a checkpoint

The champion checkpoint is distributed as `model.pt`. It contains the unfused PyTorch state dictionary under `model`, the dimensions `channels=128` and `blocks=15`, and Adam state for 102 parameters in one group. The optimizer is only needed to resume training. [Hugging Face release](https://huggingface.co/scottfitz/quoridor-zero-v1)

The `model.safetensors` representation stores the 198 unfused model tensors. The accompanying `config.json` describes the architecture, plane order and policy slices. To create this representation of a checkpoint, save its CPU model state dictionary with `safetensors.torch.save_file` and include the matching architecture config. The JS representation uses batch-normalization folding. Run the following from `training/` after fetching the checkpoint with `play/`.

```sh
mkdir -p exported
python export_weights.py --checkpoint ../weights/quoridor-zero-v1/model.pt \
  --out exported/weights.bin
```

The exporter loads the model on CPU, folds batch normalization into the convolutions and serializes named contiguous little-endian float32 tensors. The manifest records shapes, offsets, the input and policy layouts, and the binary digest. For the released checkpoint:

| File or count | Value |
|---|---|
| `model.pt` SHA-256 | `5045033cfc2c2526a5b256da3e756ce4457e8de90cbec0dd99b0b664e5a1f336` |
| `weights.bin` SHA-256 | `079b00a98bba1d904755507a2d7b694e0825a55eb7e621b06e7e1f0309c9b198` |
| PyTorch parameters | 4,453,956 |
| Folded export | 4,449,956 float32 values in 70 tensors, 17,799,824 bytes |

The release’s `play/` inference server loads `model.pt` directly. To create an ONNX model for the distributed workers, run `python export-onnx.py --checkpoint ../weights/quoridor-zero-v1/model.pt --out exported/model.onnx`. Its outputs are unmasked policy logits and mover value.
