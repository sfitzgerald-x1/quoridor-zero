"""Quoridor Zero Stage 4 policy/value network.

Shape contract is fixed by the landed JS encoder
(`js/normal-duel-nn-encoding.mjs`):

  input   (N, 10, 9, 9)  planes in `NN_PLANE_LAYOUT` order, plane-major then
                         row-major, absolute engine (r, c) coordinates
  policy  (N, 209)       engine-absolute action codes, `policySize(9x9)`
  value   (N,)           tanh, side-to-move perspective

The frame is absolute on both sides, deliberately: the action codes are
absolute, so the input must be too. Nothing here mirrors, rotates or otherwise
transforms coordinates, and no symmetry augmentation is permitted.

Architecture
------------
15 residual blocks x 128 channels, a fully convolutional policy head and a
globally pooled value head. Each of the three is a deliberate choice, not a
default:

*Depth is BFS iterations.* A residual block's two stacked 3x3 convolutions
propagate information about two cells, so a tower of depth d can only reason
about paths up to roughly 2d cells long. The classical eval this network is
replacing is dominated by wall-aware shortest path (weight 100, against 12/6/8
for stock, tempo and robustness), and a realistic winding path on a 9x9 board
runs to a couple of dozen cells. 15 blocks covers that; 6 did not.

*The policy head has no dense layer.* The old `Linear(2592, 209)` was 541,937
parameters, 52% of the whole network, spent on a flat readout that had to learn
209 independent templates over the trunk's output with no notion that code 22
and code 23 are adjacent squares. The 209 codes are three grids — 81 pawn
destinations on 9x9, and 8x8 anchors each for H and V walls — so a 1x1
convolution to 3 planes emits them directly, weight-shared across position,
for 387 parameters. See `POLICY_SLICES` for the mapping, which is checked
against the engine's own `encodeAction`/`decodeAction` in `test_pipeline.py`.

*The value head pools.* The old head flattened all 81 cells into
`Linear(648, 64)` and was measured memorising game identity: 98% sign agreement
with z on training data against ~55% agreement with which side is actually
ahead. A flat FC over every cell can do that — it has a free parameter per
square to fingerprint a position with. Mean/max/std over the board (KataGo's
design) cannot: it only sees board-level summary statistics, so there is
nothing position-specific left to memorise.
"""

from __future__ import annotations

import hashlib
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Fixed by the encoder / engine. Not tunable.
INPUT_PLANES = 10

# Single source of truth for trunk shape. train.py and both exporters import
# these rather than each carrying their own argparse defaults -- that drift is
# how a 15x128 checkpoint got handed to a 6x64 exporter and failed to load.
DEFAULT_CHANNELS = 128
DEFAULT_BLOCKS = 15
# Regular spacing for a 15-block trunk: the 5th, 10th and 15th blocks, zero-indexed.
# Three of fifteen, which is KataGo's "two or three ... spaced at regular intervals".
GPOOL_BLOCKS_DEFAULT = (4, 9, 14)
# Bins for the categorical value head. 51 over [-1, 1] is the standard C51 resolution;
# HL_GAUSS_SIGMA is in BIN WIDTHS, and 0.75 is the ratio Farebrother et al. report as
# best across their sweep -- wide enough that neighbouring bins share gradient, narrow
# enough that the target stays peaked.
VALUE_BINS_DEFAULT = 51
HL_GAUSS_SIGMA_BINS = 0.75
BOARD_ROWS = 9
BOARD_COLS = 9
POLICY_SIZE = 209  # 81 pawn destinations + 2 * 8 * 8 wall placements


PLANE_NAMES = (
    "mover_pawn",
    "opponent_pawn",
    "wall_horizontal",
    "wall_vertical",
    "mover_stock",
    "opponent_stock",
    "goal_proximity",
    "side_to_move",
    "mover_path_distance",
    "opponent_path_distance",
)
assert len(PLANE_NAMES) == INPUT_PLANES

FEATURE_LEN = INPUT_PLANES * BOARD_ROWS * BOARD_COLS  # 810

# Wall anchor grid: 8x8 for each orientation on a 9x9 board.
WALL_ROWS = BOARD_ROWS - 1
WALL_COLS = BOARD_COLS - 1
WALL_ANCHORS = WALL_ROWS * WALL_COLS  # 64

# How the policy head's three planes concatenate into the 209 action codes.
#
# This is the whole correctness surface of the convolutional head, so it is
# written out rather than inlined. Read off the engine's `decodeAction`:
#
#   code < 81            pawn move to (code // 9, code % 9)
#   81  <= code < 145    wall "H-{a // 8}-{a % 8}" where a = code - 81
#   145 <= code < 209    wall "V-{a // 8}-{a % 8}" where a = code - 145
#
# Each of the three is row-major over its own grid and the three run in that
# order, so flattening [pawn 9x9 | H 8x8 | V 8x8] row-major and concatenating
# IS the code order — no permutation table, no gather. The wall planes are the
# top-left 8x8 crop of the head's 9x9 output; the last row and column of those
# two planes address no wall anchor and are discarded.
POLICY_SLICES = (
    ("pawn", 0, BOARD_ROWS, BOARD_COLS),
    ("wall_h", BOARD_ROWS * BOARD_COLS, WALL_ROWS, WALL_COLS),
    ("wall_v", BOARD_ROWS * BOARD_COLS + WALL_ANCHORS, WALL_ROWS, WALL_COLS),
)
assert POLICY_SLICES[-1][1] + WALL_ANCHORS == POLICY_SIZE
# Auxiliary-target constants (WALL-PHASE-PLAN track B).
#
# WALL_MAP_SIZE is the policy tail exactly: the 128 wall anchors, same slot order as
# action codes 81..208, so the wall-map head can reuse policy_logits_from_planes' layout
# and a slot means the same thing in both heads.
WALL_MAP_SIZE = 2 * WALL_ROWS * WALL_COLS
# Wall slot i IS policy code WALL_MAP_OFFSET + i. Computed, not written as 81: the two
# are the same fact, and a hardcoded copy is one that can disagree with the slices above.
WALL_MAP_OFFSET = POLICY_SIZE - WALL_MAP_SIZE
# MARGIN_TANH_SCALE normalises the terminal distance-margin into tanh range. MEASURED,
# not chosen: over the 306-game A2 corpora the absolute terminal margin runs p50 5, p90
# 22, p99 31, max 36. The scale that looks natural for a 9x9 board (8) would push the top
# decile of games into a saturated constant target, teaching nothing from exactly the
# decisive wins. 16 keeps p90 at tanh(1.4)=0.88, inside the informative range.
MARGIN_TANH_SCALE = 16.0
# Plies-to-end is normalised by a typical game length (A2 corpora: 54.2 plies/game for the
# champion, 63.9 for 051) so the target sits near unit scale.
PLIES_SCALE = 60.0

# Large finite negative, not -inf: a fully-illegal row would make -inf produce
# NaN. In float32, exp(-1e9 - logsumexp) underflows to exactly 0.0, which is
# what the "illegal actions get exactly zero probability" assertion needs.
MASK_FILL = -1e9


class GlobalPoolBias(nn.Module):
    """Board-level statistics, added back as a per-channel bias. KataGo's design.

    WHY THE TRUNK NEEDS THIS AT ALL. Depth here is BFS iterations: a residual block's
    two 3x3 convolutions propagate information two cells, so a 15-block tower reasons
    about paths roughly 30 cells long, which is what a winding 9x9 route costs. That
    buys LOCAL reach. It buys nothing global. Race tempo, remaining wall stock and who
    is ahead are properties of the whole board, and no convolution can condition its
    local features on them -- the value head can see them only because it pools at the
    very end, by which point the trunk has already decided what to represent.

    KataGo's ablation puts removing global pooling at 1.60x slower to a given strength,
    the second-largest single component in that table.

    WHAT IS POOLED, and where this deliberately differs from KataGo. KataGo takes mean,
    mean scaled linearly with board width, and max -- the scaled mean exists because it
    trains one net across boards from 9x9 to 19x19 and the scale factor is what tells
    it which. This board is always 9x9, so a scaled mean is a constant multiple of the
    mean: perfectly collinear, contributing a duplicated column and nothing else. Mean,
    max and standard deviation is the same three-statistic summary with the third slot
    spent on something the first two do not already say -- and it is exactly what the
    value head pools, so the two read the board the same way.

    ZERO-INITIALISED. The trunk arrives converged from the champion, and a freshly
    random bias on three of its blocks would dump a large gradient into it on step one
    at a dose the training gate was never calibrated against. At zero the block computes
    what it computed before, so an arm starts bit-identical to its seed and earns any
    divergence.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(channels)
        self.fc = nn.Linear(3 * channels, channels)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = F.relu(self.bn(x))
        flat = g.flatten(2)  # (N, C, 81)
        # unbiased=False for the same reason the value head uses it: this summarises
        # the 81 cells that exist, it does not estimate a wider population.
        stats = torch.cat(
            (flat.mean(dim=2), flat.amax(dim=2), flat.std(dim=2, unbiased=False)), dim=1
        )
        return self.fc(stats).unsqueeze(-1).unsqueeze(-1)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, gpool: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        # Built only when asked, so a net without it has byte-identical parameters to
        # every checkpoint before it and `forward` never touches the new branch.
        self.gpool = GlobalPoolBias(channels) if gpool else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        if self.gpool is not None:
            # On the FIRST convolution's output, as KataGo does: the bias then passes
            # through the second convolution, so a global fact can shape local features
            # rather than only shifting the block's output.
            y = y + self.gpool(y)
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class QuoridorZeroNet(nn.Module):
    def __init__(
        self,
        channels: int = 128,
        blocks: int = 15,
        value_head_channels: int = 32,
        value_hidden: int = 64,
        aux: bool = False,
        gpool_blocks: tuple = (),
        value_bins: int = 0,
    ):
        super().__init__()
        self.channels = channels
        self.blocks_n = blocks
        self.value_head_channels = value_head_channels
        self.value_hidden = value_hidden

        self.stem_conv = nn.Conv2d(INPUT_PLANES, channels, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)
        # Which blocks carry a global-pooling bias. Empty (the default) builds the
        # network every existing checkpoint was written from, parameter for parameter.
        #
        # KataGo puts it in "two or three" blocks spaced at regular intervals rather
        # than all of them: the statistic is board-level and changes slowly with depth,
        # so repeating it every block spends parameters re-deriving what the previous
        # one already said. GPOOL_BLOCKS_DEFAULT is the regular spacing for this tower.
        self.gpool_blocks = tuple(sorted(set(gpool_blocks)))
        for index in self.gpool_blocks:
            if not 0 <= index < blocks:
                raise ValueError(
                    f"gpool block {index} is outside the {blocks}-block trunk"
                )
        self.blocks = nn.ModuleList(
            ResidualBlock(channels, gpool=i in self.gpool_blocks) for i in range(blocks)
        )

        # Three planes: pawn destinations (9x9) and the two wall orientations
        # (8x8 each, read as the top-left crop). Bias is per-plane, so the head
        # cannot express a per-square prior — that is the point, the trunk
        # carries position-specific signal and the head only reads it out.
        self.policy_conv = nn.Conv2d(channels, 3, 1, bias=True)

        # Global pooling, KataGo-style: mean/max/std over the 81 cells of each
        # of 32 channels, so the value head sees board-level statistics and
        # never an individual square it could fingerprint the game with.
        self.value_conv = nn.Conv2d(channels, value_head_channels, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(value_head_channels)
        self.value_fc1 = nn.Linear(3 * value_head_channels, value_hidden)
        # THE VALUE HEAD, scalar or categorical.
        #
        # 0 (the default) is the tanh scalar every checkpoint here was trained with.
        # A positive count makes the head emit that many logits over a fixed support on
        # [-1, 1], trained by cross-entropy instead of MSE.
        #
        # WHY. The value head's only teacher is a +/-1 outcome that is close to a coin
        # flip over most of the wall phase, and MSE on a saturating tanh has vanishing
        # gradient exactly where that target is most informative. Farebrother et al.
        # (ICML 2024) report that training value functions by classification "yields
        # substantial improvements in scalability at little-to-no cost", attributing the
        # gain to robustness against noisy targets and non-stationarity -- which is the
        # self-play situation stated precisely.
        #
        # `forward` still returns a SCALAR either way: the expectation under the softmax.
        # The serving contract is one float per position, the ONNX graph is unchanged,
        # and no consumer needs to know which head produced it.
        self.value_bins = int(value_bins)
        if self.value_bins < 0 or self.value_bins == 1:
            raise ValueError("value_bins must be 0 (scalar) or at least 2")
        self.value_fc2 = nn.Linear(value_hidden, max(1, self.value_bins))
        if self.value_bins:
            # Fixed support, registered as a buffer so it moves with the model and
            # lands in the checkpoint -- a support that silently differed between
            # training and serving would misread every value by a scale factor.
            # THE SUPPORT EXTENDS PAST [-1, 1], so that +/-1 -- where most of this
            # corpus sits -- lands two sigma INSIDE it rather than on the boundary.
            #
            # On a support that stops at 1.0 the smoothing has nowhere above +1 to put
            # mass, so a target for a certain win has mean 0.9890 rather than 1: a ~1%
            # compression at exactly the decisive positions, which would put this arm's
            # values on a different scale from the tanh champion for every Q comparison
            # and every value-vs-oracle number. Solving S - 1 = 2 * sigma for a support
            # of `value_bins` points on [-S, S] gives the half-width below.
            span = 1.0 / (1.0 - 4.0 * HL_GAUSS_SIGMA_BINS / (self.value_bins - 1))
            self.register_buffer(
                "value_support", torch.linspace(-span, span, self.value_bins)
            )

        # Auxiliary heads (off by default). They densify the value side: a single terminal
        # bit supervises ~50 plies of wall interactions, which is where A3 localised the
        # whole 085-051 gap. KataGo's score/ownership heads are the precedent.
        #
        # They are built ONLY when asked, so a net without them has byte-identical
        # parameters to before, and `forward` never touches them -- the ONNX export and
        # the server's P+1 float contract are defined by `forward`, and an aux checkpoint
        # must still export the same two-output graph.
        self.aux = aux
        if aux:
            # Margin and plies read the same pooled board statistics the value head does:
            # both are global properties of the finished race, not of any one square.
            self.aux_margin_fc = nn.Linear(3 * value_head_channels, 1)
            self.aux_plies_fc = nn.Linear(3 * value_head_channels, 1)
            # The wall map is per-square and reuses the policy head's plane geometry.
            self.aux_wall_conv = nn.Conv2d(channels, 2, 1, bias=True)
            # Zero-init the final layers: the trunk arrives converged from the champion
            # and three freshly-random heads would otherwise dump a large gradient into it
            # on step one, at a dose the training gate was never calibrated against.
            for mod in (self.aux_margin_fc, self.aux_plies_fc, self.aux_wall_conv):
                nn.init.zeros_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def policy_logits_from_planes(self, planes: torch.Tensor) -> torch.Tensor:
        """Flatten the head's 3 x 9 x 9 output into the 209 engine action codes.

        Plane 0 contributes all 81 cells; planes 1 and 2 contribute their
        top-left 8x8 crop, because a 9x9 grid has only 8x8 interior wall
        anchors. Row-major within each grid, grids concatenated pawn/H/V, which
        is exactly `decodeAction`'s code order — see `POLICY_SLICES`.
        """
        pawn = planes[:, 0].flatten(1)
        wall_h = planes[:, 1, :WALL_ROWS, :WALL_COLS].flatten(1)
        wall_v = planes[:, 2, :WALL_ROWS, :WALL_COLS].flatten(1)
        return torch.cat((pawn, wall_h, wall_v), dim=1)

    def _trunk(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Shared body: returns (trunk activations, pooled value features)."""
        if x.dim() != 4 or x.shape[1:] != (INPUT_PLANES, BOARD_ROWS, BOARD_COLS):
            raise ValueError(
                f"expected (N, {INPUT_PLANES}, {BOARD_ROWS}, {BOARD_COLS}), got {tuple(x.shape)}"
            )
        h = F.relu(self.stem_bn(self.stem_conv(x)))
        for block in self.blocks:
            h = block(h)

        v = F.relu(self.value_bn(self.value_conv(h)))
        flat = v.flatten(2)  # (N, C, 81)
        # Unbiased=False: this is a summary of the 81 cells actually present,
        # not an estimate of some wider population, and it keeps the statistic
        # defined were the board ever 1x1.
        pooled = torch.cat(
            (flat.mean(dim=2), flat.amax(dim=2), flat.std(dim=2, unbiased=False)), dim=1
        )
        return h, pooled

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (raw policy logits, value in [-1, 1]). Logits are UNMASKED —
        callers must apply `masked_log_softmax` with the position's legal mask.

        Deliberately two outputs whether or not aux heads exist: this signature is
        what export-onnx.py traces and what the inference server's P+1 float contract
        means, so an aux-trained checkpoint stays a drop-in for every consumer."""
        h, pooled = self._trunk(x)
        logits = self.policy_logits_from_planes(self.policy_conv(h))
        value = self._value_from(pooled)
        return logits, value

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Training-only forward: (logits, value, margin, wall_map_logits, plies).

        Never called by the server or the exporter. Aux outputs are in normalised
        units — margin as tanh(true_margin / MARGIN_TANH_SCALE), plies as
        plies_to_end / PLIES_SCALE — so the losses see comparable scales."""
        if not self.aux:
            raise ValueError("forward_with_aux on a net built without aux heads")
        h, pooled = self._trunk(x)
        logits = self.policy_logits_from_planes(self.policy_conv(h))
        value = self._value_from(pooled)
        margin = torch.tanh(self.aux_margin_fc(pooled)).squeeze(-1)
        plies = self.aux_plies_fc(pooled).squeeze(-1)
        wall_planes = self.aux_wall_conv(h)
        wall_map = torch.cat(
            (
                wall_planes[:, 0, :WALL_ROWS, :WALL_COLS].flatten(1),
                wall_planes[:, 1, :WALL_ROWS, :WALL_COLS].flatten(1),
            ),
            dim=1,
        )
        return logits, value, margin, wall_map, plies

    def forward_with_value_logits(self, x: torch.Tensor):
        """(policy logits, scalar value, value bin logits) from ONE trunk pass.

        The trainer needs the distribution and the serving scalar together. Calling
        `forward` and then `value_logits` separately would run the trunk twice, which in
        train mode updates every BatchNorm's running statistics TWICE per step -- the
        served model would then carry statistics from twice as many batches as it saw,
        and nothing would report it.
        """
        if not self.value_bins:
            raise ValueError("this net has a scalar value head; there are no logits")
        h, pooled = self._trunk(x)
        head = self.value_fc2(F.relu(self.value_fc1(pooled)))
        value = (F.softmax(head, dim=-1) * self.value_support).sum(dim=-1)
        # `self.policy_conv(h)`, NOT `h`. Handing the raw trunk output to
        # policy_logits_from_planes does not crash -- it indexes planes 0/1/2 of
        # whatever it is given, and a 128-channel trunk has those -- so it builds 209
        # "logits" out of three arbitrary trunk channels, all non-negative because the
        # trunk ends in ReLU. `policy_conv` is then absent from the graph and its
        # gradient is None, so a categorical arm would train the policy loss against
        # garbage and never update the policy head at all, while every loss curve
        # looked healthy. Both other forwards go through policy_conv; this one must too.
        return self.policy_logits_from_planes(self.policy_conv(h)), value, head

    def value_logits(self, pooled: torch.Tensor) -> torch.Tensor:
        """Raw bin logits. Categorical head only; the trainer's cross-entropy needs
        these, and taking the expectation first would throw the distribution away."""
        if not self.value_bins:
            raise ValueError("this net has a scalar value head; there are no logits")
        return self.value_fc2(F.relu(self.value_fc1(pooled)))

    def _value_from(self, pooled: torch.Tensor) -> torch.Tensor:
        """One scalar per position, whichever head is fitted."""
        head = self.value_fc2(F.relu(self.value_fc1(pooled)))
        if not self.value_bins:
            return torch.tanh(head).squeeze(-1)
        # The expectation under the softmax. The support runs slightly past +/-1 so the
        # TARGET can be unbiased at the ends, so the expectation is clamped back to the
        # serving range -- a no-op except for a head more certain than a certain win,
        # where [-1, 1] is the honest answer and the manifest's valueRange stays true.
        expectation = (F.softmax(head, dim=-1) * self.value_support).sum(dim=-1)
        return expectation.clamp(-1.0, 1.0)

    # Head modules, named once. `reset_heads` and the optimizer-state drop in
    # train.py must agree on exactly this set; a list written out twice is a list
    # that eventually disagrees with itself.
    def head_modules(self):
        """Every readout: policy, value, and the auxiliary heads when they exist.

        The aux heads are INCLUDED, and the reasoning that first excluded them was
        wrong. `aux_margin_fc` and `aux_plies_fc` read the pooled statistics that
        `value_conv`/`value_bn` produce, so re-initialising the value head without
        them leaves two heads fitted to a feature distribution that no longer
        exists: on the first step they emit confident nonsense and drive it into
        the trunk at the champion's per-parameter step sizes, corrupting exactly
        what this lever preserves. "Already zero-initialised when built" is true at
        iteration 1 and false at every iteration after it.
        """
        modules = [self.policy_conv, self.value_conv, self.value_bn,
                   self.value_fc1, self.value_fc2]
        if self.aux:
            modules += [self.aux_margin_fc, self.aux_plies_fc, self.aux_wall_conv]
        return tuple(modules)

    def reset_heads(self) -> list[str]:
        """Re-initialise the policy and value heads in place; keep the trunk.

        WHY. Every arm since August warm-started from the same champion with its
        optimizer moments and LR-schedule progress inherited, and every one landed
        back on the champion: four fixed-engine arms within +-25 Elo of pool-085 at
        iteration 30, and 135 further iterations of the recipe worth +1.2. That is
        the signature of the primacy bias (Nikishin et al., ICML 2022) -- an agent
        overfit to early experience cannot exploit later data -- and the remedy that
        works there is to re-initialise the last layers while KEEPING the replay
        buffer, which here is the shard window.

        The trunk is what the compute bought: depth is BFS iterations over the
        board, and 15 blocks is sized to a realistic winding path. The heads are
        thin readouts -- 209 logits from a 1x1 convolution, and a pooled scalar.
        Discarding the readout while keeping the representation is the cheap half of
        starting over, and unlike a from-scratch campaign it costs one arm.

        Uses each module's own `reset_parameters`, so a head comes back exactly as
        `__init__` would have built it rather than by some second, drifting rule.

        Returns the parameter names reset, so the caller can drop exactly their
        optimizer state and report what it did.
        """
        aux_ids = ({id(self.aux_margin_fc), id(self.aux_plies_fc),
                    id(self.aux_wall_conv)} if self.aux else set())
        names: list[str] = []
        for module in self.head_modules():
            owned = {id(p) for p in module.parameters()}
            if id(module) in aux_ids:
                # ZERO, not random -- this is how __init__ builds them, for the
                # reason recorded there: three freshly-random heads dump a large
                # gradient into a converged trunk on step one.
                for param in module.parameters():
                    nn.init.zeros_(param)
            else:
                module.reset_parameters()
            names.extend(n for n, p in self.named_parameters() if id(p) in owned)
        return sorted(names)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> dict[str, int]:
        """Parameters split across trunk / policy head / value head."""
        def count(*modules) -> int:
            return sum(p.numel() for m in modules for p in m.parameters())

        return {
            "trunk": count(self.stem_conv, self.stem_bn, self.blocks),
            "policy_head": count(self.policy_conv),
            # Derived from head_modules() rather than respelled, so the two lists
            # cannot drift: everything it names except the policy and aux heads,
            # which are counted on their own lines here.
            "value_head": count(*[m for m in self.head_modules()
                                  if m is not self.policy_conv and not (
                                      self.aux and m in (self.aux_margin_fc,
                                                         self.aux_plies_fc,
                                                         self.aux_wall_conv))]),
            "aux_heads": count(
                self.aux_margin_fc, self.aux_plies_fc, self.aux_wall_conv
            ) if self.aux else 0,
        }

    def decay_parameters(self):
        """Weights only: BatchNorm scales/shifts and biases are excluded from
        the L2 term, as is standard."""
        for name, param in self.named_parameters():
            if param.dim() > 1:
                yield name, param


def masked_log_softmax(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Log-softmax over legal actions only.

    The mask is applied BEFORE the softmax by driving illegal logits to
    MASK_FILL, so illegal actions come out at exactly zero probability rather
    than merely small. Renormalising after the softmax would not do that.
    """
    if logits.shape != legal_mask.shape:
        raise ValueError(f"mask shape {tuple(legal_mask.shape)} != logits {tuple(logits.shape)}")
    masked = logits.masked_fill(legal_mask <= 0, MASK_FILL)
    return F.log_softmax(masked, dim=-1)


def masked_softmax(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    return masked_log_softmax(logits, legal_mask).exp()


def policy_value_loss(
    logits: torch.Tensor,
    value: torch.Tensor,
    policy_target: torch.Tensor,
    legal_mask: torch.Tensor,
    z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """AlphaZero losses, reported separately so they can be watched apart.

    policy: cross-entropy H(target, masked softmax), mean over the batch
    value:  MSE against z
    """
    log_probs = masked_log_softmax(logits, legal_mask)
    policy_loss = -(policy_target * log_probs).sum(dim=-1).mean()
    value_loss = F.mse_loss(value, z)
    return policy_loss, value_loss


def hl_gauss_target(z: torch.Tensor, support: torch.Tensor, sigma_bins: float):
    """The HL-Gauss target: a Gaussian at `z`, integrated over each bin.

    Not a one-hot. The support is ORDINAL -- bin 25 is nearer the truth than bin 3 when
    the outcome falls in bin 24 -- and a one-hot target says nothing about that, so the
    head has to rediscover the ordering from scratch. Spreading the mass over
    neighbouring bins is label smoothing that respects the order, which is what
    Farebrother et al. found carries most of the benefit.

    Computed from the normal CDF at the bin EDGES rather than by evaluating the density
    at bin centres: the integral is what "probability this bin" means, the two differ
    where sigma is comparable to the bin width (which is the regime this runs in), and
    only the integral sums to one without a fudge.
    """
    if support.numel() < 2:
        raise ValueError("a categorical value head needs at least two bins")
    half = (support[1] - support[0]) / 2.0
    edges = torch.cat((support[:1] - half, support + half))
    sigma = sigma_bins * float(support[1] - support[0])
    scaled = (edges.unsqueeze(0) - z.unsqueeze(1)) / (sigma * math.sqrt(2.0))
    cdf = 0.5 * (1.0 + torch.erf(scaled))
    # THE OUTER EDGES ARE UNBOUNDED, which is what keeps the target unbiased at the ends.
    #
    # At z = +/-1 -- "most of this corpus" -- a quarter of the Gaussian falls beyond the
    # support. The first draft renormalised, spreading that mass PROPORTIONALLY over
    # every bin, all of which lie inward: the target's mean came back 0.9852 for a
    # certain win, a 1.5% compression at exactly the decisive positions, which would put
    # this arm's values on a different scale from the tanh champion for every Q
    # comparison and every value-vs-oracle number.
    #
    # Taking the outermost edges as -inf and +inf instead assigns the clipped mass to
    # the NEAREST bin, which is where it belongs: the row still sums to one exactly, by
    # construction rather than by division, and the mean stays on z.
    cdf[:, 0] = 0.0
    cdf[:, -1] = 1.0
    return cdf[:, 1:] - cdf[:, :-1]


def categorical_value_loss(
    value_logits: torch.Tensor,
    z: torch.Tensor,
    support: torch.Tensor,
    sigma_bins: float = HL_GAUSS_SIGMA_BINS,
) -> torch.Tensor:
    """Cross-entropy of the bin distribution against the HL-Gauss target.

    Reported on the same scale as nothing else here -- it is a cross-entropy in nats,
    not an MSE -- so a run that switches heads has a discontinuity in `valueLoss` and
    the two are not comparable. Compare value error against the oracle instead.
    """
    target = hl_gauss_target(z, support, sigma_bins)
    return -(target * F.log_softmax(value_logits, dim=-1)).sum(dim=-1).mean()


def aux_losses(
    margin: torch.Tensor,
    wall_map: torch.Tensor,
    plies: torch.Tensor,
    margin_target: torch.Tensor,
    wall_map_target: torch.Tensor,
    plies_target: torch.Tensor,
    valid: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """The three auxiliary losses, each reported separately so they can be watched apart.

    `valid` is a per-sample 0/1 weight. It is NOT decoration: a ply-capped game has no
    finished race, so its margin and plies-to-end are censored rather than merely noisy,
    and training on them teaches the head that a cut-off game ended in a dead heat. Those
    rows come in with valid=0 and must contribute exactly nothing.

    Every loss divides by the number of VALID samples, not the batch size, so the
    effective learning rate on these heads does not quietly drop in batches that happen to
    carry more capped games.
    """
    denom = valid.sum().clamp_min(1.0)

    def masked_mean(per_sample: torch.Tensor) -> torch.Tensor:
        return (per_sample * valid).sum() / denom

    margin_loss = masked_mean(F.smooth_l1_loss(margin, margin_target, reduction="none"))
    plies_loss = masked_mean(F.smooth_l1_loss(plies, plies_target, reduction="none"))
    # Mean over the 128 slots first, so the wall map does not out-weigh the two scalars
    # by a factor of 128 simply for having more outputs.
    wall_per_sample = F.binary_cross_entropy_with_logits(
        wall_map, wall_map_target, reduction="none"
    ).mean(dim=-1)
    wall_loss = masked_mean(wall_per_sample)
    return {"margin": margin_loss, "wall_map": wall_loss, "plies": plies_loss}


def state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    """Digest the inference tensors in sorted key order, omitting num_batches_tracked
    suffixes because eval-mode batch normalization never reads those counters.

    Each tensor starts with one ASCII line of compact JSON [key, dtype, shape]
    (dtype as its torch string, shape as a list), followed by its raw contiguous
    CPU bytes in row-major order. The header fixes the length of the byte payload.
    """
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        if key.endswith("num_batches_tracked"):
            continue
        tensor = state_dict[key].detach().to("cpu").contiguous()
        header = json.dumps([key, str(tensor.dtype), list(tensor.shape)], separators=(",", ":"))
        digest.update((header + "\n").encode("ascii"))
        # Flatten first so the byte view also works for zero-dimensional tensors.
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def architecture_from_state(state: dict) -> dict:
    """Read the optional architecture back OUT of a checkpoint's parameters.

    Derived rather than stored, so it works on every checkpoint ever written here and
    cannot disagree with the tensors it describes. A stored field would need the writer
    and the reader to stay in step, and a checkpoint whose label said "classic" while
    carrying pooling parameters is precisely the kind of well-formed lie this codebase
    keeps paying for.

    Every construction site that rebuilds a net to load a checkpoint into -- the
    exporters and the server's export path -- goes through this, because building a
    classic net for a pooling checkpoint raises on a strict load, and on the server that
    happens AFTER the checkpoint is committed.
    """
    gpool_blocks = tuple(sorted({
        int(key.split(".")[1]) for key in state if ".gpool." in key
    }))
    head = state.get("value_fc2.weight")
    value_bins = int(head.shape[0]) if head is not None and head.shape[0] > 1 else 0
    return {"gpool_blocks": gpool_blocks, "value_bins": value_bins}


def load_state_dict_with_aux(model: QuoridorZeroNet, state: dict) -> dict[str, list[str]]:
    """Load a checkpoint that may predate the auxiliary heads.

    The plain `load_state_dict` is strict on purpose -- a shape or key mismatch means the
    architecture moved under us, and silently loading the overlap would warm-start part of
    a net and randomise the rest. That strictness is kept for everything EXCEPT the aux
    heads, which is the one difference we deliberately introduce: an aux arm seeds from a
    champion checkpoint that has no aux parameters, and refusing it would make the whole
    experiment unstartable.

    So: every non-aux key must be present and match exactly (unchanged strictness), aux
    keys may be absent (they keep their zero init), and any UNEXPECTED key is still an
    error -- a checkpoint carrying parameters this model does not have is the
    architecture-moved case, not a warm start.
    """
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state.keys())

    unexpected = sorted(ckpt_keys - model_keys)
    if unexpected:
        raise ValueError(f"checkpoint has parameters this model does not: {unexpected}")

    missing = sorted(model_keys - ckpt_keys)
    # Two families may be absent, and for the same reason: both are OPT-IN additions a
    # champion checkpoint predates, so refusing them would make the arm that tests them
    # unstartable. Everything else missing is the architecture-moved case and still an
    # error -- silently loading the overlap would warm-start part of a net and randomise
    # the rest, which is worse than either alternative and far harder to see.
    #
    # `gpool` is a TRUNK addition rather than a head, and it is admitted here on the
    # strength of its zero initialisation: a fresh GlobalPoolBias contributes exactly
    # nothing, so a net that loads one is bit-identical to the checkpoint it came from
    # until training moves it. A non-zero-init trunk addition would NOT be safe to admit
    # this way, and this comment is the reason to check before adding the next one.
    # A CATEGORICAL VALUE HEAD REPLACES THE SCALAR ONE, so its final layer cannot be
    # loaded from a champion: the shapes differ by construction (1 output against K).
    # Those keys are dropped and start fresh, which is not a compromise -- it is what
    # the arm is testing, and its control is the heads-reset arm for exactly this
    # reason. The support is a fixed buffer, not learned, so the model's own is right.
    #
    # Narrowly scoped on purpose: ONLY the value head's final layer, and ONLY when this
    # model is categorical and the checkpoint is not. Any other shape mismatch is the
    # architecture-moved case and still raises below.
    fresh_value: list[str] = []
    if getattr(model, "value_bins", 0):
        model_state = model.state_dict()
        # The checkpoint must be SCALAR. Testing only "the shapes differ" also accepts a
        # 21-bin checkpoint into a 51-bin model, silently discarding a trained
        # categorical head to start it from random -- and the accidental guard that
        # currently blocks that (value_support's own size mismatch) evaporates for a
        # filtered state dict, which is what inference-server.py builds by comprehension
        # on two separate paths.
        incoming = state.get("value_fc2.weight")
        scalar_checkpoint = incoming is not None and incoming.shape[0] == 1
        if incoming is not None and not scalar_checkpoint:
            if incoming.shape != model_state["value_fc2.weight"].shape:
                raise ValueError(
                    f"checkpoint has a {incoming.shape[0]}-bin value head and this model "
                    f"has {model_state['value_fc2.weight'].shape[0]}; that is an "
                    "architecture change, not a warm start"
                )
        if scalar_checkpoint:
            for key in ("value_fc2.weight", "value_fc2.bias"):
                if key in state and state[key].shape != model_state[key].shape:
                    fresh_value.append(key)
        for key in fresh_value:
            state = {k: v for k, v in state.items() if k != key}
        ckpt_keys = set(state.keys())
        unexpected = sorted(ckpt_keys - model_keys)
        missing = sorted(model_keys - ckpt_keys)

    # Pooling is ALL OR NOTHING. A checkpoint with pooling on some other set of blocks
    # is a differently-shaped network, not a seed: admitting it would quietly reinitialise
    # the blocks that differ, and the `.gpool.` substring cannot tell that apart from
    # "seeded from a classic net" on its own.
    ckpt_gpool = {k for k in ckpt_keys if ".gpool." in k}
    model_gpool = {k for k in model_keys if ".gpool." in k}
    if ckpt_gpool and ckpt_gpool != model_gpool:
        raise ValueError(
            "checkpoint carries pooling on a different set of blocks than this model; "
            "that is an architecture change, not a warm start"
        )
    # A CATEGORICAL CHECKPOINT MUST CARRY ITS SUPPORT, AND IT MUST MATCH. The support is
    # a fixed buffer, so a checkpoint that omits it loads clean and the model keeps its
    # OWN -- and a model whose support runs to 1.0638 reading a checkpoint trained
    # against one that stopped at 1.0 misreads every value by a scale factor, with
    # nothing anywhere reporting it. That is the hazard the buffer's own comment names,
    # so it is checked rather than trusted.
    incoming_head = state.get("value_fc2.weight")
    if incoming_head is not None and incoming_head.shape[0] > 1:
        incoming_support = state.get("value_support")
        if incoming_support is None:
            raise ValueError(
                "a categorical checkpoint must carry value_support; without it this "
                "model would silently use its own and misread every value"
            )
        own = model.state_dict().get("value_support")
        # BOTH ON ONE DEVICE BEFORE COMPARING. The checkpoint is loaded with
        # map_location="cpu" while the model lives on the GPU, so comparing them
        # directly raises "Expected all tensors to be on the same device" -- from inside
        # a guard whose whole purpose is to produce a clear refusal.
        #
        # It cost nl-cat three iterations and thirteen hours. The check fires only when
        # the checkpoint CARRIES a support, which is categorical warm-starting from
        # categorical: iteration 1 seeds from the scalar champion and skips it, so the
        # arm trained once, looked healthy, and then failed every iteration after with
        # 1280 games of self-play burnt each time.
        if own is not None and (
            incoming_support.shape != own.shape
            or not torch.allclose(
                incoming_support.detach().cpu(), own.detach().cpu(), atol=1e-6
            )
        ):
            raise ValueError(
                "the checkpoint's value_support differs from this model's; every value "
                "would be read on a different scale"
            )

    optional = tuple(
        k for k in missing
        if k.startswith("aux_") or ".gpool." in k
        or k == "value_support" or k in fresh_value
    )
    required_missing = [k for k in missing if k not in optional]
    if required_missing:
        raise ValueError(f"checkpoint is missing required parameters: {required_missing}")

    model.load_state_dict(state, strict=False)
    fresh_aux = [k for k in optional if k.startswith("aux_")]
    fresh_gpool = [k for k in optional if ".gpool." in k]
    return {"fresh_aux": fresh_aux, "fresh_gpool": fresh_gpool,
            "fresh_value": sorted(fresh_value)}


def load_optimizer_by_name(optimizer, model, saved: dict, saved_model_state: dict) -> int:
    """Restore Adam moments BY PARAMETER NAME, not by position.

    `load_optimizer_with_aux` maps them positionally and documents why that is safe:
    "the aux parameters are constructed last, so they occupy the TAIL". That holds for
    the aux heads and for nothing else.

    A pooling block's parameters are INTERLEAVED into the trunk -- blocks.4.gpool.* sits
    between blocks.4 and blocks.5 -- so every index after the first pooled block shifts,
    and each restored moment lands on a DIFFERENT parameter than the one it was measured
    for. A categorical head keeps the count and changes a shape, which the length check
    does not even look at. Both produce the same thing in production: a RuntimeError deep
    in `optimizer.step()` reading "The size of tensor a (3) must match the size of tensor
    b (128)". That error cost two arms three hours of restarts, and it is not a shape bug
    -- it is Adam's second moment for one weight being applied to another.

    The saved optimizer carries no names, so the saved ORDER is reconstructed from the
    checkpoint's own model state: its architecture is read back out of the tensors, a
    reference net is built, and `named_parameters()` gives the order the saved optimizer
    used. Moments transfer where the name matches AND the shape matches; anything else
    starts fresh, which Adam creates on its first step.

    Returns how many parameters started without moments.
    """
    current = optimizer.state_dict()
    saved_groups = saved.get("param_groups") or []
    if len(saved_groups) != 1 or len(current["param_groups"]) != 1:
        optimizer.load_state_dict(saved)
        return 0

    reference = QuoridorZeroNet(
        channels=model.channels,
        blocks=model.blocks_n,
        aux=any(k.startswith("aux_") for k in saved_model_state),
        **architecture_from_state(saved_model_state),
    )
    saved_names = [name for name, _ in reference.named_parameters()]
    saved_ids = list(saved_groups[0]["params"])
    saved_state = saved.get("state", {})
    # Keys arrive as ints from a live optimizer and as ints or strings from JSON-ish
    # round trips; normalise before matching.
    by_position = {}
    for key, value in saved_state.items():
        by_position[int(key)] = value
    name_to_moments = {}
    for position, param_id in enumerate(saved_ids):
        if position < len(saved_names) and int(param_id) in by_position:
            name_to_moments[saved_names[position]] = by_position[int(param_id)]

    current_ids = list(current["param_groups"][0]["params"])
    patched_state = {}
    fresh = 0
    for position, (name, param) in enumerate(model.named_parameters()):
        moments = name_to_moments.get(name)
        # The shape check is not belt-and-braces: a name can survive an architecture
        # change while its tensor does not, which is exactly `value_fc2` going from one
        # output to fifty-one.
        if moments is not None and all(
            not torch.is_tensor(v) or v.shape == param.shape
            for k, v in moments.items() if k in ("exp_avg", "exp_avg_sq")
        ):
            patched_state[current_ids[position]] = moments
        else:
            fresh += 1
    optimizer.load_state_dict({
        "state": patched_state,
        "param_groups": [{**saved_groups[0], "params": current_ids}],
    })
    return fresh


def load_optimizer_with_aux(optimizer, saved: dict) -> int:
    """Load Adam state from a checkpoint that may predate the auxiliary heads.

    Same problem as `load_state_dict_with_aux`, one layer down and easy to miss because
    the model load succeeds first: the champion's optimizer state covers the base
    parameters only, and an aux net has six more, so a plain load raises "a parameter
    group that doesn't match the size of optimizer's group". Dropping the optimizer state
    entirely would be worse than the mismatch -- a warm start without Adam moments is the
    silent-reset class this project already paid for.

    The aux parameters are constructed last, so they occupy the TAIL of the parameter
    list; the saved entries line up with the head of it. The group is widened to the
    current parameter set and the tail is left without state, which Adam creates on its
    first step -- fresh moments for new parameters, restored moments for old ones.

    Returns how many parameters started without moments (0 on an exact match).
    """
    current = optimizer.state_dict()
    saved_groups = saved.get("param_groups") or []
    if len(saved_groups) != 1 or len(current["param_groups"]) != 1:
        optimizer.load_state_dict(saved)          # not the shape this helper is for
        return 0
    saved_ids = list(saved_groups[0]["params"])
    current_ids = list(current["param_groups"][0]["params"])
    if len(saved_ids) == len(current_ids):
        optimizer.load_state_dict(saved)
        return 0
    if len(saved_ids) > len(current_ids):
        raise ValueError(
            f"checkpoint optimizer covers {len(saved_ids)} parameters, this model has "
            f"{len(current_ids)} -- the architecture shrank, which is not a warm start")
    patched = {
        "state": saved.get("state", {}),
        "param_groups": [{**saved_groups[0], "params": current_ids}],
    }
    optimizer.load_state_dict(patched)
    return len(current_ids) - len(saved_ids)


def target_entropy(policy_target: torch.Tensor) -> torch.Tensor:
    """Mean entropy of the target distributions — the floor of the policy
    cross-entropy. CE can never drop below this, so an overfit check must
    watch `CE - H(target)` (the KL), not CE itself."""
    safe = policy_target.clamp_min(1e-12)
    return -(policy_target * safe.log()).sum(dim=-1).mean()


def l2_penalty(model: QuoridorZeroNet, weight_decay: float) -> torch.Tensor:
    if weight_decay == 0.0:
        return torch.zeros((), device=next(model.parameters()).device)
    total = None
    for _, param in model.decay_parameters():
        term = param.pow(2).sum()
        total = term if total is None else total + term
    return weight_decay * total


def pick_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
