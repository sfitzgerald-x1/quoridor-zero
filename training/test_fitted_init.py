#!/usr/bin/env python3
"""Fitted init: bring a lever's new tensors up to a magnitude where they DO something.

Run: .venv/bin/python test_fitted_init.py

The campaign's most expensive mistake was applying the champion's MAINTENANCE dose --
1200 steps at 2e-5, tuned to keep a converged net from drifting -- to arms carrying
new, zero- or randomly-initialised parameters. Measured on the real checkpoints:

  nl-gpool  pooling fc.weight rms 0.0003-0.0019 vs trunk conv 0.023-0.029, after 24
            iterations (~27,600 steps). The branch it gates contributed nothing, so
            the arm was its own control and a null would have meant nothing.
  nl-reset  policy CE 0.94-0.98 at iteration 30 vs controls' 0.85-0.89; read -22.4 and
            -56.1 Elo against two controls that are equivalent to each other (-0.7).
  nl-cat    value output sd 0.032 vs 0.77.

Three arms, ~15 GPU-hours, no interpretable result. `lever_engagement` answers the
question that would have caught all three, costs no GPU, and is a property of the
checkpoint alone.
"""
import sys

import copy
import math
import re

import torch

import train as _t
from model import (GPOOL_BLOCKS_DEFAULT, VALUE_BINS_DEFAULT, WALL_MAP_SIZE,
                   QuoridorZeroNet)

FAIL = 0
def check(name, ok):
    global FAIL
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAIL += 1


def clauses(msg):
    """The clause names the guard says fired. Asserting on these rather than on the
    message text is what makes each bound individually mutation-testable: sibling
    clauses fire together on any fixture strong enough to trip one, so a test that
    matched the message passed on a refusal its neighbour produced."""
    import re
    found = re.search(r"\[clauses: ([^\]]*)\]", msg)
    return set(found.group(1).split(", ")) if found else set()


def fake_data(config_net, n=16384, seed=3):
    """A tiny in-memory Batchset-alike: sample() is the only surface used.

    `seed` exists so a HELD-OUT set can be built: the guard's probe must come from
    positions the fit never trains on, and two calls with the same seed produce the
    same 16384 rows -- which is not held out, only a different object.
    """
    torch.manual_seed(seed)
    feats = torch.randn(n, 10 * 81)
    # THE POLICY TARGET IS LEARNABLE AND PEAKED, for the same reason z is: against noise
    # the best possible head is the uniform one, so "the fitted policy is no better than
    # uniform" is a property of the fixture and refuses every correct fit. Real targets
    # are MCTS visit counts, which are neither uniform nor unlearnable.
    pol = torch.softmax(feats[:, :209] * 2.5, dim=1)
    # ...and the mask has ZEROS in it. With every action legal, a guard that forgets the
    # mask scores identically to one that applies it, so the masking could be dropped
    # from both the entropy and the KL with nothing to show for it.
    mask = torch.ones(n, 209)
    mask[:, ::7] = 0.0
    pol = pol * mask
    pol = pol / pol.sum(dim=1, keepdim=True)
    # z must be LEARNABLE from the features, or the correct fit is a constant and the
    # value head's spread should fall, not rise. The first version of this fixture used
    # random z and then asserted the spread grew -- an assertion the code was right to
    # fail.
    #
    # ...and only PARTLY learnable, which is the harder half of the same lesson. With z
    # a deterministic function of the features a fresh value head reaches the champion's
    # error at any dose, so every bar calibrated against this fixture is a bar about the
    # fixture. It is a real game: the outcome is a win or a loss, decided by a position
    # that only shifts the odds. Measured on three real corpora a real pool champion's
    # value MSE sits at 0.585-0.679 of var(z); the best possible head here sits at 0.657.
    outcome = torch.sigmoid(feats[:, :81].mean(dim=1) * 16.0)
    z = torch.where(torch.rand(n, generator=torch.Generator().manual_seed(11)) < outcome,
                    1.0, -1.0)

    class D:
        # `features` and `__len__` are what the guard's overlap check reads. Without them
        # it is skipped, and a check the suite never runs is a check that is not there.
        features = feats.view(n, 10, 9, 9)

        def __len__(self):
            return n

        def sample(self, batch_size, generator, symmetry=None):
            idx = torch.randint(0, n, (batch_size,), generator=generator)
            return (feats[idx].view(batch_size, 10, 9, 9), pol[idx], mask[idx], z[idx])
    return D()


# THE HELD-OUT SET every call below probes on. A different seed, so it shares no position
# with the fit's data: drawn from the fit's own corpus the probe certifies memorisation
# rather than learning, which on real data was the difference between a value head
# reading 0.081 and the same head reading 0.827 on unseen games.
HOLDOUT = fake_data(None, seed=904)


def learnable_value_data(config_net, n=16384, seed=3):
    """The same fixture with a DETERMINISTIC outcome, for the value clause's accept side.

    This one is deliberately NOT game-like, and it is here because the game-like fixture
    cannot exercise both sides of the value bar. With a near-coin-flip outcome over 16384
    positions a 32x3 net cannot learn E[z|x] well enough for a refitted readout to look
    recovered: measured, its blind head reads 0.803 held-out against its champion's 0.884
    -- the fresh head is BETTER than the trained one -- and two probes of one network read
    0.80 and 1.05. Nothing calibrated on that means anything.

    So the two fixtures split the work. The noisy one drives the REFUSALS, where it is
    faithful; this one drives the ACCEPTANCES, where it is merely sufficient. Neither
    calibrates the bar: the 0.75-of-var(z) threshold comes from 31 fits on two real pool
    champions with a game-level held-out probe, where a recovered readout lands at
    0.570-0.727 and the fits that leave the arm recovering land at 0.743-0.850.
    """
    torch.manual_seed(seed)
    feats = torch.randn(n, 10 * 81)
    pol = torch.softmax(feats[:, :209] * 2.5, dim=1)
    mask = torch.ones(n, 209)
    mask[:, ::7] = 0.0
    pol = pol * mask
    pol = pol / pol.sum(dim=1, keepdim=True)
    z = torch.tanh(feats[:, :81].mean(dim=1) * 8.0)

    class D:
        features = feats.view(n, 10, 9, 9)

        def __len__(self):
            return n

        def sample(self, batch_size, generator, symmetry=None):
            idx = torch.randint(0, n, (batch_size,), generator=generator)
            return (feats[idx].view(batch_size, 10, 9, 9), pol[idx], mask[idx], z[idx])
    return D()


LEARNABLE_HOLDOUT = learnable_value_data(None, seed=904)


def champion_quality_data(config_net=None, n=16384, seed=3, sigma=0.72):
    """A third fixture, whose LANDING is where a real champion's is.

    The other two are the extremes and neither lands in between: the game-like outcome
    is a coin flip this net cannot approach -- its own champion sits at 0.79 of var(z)
    and refits land 0.81-0.93 -- while the deterministic one is learned to 0.06. So no
    check in this suite ever landed anywhere near the bar, and the bar could have been
    moved from 0.75 to 0.55 with every one of them still green.

    Measured on real corpora a pool champion's value head sits at 0.585-0.679 of var(z).
    Here the outcome is a learnable signal plus noise the network cannot ever predict:
    the irreducible floor is 0.596 of var(z), this fixture's own champion reads 0.659,
    and a refitted readout reaches 0.628-0.638. That is what recovery looks like, and
    the bar has to accept it -- which is the half round 6 got wrong, refusing a real
    champion's own head on 44 to 56 of 60 probes.
    """
    torch.manual_seed(seed)
    feats = torch.randn(n, 10 * 81)
    pol = torch.softmax(feats[:, :209] * 2.5, dim=1)
    mask = torch.ones(n, 209)
    mask[:, ::7] = 0.0
    pol = pol * mask
    pol = pol / pol.sum(dim=1, keepdim=True)
    signal = torch.tanh(feats[:, :81].mean(dim=1) * 8.0)
    z = signal + torch.randn(n, generator=torch.Generator().manual_seed(seed + 5)) * sigma

    class D:
        features = feats.view(n, 10, 9, 9)

        def __len__(self):
            return n

        def sample(self, batch_size, generator, symmetry=None):
            idx = torch.randint(0, n, (batch_size,), generator=generator)
            return feats[idx].view(batch_size, 10, 9, 9), pol[idx], mask[idx], z[idx]
    return D()


BAND_HOLDOUT = champion_quality_data(None, seed=904)



# A CONVERGED CHAMPION, small enough to build in a unit test. Every arm this function
# serves warm-starts from one, and it is the only fixture on which a READOUT lever means
# anything: on a random trunk a fresh value head cannot beat "always predict the mean"
# however long it is fitted, because the features it reads carry nothing -- so the
# guard's absolute bars would be measuring the fixture, not the fit.
# ...and it must be a champion by the RATIOS a real one has, or every bar calibrated
# against it is a bar about the fixture. At 16x2 over 256 records it memorised the
# outcome (value error 0.0001 of var(z), against a real champion's 0.585-0.679) and its
# policy never converged. This one reads 0.208 of uniform on the policy -- real
# champions read 0.26-0.27 -- and 0.79 of var(z) on the value. It costs ~45s, so it is
# built once per configuration and copied.
_CHAMPIONS = {}


def graft_champion(**kw):
    """A champion trained WITHOUT the branch, then grafted -- which is what the arm does.
    Building the champion with a zero-initialised gate already present lets that gate come
    alive during the champion's own training, so zeroing it afterwards leaves a trunk
    adapted to something that is no longer there: the policy then reads 0.679 of uniform
    before the fit has done anything, where the real graft reads the champion's own 0.208.
    A fixture in that state cannot exercise the scoping on the absolute policy bar at all,
    because it looks blind from the start."""
    plain, data = make_champion(**kw)
    net = QuoridorZeroNet(channels=32, blocks=3, gpool_blocks=(1,), **kw)
    net.load_state_dict(plain.state_dict(), strict=False)
    return net, data


def make_champion(steps=1200, learnable_value=False, data_fn=None, **kw):
    key = (steps, learnable_value, getattr(data_fn, "__name__", None),
           tuple(sorted(kw.items())))
    if key not in _CHAMPIONS:
        torch.manual_seed(1)
        net = QuoridorZeroNet(channels=32, blocks=3, **kw)
        data = (data_fn or (learnable_value_data if learnable_value else fake_data))(net)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        gen = torch.Generator().manual_seed(1)
        for _ in range(steps):
            _t.train_step(net, opt, data.sample(64, gen), 0.0, None, None)
        _CHAMPIONS[key] = (net, data)
    net, data = _CHAMPIONS[key]
    return copy.deepcopy(net), data


# ---------------------------------------------------------------- engagement measure
# TWO measures, because magnitude alone catches one of the three failures. Measured on a
# fresh net: a maximally value-blind categorical head (output sd 0.0010 against the
# champion's 0.77) reported 4.27x the trunk's magnitude, and a BatchNorm scale reported
# 58.76 -- so "healthy" spanned 0 to 58.8 and no threshold over it meant anything.
# `vs_init` puts every tensor type on one scale where ~1.0 is "still at init", and the
# functional measure speaks for the zero-init case, which has no init scale to divide by.
net = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
fresh = [n for n, _ in net.named_parameters() if ".gpool." in n]
probe = torch.randn(48, 10, 9, 9)
eng = _t.lever_engagement(net, fresh, batch=probe)
zero_gated = [n for n in fresh if n.endswith("fc.weight")]
check("a zero-initialised gate reports vs_init 0, not a trunk ratio",
      all(eng["tensors"][n]["vs_init"] == 0.0 for n in zero_gated))

bn = _t.lever_engagement(net, ["stem_bn.weight"])["tensors"]["stem_bn.weight"]["vs_init"]
check(f"a BatchNorm scale reads 1.0 at init, not 58.8 ({bn:.2f})", abs(bn - 1.0) < 1e-6)

blind = QuoridorZeroNet(value_bins=VALUE_BINS_DEFAULT)
be = _t.lever_engagement(blind, ["value_fc2.weight"], batch=probe)
check("a fresh head reads ~1.0 by magnitude -- which is why magnitude is not enough",
      abs(be["tensors"]["value_fc2.weight"]["vs_init"] - 1.0) < 0.1)
check("...and the FUNCTIONAL measure exposes it as value-blind",
      be["function"]["value_sd"] < 0.05)

check("an unrecognised name is reported, not silently dropped",
      "typo.weight" in _t.lever_engagement(net, ["typo.weight"])["skipped"])

# ---------------------------------------------------------------- the fit itself
net2 = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
trunk_before = {n: p.clone() for n, p in net2.named_parameters()
                if n.startswith(("stem", "blocks")) and ".gpool." not in n}
bn_before = net2.stem_bn.running_mean.clone()
gen = torch.Generator().manual_seed(5)
res = _t.fit_fresh_tensors(net2, fake_data(net2), fresh,
                           steps=40, lr=1e-3, batch_size=32, generator=gen, holdout=HOLDOUT)

check("the fit ran", res["steps"] == 40)
grew = [n for n in zero_gated
        if res["after"]["tensors"][n]["rms"] > res["before"]["tensors"][n]["rms"]]
check("every zero-initialised gate actually grew", len(grew) == len(zero_gated))
check("...to a magnitude the maintenance dose never reached",
      all(res["after"]["tensors"][n]["vs_init"] > 0.05 for n in zero_gated))

check("the TRUNK is bit-identical afterwards",
      all(torch.equal(p, trunk_before[n]) for n, p in net2.named_parameters()
          if n in trunk_before))
# ...but its NORMALISERS are deliberately re-estimated, because this lever reaches the
# trunk. A grafted branch moves the activations every downstream BatchNorm describes,
# and restoring the statistics it invalidated is what made the served network wrong:
# on the real 128x15 trunk, blocks.4.bn2.running_mean went from rms 0.045 to 2.7-3.2
# with the gate live, and eval-mode policy KL read 29.8 against the champion's 0.75.
check("...while its BatchNorm statistics ARE re-estimated (a trunk lever invalidates them)",
      not torch.equal(net2.stem_bn.running_mean, bn_before))
# The optimizer only ever holds the fresh parameters, so "the trunk is unchanged" holds
# even if nothing is frozen. Freezing is what stops the trunk ACCUMULATING gradients --
# wasted compute, and one line away from being updated by a future edit that widens the
# optimizer. Assert it observably: a parameter frozen for the whole fit has no .grad.
check("the trunk accumulated NO gradients during the fit",
      all(p.grad is None or float(p.grad.abs().sum()) == 0.0
          for n, p in net2.named_parameters() if n in trunk_before))
check("the fresh tensors DID accumulate gradients",
      any(p.grad is not None and float(p.grad.abs().sum()) > 0.0
          for n, p in net2.named_parameters() if n in set(fresh)))
check("requires_grad is restored on every parameter",
      all(p.requires_grad for p in net2.parameters()))
check("the model is left in train mode", net2.training)

# ---------------------------------------------------------------- other levers
# ONE probe batch, measured on both sides. This compared two forward passes on
# DIFFERENT random batches drawn from the global RNG, at a dose that moved the head by
# 4-9%: a review re-seeded it and it held on 6 of 12 seeds, passing only because the
# fixed seed sequence landed well. The dose is now one that engages the head (6.5-7.9x
# on 12 of 12 seeds) and the batch is the same on both sides, so the number means the
# fit and not the draw.
cat, cat_data = make_champion(value_bins=VALUE_BINS_DEFAULT, learnable_value=True)
cat.value_fc2.reset_parameters()          # the lever: a fresh categorical readout
cat_fresh = ["value_fc2.weight", "value_fc2.bias"]
gen2 = torch.Generator().manual_seed(6)
cat_probe = LEARNABLE_HOLDOUT.sample(2048, torch.Generator().manual_seed(77))
cat_before = _t.lever_engagement(cat, cat_fresh, batch=cat_probe)["function"]
_t.fit_fresh_tensors(cat, cat_data, cat_fresh, steps=1200, lr=1e-2,
                     batch_size=64, generator=gen2, holdout=LEARNABLE_HOLDOUT)
cat_after = _t.lever_engagement(cat, cat_fresh, batch=cat_probe)["function"]
check(f"a categorical head becomes less value-blind "
      f"(sd {cat_before['value_sd']:.4f} -> {cat_after['value_sd']:.4f})",
      cat_after["value_sd"] > cat_before["value_sd"])
# ...and the spread is not the thing that matters: a head pinned to +-1 has a fine
# spread and is further from the outcome than the one it replaced. The ERROR is.
# ...and THIS check is the test's own, not the guard's bar: it asks whether the fit moved
# the head toward the outcomes on this fixture, where the champion's own head sits at 0.79
# of var(z) against a real one's 0.585-0.679. The guard's bar is where the head LANDS
# against var(z) (train.py), which is the quantity that does not move with the init.
check(f"...and closer to the outcomes (MSE {cat_before['value_mse']:.4f} -> "
      f"{cat_after['value_mse']:.4f}, a {100 * (1 - cat_after['value_mse'] / cat_before['value_mse']):.0f}% "
      f"reduction; constant is {cat_after['target_value_var']:.4f})",
      cat_after["value_mse"] < 0.7 * cat_before["value_mse"])

# ---------------------------------------------------------------- fails LOUD, not open
# The first version dropped an unrecognised name and returned before its own log line,
# so a typo produced a run bit-identical to no fit at all with nothing printed. The arm
# then spent 30 iterations producing exactly the uninterpretable null this function
# exists to prevent. The first version of THIS test codified that as intended.
quiet = QuoridorZeroNet()
try:
    _t.fit_fresh_tensors(quiet, fake_data(quiet), ["blocks.3.gpool.fc.wieght"], steps=10,
                         lr=1e-3, batch_size=32, generator=torch.Generator().manual_seed(8), holdout=HOLDOUT)
    check("a misspelled tensor name is REFUSED, not silently skipped", False)
except ValueError as exc:
    check("a misspelled tensor name is REFUSED, not silently skipped",
          "not parameters of this model" in str(exc))

r = _t.fit_fresh_tensors(quiet, fake_data(quiet), [], steps=40, lr=1e-3,
                         batch_size=32, generator=torch.Generator().manual_seed(7), holdout=HOLDOUT)
check("no fresh tensors is a no-op that still reports itself", r["steps"] == 0)

# ---------------------------------------------------------------- a wrecked fit is caught
# Driven too hard, the fit grows the new tensors AND destroys the network -- and every
# magnitude it reports goes UP, so the only signal is the loss.
wreck = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
try:
    _t.fit_fresh_tensors(wreck, fake_data(wreck), fresh, steps=60, lr=5.0, batch_size=32,
                         generator=torch.Generator().manual_seed(11), holdout=HOLDOUT)
    check("a wrecked fit is REFUSED (magnitude, since the loss can end lower)", False)
except ValueError as exc:
    check("a wrecked fit is REFUSED (by magnitude: the loss can end LOWER)",
          "diverged" in str(exc))

# ---------------------------------------------------------------- exactly one difference
# The arm must differ from its control in the lever and nothing else. The fit consumes a
# CHILD generator, so the arm's own data stream is not advanced relative to its control's.
g_fit = torch.Generator().manual_seed(21)
g_ctl = torch.Generator().manual_seed(21)
net5 = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
_t.fit_fresh_tensors(net5, fake_data(net5), fresh, steps=20, lr=1e-3, batch_size=32,
                     generator=g_fit, holdout=HOLDOUT)
check("the arm's own generator is not advanced by the fit",
      g_fit.get_state().equal(g_ctl.get_state()))

# ---------------------------------------------------------------- buffers, precisely
# Keying the exemption to modules that DIRECTLY own a named parameter reverted a new
# branch's own BatchNorm statistics when only its gate was named -- it was fitted against
# batch variance ~0.33 then served normalising by 1.0, contributing ~3x what was fitted.
whole = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
_t.fit_fresh_tensors(whole, fake_data(whole), fresh, steps=30, lr=1e-3, batch_size=32,
                     generator=torch.Generator().manual_seed(31), holdout=HOLDOUT)
check("a wholly-new branch keeps its OWN adapted statistics",
      not torch.equal(whole.blocks[4].gpool.bn.running_var,
                      torch.ones_like(whole.blocks[4].gpool.bn.running_var)))
# A READOUT lever leaves the trunk's inputs exactly as they were, so nothing is
# re-estimated there and every trunk buffer comes back untouched. This is the half of
# the contract that still holds bit-for-bit.
head_net, head_data = make_champion(learnable_value=True)
head_bufs = {n: b.clone() for n, b in head_net.named_buffers()}
_t.fit_fresh_tensors(head_net, head_data, head_net.reset_heads(), steps=1200, lr=3e-3,
                     batch_size=64, generator=torch.Generator().manual_seed(31),
                     holdout=LEARNABLE_HOLDOUT)
check("...while a READOUT lever restores every buffer it did not create",
      all(torch.equal(b, head_bufs[n]) for n, b in head_net.named_buffers()
          if not n.startswith("value_bn.")))

# ---------------------------------------------------------------- restore fidelity
frozen = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
frozen.policy_conv.weight.requires_grad_(False)   # a pre-frozen parameter
frozen.eval()                                      # arriving in eval mode
_t.fit_fresh_tensors(frozen, fake_data(frozen), fresh, steps=10, lr=1e-3, batch_size=32,
                     generator=torch.Generator().manual_seed(41), holdout=HOLDOUT)
check("a pre-frozen parameter is restored frozen, not blanket-True",
      frozen.policy_conv.weight.requires_grad is False)
check("a net that arrived in eval mode is left in eval mode", not frozen.training)

# ---------------------------------------------------------------- every buffer, not one
bufs = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
snap = {n: b.clone() for n, b in bufs.named_buffers()
        if not n.startswith(tuple(f"blocks.{i}.gpool." for i in GPOOL_BLOCKS_DEFAULT))}
_t.fit_fresh_tensors(bufs, fake_data(bufs), fresh, steps=25, lr=1e-3, batch_size=32,
                     generator=torch.Generator().manual_seed(51), holdout=HOLDOUT)
# EVERY buffer, not just running_mean: the restore is by name over named_buffers(), and
# a trunk lever then re-estimates the normalisers on top. num_batches_tracked is the one
# that is neither -- it is reset by the recalibration, which is what makes the running
# statistics a clean cumulative average rather than a blend with what came before.
check("a trunk lever re-estimates every normaliser, not just the first",
      all(not torch.equal(b, snap[n]) for n, b in bufs.named_buffers()
          if n in snap and n.endswith("running_var") and "stem" not in n
          and ".gpool." not in n))

# --- 13. THE THREE FINDINGS OF THE SECOND REVIEW
# B1: a fit can destroy the network while every magnitude stays under the bound and the
# quintile loss IMPROVES -- the damage lands in the first quintile, inflating it. At
# lr 0.05 the largest tensor read 11.95 against a bound of 100 and the value head was
# left emitting a constant. The functional measure was added because magnitude misses
# this, and the guard was then left deciding on magnitude.
wreck2 = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
try:
    # `probe` is a bare features tensor, which cannot carry the targets the policy
    # clause needs -- so the function must UPGRADE it to a full sample rather than drop
    # the clause. Passing one here keeps that path exercised.
    # lr 1.0, not 0.05. At 0.05 this fit is no longer a wreck, and the reason is the
    # round that added the recalibration: what looked like a destroyed network was the
    # BatchNorm statistics the graft had invalidated and the fit had restored.
    _t.fit_fresh_tensors(wreck2, fake_data(wreck2), fresh, steps=60, lr=1.0,
                         batch_size=32, generator=torch.Generator().manual_seed(11),
                         probe_batch=probe, holdout=HOLDOUT)
    check("a fit that wrecks the network is REFUSED (magnitude alone misses it)", False)
except ValueError as exc:
    check("a fit that wrecks the network is REFUSED (magnitude alone misses it)",
          clauses(str(exc)) & {"blow-up", "policy-away", "value-away", "policy-uniform"})

# B3: named_parameters() is a generator, so the natural caller idiom was exhausted by
# the unknown-name check -- twelve valid names became zero and the arm ran unfitted.
gen_net = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
gen_res = _t.fit_fresh_tensors(
    gen_net, fake_data(gen_net),
    (n for n, _ in gen_net.named_parameters() if ".gpool." in n),
    steps=20, lr=1e-3, batch_size=32, generator=torch.Generator().manual_seed(5), holdout=HOLDOUT)
check("a GENERATOR of names is not consumed by the validity check",
      gen_res["steps"] == 20)

# S5: a repeated name would be stepped once per repeat, at a multiple of the stated rate.
dup_net = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
try:
    _t.fit_fresh_tensors(dup_net, fake_data(dup_net), fresh + fresh[:1], steps=5,
                         lr=1e-3, batch_size=32, generator=torch.Generator().manual_seed(6), holdout=HOLDOUT)
    check("a duplicated name is REFUSED", False)
except ValueError as exc:
    check("a duplicated name is REFUSED", "duplicate" in str(exc))

# --- 14. EVERY CLAUSE OF THE GUARD, SEPARATELY.
# A review deleted each clause in turn and the suite stayed green on ten of sixteen
# mutations: the value-sd clause, the entropy clause, the rising-loss clause, the NaN
# clause, the whole entropy measurement, and the R2 buffer fix all reverted silently.
# A guard whose clauses are not individually exercised is a guard with one clause.

def fit(net_, names, **kw):
    # lr 3e-3, not 1e-3: at 40 steps the latter leaves the gpool gates at 0.06 of their
    # own initialisation scale, which the engagement floor refuses -- correctly, since
    # that is about the magnitude the dead arm reached. A helper whose default dose does
    # not clear the guard cannot be used to test anything else. 1e-2 is too far the
    # other way on an untrained trunk: the policy KL rises and the fit is refused for
    # damage, which is also correct. 3e-3 x 40 puts the gates at 0.59-0.67.
    kw.setdefault("batch_size", 32); kw.setdefault("steps", 40); kw.setdefault("lr", 3e-3)
    kw.setdefault("generator", torch.Generator().manual_seed(kw.pop("seed", 17)))
    # HOLDOUT unless the caller names one: an accept-path test on the deterministic
    # fixture must probe on the deterministic holdout, or it is scoring one corpus
    # against another and the reading means nothing.
    kw.setdefault("holdout", HOLDOUT)
    data = kw.pop("data", None)
    return _t.fit_fresh_tensors(net_, data if data is not None else fake_data(net_),
                                names, **kw)

def refuses(net_, names, **kw):
    try:
        fit(net_, names, **kw); return ""
    except ValueError as exc:
        return str(exc)

# THE FUNCTIONAL GUARD IS ON BY DEFAULT. It was opt-in, and omitting probe_batch
# reproduced the exact defect it closes -- the suite passed only because its one
# divergence test supplied a probe explicitly.
msg = refuses(QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT), fresh, steps=60, lr=1.0)
check("a wrecked fit is refused WITHOUT an explicit probe_batch",
      bool(clauses(msg) & {"blow-up", "policy-away", "value-away", "policy-uniform"}))

# ...and the derived probe must not disturb the fit: two arms with one seed still agree.
a = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
b = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
b.load_state_dict(a.state_dict())
fit(a, fresh, seed=99); fit(b, fresh, seed=99)
check("two arms with the same seed fit identically",
      all(torch.equal(p, dict(b.named_parameters())[n]) for n, p in a.named_parameters()))
# ...and DIFFERENT seeds must differ. Without this the previous check passed even when
# the child generator ignored the caller's seed entirely -- every arm in a replicate
# fleet would then fit on one identical stream, which is the opposite of a replicate.
c = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
c2 = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
c2.load_state_dict(c.state_dict())
fit(c, fresh, seed=1); fit(c2, fresh, seed=2)
check("two arms with DIFFERENT seeds fit differently",
      any(not torch.equal(p, dict(c2.named_parameters())[n]) for n, p in c.named_parameters()))

# EACH CLAUSE ALONE. Sibling clauses make a single wrecked fixture useless for this:
# deleting the value-sd test still failed on entropy, and deleting the NaN test still
# failed on magnitude. So each case below is chosen to trip exactly one clause.

# THE VALUE CLAUSE alone: fit ONLY the value head, so the policy is untouched and
# nothing on its side can be what refuses. On a CHAMPION, because the absolute bar
# ("no better than a constant") only applies when the head was already blind before the
# fit -- here it was not, so the relative bar is what must speak.
# ...on the DETERMINISTIC champion, whose value head is genuinely good (0.08 of var(z)
# held out). The game-like champion sits at 0.93 -- barely better than blind -- so the
# "was not blind before the fit" premise does not hold there and the absolute bar speaks
# instead, which is the wrong clause for this test to be about.
val_champ, val_data = make_champion(learnable_value=True)
val_msg = refuses(val_champ, ["value_fc2.weight", "value_fc2.bias"],
                  data=val_data, holdout=LEARNABLE_HOLDOUT, steps=60, lr=2.0,
                  batch_size=64)
check("the VALUE clause refuses on its own (policy untouched)",
      "value-away" in clauses(val_msg))

# NaN alone: a NaN target produces a NaN loss on step one, with magnitudes still small.
class NaNData:
    def __init__(self, base): self.base = base
    def sample(self, bs, g, sym=None):
        f, p, m, z = self.base.sample(bs, g, sym)
        return f, p, m, z.clone().index_fill_(0, torch.tensor([0]), float("nan"))
nan_net = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
try:
    _t.fit_fresh_tensors(nan_net, NaNData(fake_data(nan_net)), fresh, steps=10, lr=1e-4,
                         batch_size=32, generator=torch.Generator().manual_seed(3), holdout=HOLDOUT)
    check("the NaN clause refuses on its own", False)
except ValueError as exc:
    check("the NaN clause refuses on its own", "nan" in clauses(str(exc)))

# NO INIT SCALE: 35 of 114 parameters reported vs_init None and were exempt from the
# blow-up bound entirely. The refusal must name the SIZE, not some other clause.
bn_champ, bn_data = make_champion()
bn_msg = refuses(bn_champ, ["value_bn.bias"], data=bn_data, steps=60, lr=5.0,
                 batch_size=64)
check("a lever with no init scale is bounded BY SIZE",
      "blow-up" in clauses(bn_msg) and
      ("pre-fit size" in bn_msg or "from zero" in bn_msg))

# LOSS TOLERANCE: without a margin the rising-loss clause fired on noise for 7 of 12
# seeds, and blamed the opposite cause. One seed cannot show that; several can. A no-op
# fit IS refused -- by the engagement floor, which is the whole point -- but it must
# never be refused as "driven too hard", which is the sentence that sent nl-gpool back
# round with a smaller dose.
noop_refusals = [refuses(QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT), fresh,
                         steps=25, lr=1e-12, seed=sd) for sd in range(8)]
check("a no-op fit is never blamed on divergence (0 of 8 seeds)",
      not any("diverged" in m for m in noop_refusals))
check("...and is refused as UNENGAGED instead (8 of 8 seeds)",
      all("did not engage" in m for m in noop_refusals))
check("...naming the dose, not the rate ceiling",
      all("RAISE the rate" in m for m in noop_refusals))

# --- 15. THE STRANDED-BRANCH WARNING, in the return value.
gate_only = [n for n in fresh if ".fc." in n]
res_gate = fit(QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT), gate_only, steps=20)
check("naming only the gate REPORTS the branch whose statistics revert",
      any("gpool.bn" in m for m in res_gate["stranded_modules"]))
res_whole = fit(QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT), fresh, steps=20)
check("naming the whole branch strands nothing",
      res_whole["stranded_modules"] == [])
check("...and reports the branch as keeping its own statistics",
      any("gpool" in m for m in res_whole["adapting_modules"]))


# --- 16. THE FOURTH REVIEW.
# B1: the entropy clause REFUSED a correct head-reset fit, and its message prescribed
# the defect. `nl-reset` re-initialises the readouts and fits them; a re-initialised
# readout is at MAXIMUM entropy by construction, so every fit that recovers the
# champion reads as a >20% collapse against a pre-fit reference. The only configuration
# that passed left the head near-uniform -- which IS the nl-reset defect (policy CE
# 0.94-0.98 at iteration 30 against controls' 0.85-0.89).
#
# This needs a CONVERGED champion and targets that are a function of the features.
# On the suite's ordinary fixture the policy target is random noise, so the best
# possible head is the uniform one and "recovered" means nothing.

def learnable_data(n=256):
    torch.manual_seed(3)
    feats = torch.randn(n, 10 * 81)
    pol = torch.softmax(feats[:, :209] * 2.5, dim=1)   # peaked AND learnable
    mask = torch.ones(n, 209)
    z = torch.tanh(feats[:, :81].mean(dim=1) * 8.0)

    class D:
        # `features` and `__len__` are what the guard's overlap check reads. Without them
        # it is skipped, and a check the suite never runs is a check that is not there.
        features = feats.view(n, 10, 9, 9)

        def __len__(self):
            return n

        def sample(self, batch_size, generator, symmetry=None):
            idx = torch.randint(0, n, (batch_size,), generator=generator)
            return (feats[idx].view(batch_size, 10, 9, 9), pol[idx], mask[idx], z[idx])
    return D()

champ, champ_data = make_champion(learnable_value=True)
champ_probe = LEARNABLE_HOLDOUT.sample(2048, torch.Generator().manual_seed(99))
champ_fn = _t.lever_engagement(champ, [], batch=champ_probe)["function"]

reset_names = champ.reset_heads()
reset_fn = _t.lever_engagement(champ, reset_names, batch=champ_probe)["function"]
# The premise of B1, asserted rather than assumed: a re-initialised readout really does
# start near maximum entropy, so the old reference was maximal by construction.
# ...against the LEGAL ceiling, not ln(209). One action in seven is masked out, so a
# uniform policy over what is playable scores ln(179), and measuring a masked entropy
# against an unmasked ceiling made "near-uniform" unreachable by construction.
uniform_ceiling = reset_fn["uniform_kl"] + reset_fn["target_entropy"]
check(f"a re-initialised readout starts near-uniform "
      f"(entropy {reset_fn['policy_entropy']:.2f} of {uniform_ceiling:.2f} over legal actions)",
      reset_fn["policy_entropy"] > 0.9 * uniform_ceiling)

# lr 3e-3 x 1200: accepted on 5 of 5 seeds. 1e-2 is marginal here -- 4 of 5 -- and a
# dose whose verdict depends on the arm's seed is not a dose to write a test against.
reset_msg = refuses(champ, reset_names, data=champ_data, holdout=LEARNABLE_HOLDOUT,
                    steps=1200, lr=3e-3, batch_size=64, seed=7)
fitted_fn = _t.lever_engagement(champ, reset_names, batch=champ_probe)["function"]
check("a head-reset fit that RECOVERS the champion is accepted", reset_msg == "")
check(f"...and it really did recover it (KL {reset_fn['policy_kl']:.3f} -> "
      f"{fitted_fn['policy_kl']:.3f}, champion {champ_fn['policy_kl']:.3f})",
      fitted_fn["policy_kl"] < 1.2 * champ_fn["policy_kl"])
check(f"...including the value head (sd {fitted_fn['value_sd']:.3f} vs champion "
      f"{champ_fn['value_sd']:.3f})",
      fitted_fn["value_sd"] > 0.8 * champ_fn["value_sd"])
# ...and this fit is exactly the one the OLD reference refused. Without this the test
# above would still pass if the clause were restored to a slightly looser fraction.
check(f"...and a pre-fit ENTROPY reference would have refused it "
      f"({fitted_fn['policy_entropy']:.2f} < 0.8 x {reset_fn['policy_entropy']:.2f})",
      fitted_fn["policy_entropy"] < 0.8 * reset_fn["policy_entropy"])

# The KL clause must still refuse a head fit that is driven into the ground.
champ2, champ2_data = make_champion(learnable_value=True)
wreck_msg = refuses(champ2, champ2.reset_heads(), data=champ2_data,
                    holdout=LEARNABLE_HOLDOUT, steps=120, lr=5.0, batch_size=64, seed=7)
check("...while a head fit driven into the ground is still REFUSED",
      "moved AWAY" in wreck_msg or "no better than" in wreck_msg)

# THE FIFTH REVIEW: the guard accepted the null it exists to remove, on all three of
# the PR's own levers, at the dose that produced them. Every functional clause was
# relative to the PRE-FIT reading, and for a freshly initialised lever that reading IS
# the defect -- so "no worse than it started" was satisfied by doing nothing. The bars
# below come from the probe's targets instead: a uniform policy and a constant value
# head are what uninformative looks like, whatever the network is.

# nl-reset at the MAINTENANCE dose -- 1200 steps at lr 2e-5, the recipe the arms ran.
# Accepted on 4 of 4 seeds before this round, at KL 2.25-2.79 against a uniform head's
# 2.45 and the champion's 0.28.
maint_refusals = []
for maint_seed in range(3):
    maint_net, maint_data = make_champion()
    maint_names = maint_net.reset_heads()
    maint_refusals.append(refuses(maint_net, maint_names, data=maint_data,
                                  steps=1200, lr=2e-5, batch_size=64, seed=maint_seed))
check("a head reset at the MAINTENANCE dose is refused (3 of 3 seeds)",
      all("policy-uniform" in clauses(m) for m in maint_refusals))
check("...naming the uniform policy it is no better than",
      all("no better than uniform" in m for m in maint_refusals))

# nl-cat: a fresh categorical readout on a champion, at the same dose. Its recorded
# failure was value output sd 0.032 against the champion's 0.77 -- healthy by every
# magnitude, and by the spread statistic the previous cut judged it with.
blind_net, blind_data = make_champion(value_bins=VALUE_BINS_DEFAULT)
blind_net.value_fc2.reset_parameters()
blind_msg = refuses(blind_net, ["value_fc2.weight", "value_fc2.bias"], data=blind_data,
                    steps=1200, lr=2e-5, batch_size=64)
check("a value-blind categorical head at the maintenance dose is refused",
      "value-unmoved" in clauses(blind_msg))

# ...and the same bar closes the hole the review found at the other end: a head driven
# to +-1 has a SPREAD of 0.98 -- maximally healthy -- while sitting further from the
# outcome than the random head it replaced.
sat_net, sat_data = make_champion()
sat_net.value_fc2.reset_parameters()
sat_before = _t.lever_engagement(
    sat_net, ["value_fc2.weight"],
    batch=sat_data.sample(128, torch.Generator().manual_seed(5)))["function"]
sat_msg = refuses(sat_net, ["value_fc2.weight", "value_fc2.bias"], data=sat_data,
                  steps=120, lr=0.3, batch_size=64, seed=7)
check("a value head driven to saturation is refused, though its SPREAD looks healthy",
      bool(clauses(sat_msg) & {"value-unmoved", "value-away", "blow-up"}))

# nl-gpool: the zero-initialised gate. Nothing here is wrong with the network -- the
# champion is untouched and every functional reading is fine -- so only the lever's own
# growth can say the arm would be its own control. On the real 128x15 trunk the gates
# reached vs_init 0.027-0.039 at the maintenance dose and 0.31-0.49 at one that works.
graft_net, graft_data = graft_champion()
graft_names = [n for n, _ in graft_net.named_parameters() if ".gpool." in n]
_copy = copy
graft_cold = _copy.deepcopy(graft_net)
cold_msg = refuses(graft_cold, graft_names, data=graft_data, steps=100, lr=2e-5,
                   batch_size=64, seed=4)
check("a zero-init gate left at the maintenance dose is refused as UNENGAGED",
      "did not engage" in cold_msg and "of its own initialisation scale" in cold_msg)
check("...and the message does not blame the network, which is fine",
      "no better than" not in cold_msg)
graft_warm = _copy.deepcopy(graft_net)
warm_msg = refuses(graft_warm, graft_names, data=graft_data, steps=200, lr=1e-3,
                   batch_size=64, seed=4)
check("...while a dose that grows the gate is ACCEPTED", warm_msg == "")
# ...and the absolute bar must NOT apply to a graft: the policy head is the champion's,
# and a capacity lever is not asked to improve it. Applying it here refused every
# correct gpool fit whose trunk had not converged.
check("...the graft is judged by its gate, not by the champion's policy",
      "policy-uniform" not in clauses(cold_msg))

# ...and a lever that wrecks a policy which was WORKING is not accused of leaving it "no
# better than uniform". That bar exists for a readout that was blind to begin with; here
# the head is the champion's own, being fitted rather than replaced, and blaming the bar
# would prescribe recovering a head that was never broken. Driven at lr 1.0 this lands at
# 1.47 of uniform -- far past the bar -- and must still be refused for what it did.
# A trunk graft cannot make this case: a pooling bias branch plateaus at about 0.5 of
# uniform however hard it is driven, so only a readout can reach the other side of it.
wild_net, wild_data = make_champion()
wild_msg = refuses(wild_net, ["policy_conv.weight", "policy_conv.bias"], data=wild_data,
                   steps=100, lr=1.0, batch_size=64, seed=3)
check("wrecking a policy that WORKED is refused for moving it, not for uniformity",
      "policy-away" in clauses(wild_msg) and "policy-uniform" not in clauses(wild_msg))

# B2: each clause the last two rounds added, refusing ALONE. A review deleted six of
# them and the suite stayed green, including the bound added by the round before.

# RISING LOSS alone. Hard to isolate, because anything that wrecks a fit also trips a
# magnitude or a functional clause. So the loss is made to rise WITHOUT the network being
# harmed, by giving it a target it CANNOT chase: the policy target drifts from the real
# one toward a one-hot on a uniformly random legal action, which no network can predict.
# The cross-entropy climbs by construction while the lever is fitted normally and every
# other reading stays where it was. Measured: the clause fires alone on 5 of 5 seeds at
# three different doses. An earlier construction drifted toward the network's own worst
# action, which it partly CHASED -- that version isolated the clause on 1 seed in 6.
class Unchaseable:
    def __init__(self, base, total):
        self.base, self.k, self.total = base, 0, total

    def sample(self, batch_size, generator, symmetry=None):
        f, p, m, z = self.base.sample(batch_size, generator, symmetry)
        share = min(1.0, self.k / float(self.total))
        self.k += 1
        pick = torch.multinomial((m > 0).float(), 1, generator=generator)
        noise = torch.zeros_like(p).scatter_(1, pick, 1.0)
        return f, (1 - share) * p + share * noise, m, z

rose_net, rose_data = graft_champion()
rose_names = [n for n, _ in rose_net.named_parameters() if ".gpool." in n]
rose_msg = refuses(rose_net, rose_names, data=Unchaseable(rose_data, 200), steps=200,
                   lr=1e-3, batch_size=64)
# MEMBERSHIP, not isolation. On a champion the policy is good, so chasing an
# unchaseable target drags it away as well and `policy-away` fires beside this -- which
# is honest, and unavoidable on any fixture strong enough to raise the loss. Naming the
# clauses is what makes that fine: deleting the rising-loss bound removes it from the
# list and this assertion fails, whatever its neighbours are doing. Measured: present on
# 5 of 5 seeds at three doses.
check("the RISING-LOSS clause is what refuses a loss that rises",
      "rising-loss" in clauses(rose_msg))

# THE >100x-OF-INITIALISATION BRANCH, on a tensor that HAS an initialisation scale and
# is the only one named -- so that branch is the only thing that can populate the bound.
# The earlier fixture named value_bn.bias alongside, which has no init scale and is
# bounded by its pre-fit size instead: the clause still fired with this branch deleted.
blow_champ, blow_data = make_champion()
blow_msg = refuses(blow_champ, ["value_fc1.weight"], data=blow_data, steps=60, lr=5.0,
                   batch_size=64)
check("the BLOW-UP bound refuses on its own",
      "blow-up" in clauses(blow_msg) and "value_fc1.weight" in blow_msg)

# NO INIT SCALE, FROM A NONZERO START. The existing case uses value_bn.bias, which
# starts at exactly 0 and so exercises the `from zero` branch; the 100x-pre-fit-size
# branch -- added by the round before last -- was deleted with the suite still green.
# Starting the bias at 1e-3 makes `from zero` unreachable and leaves only that branch.
def _seed_bias(net):
    with torch.no_grad():
        net.value_bn.bias.fill_(1e-4)
# ...on the DETERMINISTIC champion, whose value head is good enough that the landing
# bar has nothing to say. On the game-like one the champion is barely better than blind,
# so `value-unmoved` co-fires and the magnitude branch is no longer what refuses.
size_net, size_data = make_champion(learnable_value=True)
_seed_bias(size_net)
size_msg = refuses(size_net, ["value_bn.bias"], data=size_data,
                   holdout=LEARNABLE_HOLDOUT, steps=60, lr=1e-1, batch_size=64)
check("the 100x-PRE-FIT-SIZE branch refuses on its own (not `from zero`)",
      clauses(size_msg) == {"blow-up"} and
      "pre-fit size" in size_msg and "from zero" not in size_msg)

# QUINTILE MEANS. R2 replaced single-step endpoints with quintile means and nothing
# outside could tell the difference, so `span = 1` reverted silently. The span is in
# the return value for exactly this reason.
span_res = fit(QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT), fresh, steps=40)
check(f"the loss tails are QUINTILE means, not single steps (span {span_res['loss']['span']})",
      span_res["loss"]["span"] == 8)
span_short = fit(QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT), fresh, steps=3)
check("...and a fit shorter than five steps still has a span of 1",
      span_short["loss"]["span"] == 1)

# --- 17. THE ENGAGEMENT FLOOR. A lever that does not move is the failure this whole
# step exists to remove, and nothing refused it -- or even remarked on it.
gate_net = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
tiny = refuses(gate_net, fresh, steps=25, lr=1e-12)
check("a dose too small to move the lever is REFUSED", "did not engage" in tiny)
check("...and the refusal NAMES the tensors that sat still",
      all(n in tiny for n in fresh[:2]))
check("...and does not claim the fit was driven too hard", "diverged" not in tiny)

# A tensor the loss never reaches has a mathematically zero gradient, and no dose moves
# it. That must read as a wiring fault, not as a dose to raise. Aux heads are exactly
# that when `aux_weights` is omitted -- the review's case (c), which previously returned
# steps=40 with six of eight named tensors sitting at exactly rms 0.0.
# A SCALAR GATE MULTIPLYING A ZERO-INITIALISED PROJECTION. It is reachable -- the
# policy really does depend on it -- but d(out)/d(scale) is fc(g), which is exactly zero
# while fc is zero, so no dose moves it and raising the rate is the wrong advice. It has
# to read as a WIRING fault, which is a different remedy from a dose that is too small.
class DeadScale(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.bn = torch.nn.BatchNorm2d(channels)
        self.fc = torch.nn.Linear(channels, channels)
        torch.nn.init.zeros_(self.fc.weight)
        torch.nn.init.zeros_(self.fc.bias)
        self.scale = torch.nn.Parameter(torch.tensor(0.01))

    def forward(self, x):
        g = torch.relu(self.bn(x))
        return (self.scale * self.fc(g.flatten(2).mean(dim=2))).unsqueeze(-1).unsqueeze(-1)

dead_msgs = []
for dead_lr in (1e-3, 1e-2, 1.0):
    dead_net = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
    dead_net.blocks[4].gpool = DeadScale(dead_net.channels)
    dead_msgs.append(refuses(dead_net, ["blocks.4.gpool.scale"], steps=40, lr=dead_lr))
check("a tensor with a mathematically zero gradient is REFUSED at every dose",
      all("did not engage" in m for m in dead_msgs))
check("...as a WIRING fault, not as a dose to raise",
      all("never received a non-zero gradient" in m for m in dead_msgs))

aux_net = QuoridorZeroNet(aux=True)
aux_msg = refuses(aux_net, ["aux_margin_fc.weight", "aux_margin_fc.bias"], steps=40,
                  lr=1e-2)
check("a tensor the loss never reaches is REFUSED, not reported as fitted",
      "reach neither the policy nor the value output" in aux_msg)
check("...before the fit, rather than as a bare RuntimeError from train_step",
      "aux_margin_fc.weight" in aux_msg and "aux_weights" in aux_msg)

# THE TRACED LOSS MUST BE THE LOSS THE FIT IS MINIMISING. It was `out[:2]` -- policy and
# value -- and an aux lever's tensors feed NEITHER head: with aux weights on, the series
# the NaN clause and the rising-loss clause both read was two losses the fit was not
# touching. Measured below: the aux head goes entirely NaN, the policy KL and the value
# spread do not move at all, and before this the fit was ACCEPTED, because every bound
# compares against NaN and every such comparison is False.
class AuxTargets:
    """`fake_data` plus the aux sidecar `train_step` needs, wrapping rather than replacing
    it so the positions are the ones every other check here uses."""

    def __init__(self, base, nan=False):
        self.base, self.nan, self.features = base, nan, base.features

    def __len__(self):
        return len(self.base)

    def sample(self, batch_size, generator, symmetry=None):
        f, p, m, z = self.base.sample(batch_size, generator, symmetry)
        margin = torch.tanh(z / 4.0)
        if self.nan:
            margin = margin.clone()
            margin[0] = float("nan")
        return f, p, m, z, {"margin": margin,
                            "wall_map": torch.zeros(batch_size, WALL_MAP_SIZE),
                            "plies": torch.full((batch_size,), 0.5),
                            "weight": torch.ones(batch_size)}


AUX_FRESH = ["aux_margin_fc.weight", "aux_margin_fc.bias"]
AUX_WEIGHTS = {"margin": 1.0, "wall_map": 0.0, "plies": 0.0}
AUX_HOLDOUT = AuxTargets(HOLDOUT)
nan_aux_msg = refuses(QuoridorZeroNet(aux=True), AUX_FRESH,
                      data=AuxTargets(fake_data(None), nan=True), holdout=AUX_HOLDOUT,
                      steps=20, lr=3e-2, batch_size=32, aux_weights=AUX_WEIGHTS)
check("a NaN that lives ONLY in an aux loss is REFUSED", "nan" in clauses(nan_aux_msg))
ok_aux_net = QuoridorZeroNet(aux=True)
ok_aux_msg = refuses(ok_aux_net, AUX_FRESH, data=AuxTargets(fake_data(None)),
                     holdout=AUX_HOLDOUT, steps=20, lr=3e-2, batch_size=32,
                     aux_weights=AUX_WEIGHTS)
check("...and the same fit at the same dose without it is ACCEPTED", ok_aux_msg == "")
# ...and the reason the old trace could not see it: the two losses it DID watch are
# untouched by this lever, so they stay finite while the aux head fills with NaN.
nan_aux_net = QuoridorZeroNet(aux=True)
refuses(nan_aux_net, AUX_FRESH, data=AuxTargets(fake_data(None), nan=True),
        holdout=AUX_HOLDOUT, steps=20, lr=3e-2, batch_size=32, aux_weights=AUX_WEIGHTS)
nan_aux_fn = _t.lever_engagement(nan_aux_net, AUX_FRESH,
                                 batch=fake_data(None).sample(128, torch.Generator().manual_seed(5)))["function"]
check("...while the policy and value losses the old trace watched stayed finite",
      all(math.isfinite(nan_aux_fn[k]) for k in ("policy_kl", "value_mse")))
check("...with the aux tensors themselves entirely NaN",
      all(not torch.isfinite(dict(nan_aux_net.named_parameters())[n]).all() for n in AUX_FRESH))

# --- 18. THE STRANDED RULE, both ways round.
# FALSE NEGATIVE: a branch with TWO un-named normalisers stranded both and reported
# neither, because the old rule looked for exactly one non-fresh child.
class TwoNorms(torch.nn.Module):
    """A gpool-shaped branch with TWO normalisers around a zero-initialised gate."""

    def __init__(self, channels):
        super().__init__()
        self.bn_pre = torch.nn.BatchNorm2d(channels)
        self.bn_post = torch.nn.BatchNorm2d(channels)
        self.fc = torch.nn.Linear(channels, channels)
        torch.nn.init.zeros_(self.fc.weight)
        torch.nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        g = torch.relu(self.bn_post(self.bn_pre(x)))
        return self.fc(g.flatten(2).mean(dim=2)).unsqueeze(-1).unsqueeze(-1)

two_net = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
two_net.blocks[4].gpool = TwoNorms(two_net.channels)
two_res = fit(two_net, ["blocks.4.gpool.fc.weight", "blocks.4.gpool.fc.bias"], steps=20)
check("TWO un-named normalisers in a fitted branch are BOTH reported",
      two_res["stranded_modules"] == ["blocks.4.gpool.bn_post", "blocks.4.gpool.bn_pre"])

# FALSE POSITIVE: a buffer-owning module that is its parent's only parameter-owning
# child was flagged unconditionally, with a message asserting it "sits inside a branch
# you are fitting" when nothing near it was being fitted.
class Wrap(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.bn = inner

side_net = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
side_net.side = Wrap(torch.nn.BatchNorm2d(side_net.channels))
side_res = fit(side_net, [n for n in fresh if ".fc." in n], steps=20)
check("an unrelated lone normaliser is NOT reported as stranded",
      "side.bn" not in side_res["stranded_modules"])
check("...while the branch that really is stranded still is",
      any("gpool.bn" in m for m in side_res["stranded_modules"]))

# PARTIAL NAMING of a branch's gate. Naming fc.weight and not fc.bias left `fc` out of
# the "wholly fresh" set, so its sibling BatchNorm had no fresh sibling and nothing was
# reported -- while that branch's statistics reverted to untrained defaults exactly as
# they do under the case above. The rule now asks whether ANY parameter of a sibling is
# fresh.
part_res = fit(QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT),
               ["blocks.4.gpool.fc.weight"], steps=20)
check("naming ONE tensor of a branch's gate still reports the stranded normaliser",
      "blocks.4.gpool.bn" in part_res["stranded_modules"])

# ...and a head reset must stay quiet: the root's non-fresh children include stem_conv,
# which owns no buffers, so the trunk's stem_bn is not its sibling's problem.
# On a CHAMPION: a fresh readout on an untrained trunk cannot be recovered at any dose,
# so the guard refuses it before the stranded rule is ever reached.
quiet_net, quiet_data = make_champion(learnable_value=True)
quiet_res = fit(quiet_net, quiet_net.reset_heads(), data=quiet_data, steps=1200,
                lr=3e-3, batch_size=64, holdout=LEARNABLE_HOLDOUT)
check("a head reset strands nothing (stem_bn is not reported)",
      quiet_res["stranded_modules"] == [])

# A PROBE THAT CANNOT ANSWER THE GUARD is replaced, not indexed into: a two-element
# probe once produced an unmasked reading in silence, and a one-element probe raised
# KeyError from inside the guard.
short_net = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
short_probe = fake_data(short_net).sample(32, torch.Generator().manual_seed(2))[:2]
short_res = fit(short_net, fresh, steps=20, probe_batch=short_probe)
check("a probe too short to answer the guard is replaced",
      "policy_kl" in short_res["after"]["function"])
check("...and the masked reading is the one used",
      short_res["after"]["function"]["target_entropy"] > 0)

# THE MASK REACHES THE ABSOLUTE BAR TOO. `uniform_kl` is log(n_legal) - H(target), and
# computed over all 209 actions instead of the legal ones it is wrong by log(209/legal)
# -- a bar that quietly moves with a quantity the position does not have.
narrow_mask = torch.zeros(16, 209)
narrow_mask[:, :4] = 1.0
narrow_target = torch.zeros(16, 209)
narrow_target[:, :4] = 0.25
narrow = _t.lever_engagement(
    QuoridorZeroNet(channels=16, blocks=2), [],
    batch=(torch.randn(16, 10, 9, 9), narrow_target, narrow_mask, torch.zeros(16)),
)["function"]
check(f"the uniform-policy bar counts only LEGAL actions "
      f"(log 4 = {float(torch.tensor(4.0).log()):.3f}, got {narrow['uniform_kl']:.3f})",
      abs(narrow["uniform_kl"]) < 1e-4)

# --- 18b. THE PROBE COMES FROM THE HELD-OUT SET, and nothing else will do.
# Drawn from the fit's own corpus the probe certifies MEMORISATION: on a real champion
# and a real corpus a head reset read value MSE 1.016 -> 0.081 in-sample and
# 1.05 -> 0.827 on unseen games, against a blind head's 1.17.
#
# Observable without a second champion: give the holdout the OPPOSITE outcomes. A
# network that predicts z scores about var(z) against -z, so the reading the guard
# reports says plainly which corpus it measured.
class Negated:
    def __init__(self, base):
        self.base = base
        self.features = base.features

    def __len__(self):
        return len(self.base)

    def sample(self, batch_size, generator, symmetry=None):
        f, p, m, z = self.base.sample(batch_size, generator, symmetry)
        return f, p, m, -z

# The reading comes back in the refusal, which is itself the point: against reversed
# outcomes no dose can reduce the error, so the fit is refused and the message carries
# the number. A champion scoring ~0.08 of var(z) on its own corpus scores far above it
# here -- which it can only do if the probe was drawn from the holdout.
flip_net, flip_data = make_champion(learnable_value=True)
flip_msg = refuses(flip_net, ["value_fc2.weight", "value_fc2.bias"], data=flip_data,
                   holdout=Negated(LEARNABLE_HOLDOUT), steps=20, lr=1e-4, batch_size=64)
flip_mse = float(re.search(r"MSE ([0-9.]+) ->", flip_msg).group(1)) if flip_msg else 0.0
check(f"the probe is measured on the HELD-OUT set, not the fit's corpus "
      f"(reported MSE {flip_mse:.3f}; this champion scores 0.08 on its own)",
      flip_mse > 0.5)

# ...and a holdout that is not held out is refused. Two shapes: the same object, and a
# different object holding the same positions -- which is what loading one shard twice
# looks like.
twin_net = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
twin_data = fake_data(twin_net)
try:
    _t.fit_fresh_tensors(twin_net, twin_data, fresh, holdout=fake_data(twin_net),
                         steps=20, lr=3e-3, batch_size=32,
                         generator=torch.Generator().manual_seed(1))
    check("a holdout holding the SAME positions is refused", False)
except ValueError as exc:
    check("a holdout holding the SAME positions is refused",
          "also appear in the fit's data" in str(exc))

# The same-object guard is what covers a corpus the overlap check cannot inspect -- one
# with no `features` to compare. Without this case, deleting that guard changes nothing.
class Opaque:
    def __init__(self, base):
        self.base = base

    def sample(self, batch_size, generator, symmetry=None):
        return self.base.sample(batch_size, generator, symmetry)

opaque_net = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
opaque = Opaque(fake_data(opaque_net))
try:
    _t.fit_fresh_tensors(opaque_net, opaque, fresh, holdout=opaque, steps=20, lr=3e-3,
                         batch_size=32, generator=torch.Generator().manual_seed(1))
    check("a corpus the overlap check cannot inspect is still caught by identity", False)
except ValueError as exc:
    check("a corpus the overlap check cannot inspect is still caught by identity",
          "same object as `data`" in str(exc))

# --- 19. THE NOTHING-TO-FIT PATH returns the same keys as every other path.
nothing_net = QuoridorZeroNet()
nothing = _t.fit_fresh_tensors(nothing_net, fake_data(nothing_net), [], steps=40,
                               lr=1e-3, batch_size=32,
                               generator=torch.Generator().manual_seed(1), holdout=HOLDOUT)
check("NOTHING TO FIT returns the same keys as a real fit",
      {"adapting_modules", "stranded_modules"} <= set(nothing))
check("...and `before` and `after` are not the same object",
      nothing["before"] is not nothing["after"])

# --- 20. lever_engagement IS side-effect free, per MODULE and not just at the root.
eval_net = QuoridorZeroNet()
eval_net.train()
eval_net.stem_bn.eval()
_t.lever_engagement(eval_net, ["value_fc2.weight"], batch=probe)
check("lever_engagement restores per-MODULE training flags, not the root's",
      eval_net.training and not eval_net.stem_bn.training)

# ...and so does the FIT, which had the same bug in its own restore.
fit_eval_net = QuoridorZeroNet(gpool_blocks=GPOOL_BLOCKS_DEFAULT)
fit_eval_net.train()
fit_eval_net.stem_bn.eval()
fit(fit_eval_net, fresh, steps=20)
check("...and so does fit_fresh_tensors",
      fit_eval_net.training and not fit_eval_net.stem_bn.training)

# --- 21. THE VALUE VERDICT MUST NOT MOVE WITH THE ORIGIN. The bar was a REDUCTION --
# "the fitted head must be 30% closer to the outcomes than it started" -- and a freshly
# initialised readout starts wherever its draw puts it. Both arms below share ONE reset,
# so they carry the same head; the only difference is its SIZE, which is to say how bad
# it was before the fit. They land in the same place, nearly blind, and one of them got
# there from much further away. A reduction rule calls that one recovered.
origin_net, origin_data = make_champion()
origin_names = origin_net.reset_heads()
origin_msgs = []
for head_scale in (0.25, 4.0):
    arm = copy.deepcopy(origin_net)
    with torch.no_grad():
        for _n, _p in arm.named_parameters():
            if _n.startswith("value_fc2."):
                _p.mul_(head_scale)
    origin_msgs.append(refuses(arm, origin_names, data=origin_data, steps=300, lr=1e-3,
                               batch_size=64, seed=5))
_pat = re.compile(r"MSE ([\d.eE+-]+) -> ([\d.eE+-]+), which is ([\d.]+) of var\(z\) = ([\d.eE+-]+)")
_read = [_pat.search(m) for m in origin_msgs]
check("the value verdict does not move with where the fresh head STARTED",
      all("value-unmoved" in clauses(m) for m in origin_msgs))
check("...and both refusals report the landing they were made on", all(_read))
if all(_read):
    _nums = [tuple(float(x) for x in g.groups()) for g in _read]
    _landed = [ratio for _b, _a, ratio, _v in _nums]
    _reduced = [1 - a / b for b, a, _r, _v in _nums]
    check(f"...because both heads landed nearly blind ({_landed[0]:.2f} and "
          f"{_landed[1]:.2f} of var(z), bar 0.75)", all(l > 0.75 for l in _landed))
    check(f"...while the reductions they achieved straddle any reduction bar "
          f"({100 * _reduced[0]:.0f}% and {100 * _reduced[1]:.0f}%)",
          min(_reduced) < 0.20 and max(_reduced) > 0.40)

# --- 22. THE BAR MUST ACCEPT WHAT RECOVERY ACTUALLY LOOKS LIKE. Every other check here
# lands either far above the bar or far below it, so the constant itself was untested:
# 0.55 would have passed the whole suite. On the third fixture a refitted readout reaches
# the quality a real pool champion has, and must be accepted there.
band_net, band_data = make_champion(data_fn=champion_quality_data)
band_champ = _t.lever_engagement(
    band_net, ["value_fc2.weight"],
    batch=BAND_HOLDOUT.sample(2048, torch.Generator().manual_seed(9)))["function"]
band_champ_ratio = band_champ["value_mse"] / band_champ["target_value_var"]
check(f"the third fixture's own champion has a REAL champion's value head "
      f"({band_champ_ratio:.2f} of var(z), real 0.585-0.679)",
      0.55 < band_champ_ratio < 0.70)
band_names = band_net.reset_heads()
try:
    band_rep = fit(band_net, band_names, data=band_data, holdout=BAND_HOLDOUT,
                   steps=300, lr=1e-3, batch_size=64, seed=5)
except ValueError as _exc:
    band_rep = None
    print("      (refused: " + str(_exc)[:160] + ")")
check("a readout refitted to that quality is ACCEPTED", band_rep is not None)
if band_rep is not None:
    _bfa = band_rep["after"]["function"]
    _band_landed = _bfa["value_mse"] / _bfa["target_value_var"]
    check(f"...landing between the floor and the bar ({_band_landed:.2f} of var(z), "
          f"floor 0.60, bar 0.75)", 0.55 < _band_landed < 0.75)

print()
print("all fitted-init checks passed" if FAIL == 0 else f"{FAIL} FAILED")
sys.exit(0 if FAIL == 0 else 1)
