"""The looped decoder and its early exits.

What has to hold for any exit result to mean anything:

* one loop with no exits is the original model, and a full-depth exit pattern
  is the same as no exit pattern;
* the parallel and recurrent paths still compute the same function, with exits;
* an exit is causal (nothing before the exiting token changes) and a token that
  exits after k loops, alone, is exactly a k-loop model;
* under memory_gate_source='loop1' the retention gate cannot see the exit;
* the probe distances are checked against the looped local reach.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from rwc.config import ConfigError, DataConfig, ModelConfig, load_config
from rwc.data.synthetic import SyntheticGenerator
from rwc.evaluate import probe_accuracy
from rwc.exits import (
    ExitCondition,
    default_conditions,
    evaluate_conditions,
    forced_exit_depth,
    memory_drift,
    random_exit_depth,
    sample_train_exit_depth,
    scope_mask,
)
from rwc.model.maglev import MaglevModel
from rwc.train import Trainer

from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

SEQ_LEN = 20


def cfg(**kw) -> ModelConfig:
    base = dict(
        d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_mult=2.0,
        vocab_size=17, max_seq_len=64, window=4,
        prefiller_pattern="SL", decoder_pattern="SS", sharing="shared",
        rope=True, attn_impl="math", n_loops=3,
    )
    base.update(kw)
    return ModelConfig(**base)


def build(**kw):
    torch.manual_seed(0)
    model = MaglevModel(cfg(**kw)).double().eval()
    tokens = torch.randint(0, model.cfg.vocab_size, (3, SEQ_LEN))
    return model, tokens


def random_depth(model, tokens, seed=7):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, model.cfg.n_loops + 1, tokens.shape, generator=g)


VARIANTS = [
    dict(memory_residual=False),
    dict(memory_residual=True),
    dict(memory_residual=True, memory_gate_source="loop1"),
    dict(memory_residual=True, sharing="separate"),
]


# --------------------------------------------------------------------------
# Reductions to known cases
# --------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_one_loop_with_exit_tensor_is_the_original_model(variant) -> None:
    model, tokens = build(n_loops=1, **variant)
    ref = model.forward_recurrent(tokens)
    got = model.forward_recurrent(tokens, exit_depth=torch.ones_like(tokens))
    torch.testing.assert_close(got.logits, ref.logits, rtol=0, atol=1e-12)
    torch.testing.assert_close(got.m, ref.m, rtol=0, atol=1e-12)


@pytest.mark.parametrize("variant", VARIANTS)
def test_full_depth_exit_pattern_equals_no_exit(variant) -> None:
    model, tokens = build(**variant)
    ref = model.forward_recurrent(tokens)
    full = torch.full_like(tokens, model.cfg.n_loops)
    got = model.forward_recurrent(tokens, exit_depth=full)
    torch.testing.assert_close(got.logits, ref.logits, rtol=0, atol=1e-12)
    torch.testing.assert_close(got.m, ref.m, rtol=0, atol=1e-12)


@pytest.mark.parametrize("k", [1, 2])
def test_lone_token_exiting_at_k_is_a_k_loop_model(k) -> None:
    """With no context, a token that exits after k loops IS a k-loop model."""
    model, _ = build(memory_residual=True)
    shallow = MaglevModel(dataclasses.replace(model.cfg, n_loops=k)).double().eval()
    shallow.load_state_dict(model.state_dict())
    token = torch.randint(0, model.cfg.vocab_size, (4, 1))
    got = model.forward_recurrent(token, exit_depth=torch.full_like(token, k))
    ref = shallow.forward_recurrent(token)
    torch.testing.assert_close(got.logits, ref.logits, rtol=0, atol=1e-12)
    torch.testing.assert_close(got.m, ref.m, rtol=0, atol=1e-12)


def test_looping_changes_the_function() -> None:
    """Guard against a loop that silently runs once."""
    model, tokens = build(memory_residual=True)
    one = MaglevModel(dataclasses.replace(model.cfg, n_loops=1)).double().eval()
    one.load_state_dict(model.state_dict())
    assert not torch.allclose(model.forward_recurrent(tokens).logits,
                              one.forward_recurrent(tokens).logits)


# --------------------------------------------------------------------------
# Parallel == recurrent, with exits
# --------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("with_exits", [False, True])
def test_parallel_matches_recurrent_with_exits(variant, with_exits) -> None:
    """Feed the parallel decoder the recurrent path's own memory: same function.

    This pins the per-loop caches against the per-loop sliding masks and the
    copy-on-exit K/V of both modes against each other.
    """
    model, tokens = build(**variant)
    depth = random_depth(model, tokens) if with_exits else None
    rec = model.forward_recurrent(tokens, exit_depth=depth)
    mem_in = MaglevModel.shift_memory(rec.m)
    logits, m, _ = model.forward_decoder(tokens, mem_in, exit_depth=depth)
    torch.testing.assert_close(logits, rec.logits, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(m, rec.m, rtol=1e-9, atol=1e-9)


# --------------------------------------------------------------------------
# What an exit does
# --------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_exit_is_causal_and_does_something(variant) -> None:
    model, tokens = build(**variant)
    p = 9
    depth = torch.full_like(tokens, model.cfg.n_loops)
    depth[:, p] = 1
    ref = model.forward_recurrent(tokens)
    got = model.forward_recurrent(tokens, exit_depth=depth)
    torch.testing.assert_close(got.m[:, :p], ref.m[:, :p], rtol=0, atol=1e-12)
    assert (got.m[:, p] - ref.m[:, p]).abs().max() > 1e-6
    # Its effect reaches later tokens, through memory and local attention.
    assert (got.m[:, p + 1 :] - ref.m[:, p + 1 :]).abs().max() > 1e-6


def _gate_inputs(model, tokens, depth):
    seen = []
    handle = model.mem_gate.register_forward_hook(lambda mod, inp, out: seen.append(inp[0].clone()))
    try:
        model.forward_recurrent(tokens, exit_depth=depth)
    finally:
        handle.remove()
    return torch.cat(seen, dim=1)  # (B, T, d), one call per step


def test_loop1_gate_cannot_see_the_exit() -> None:
    model, tokens = build(memory_residual=True, memory_gate_source="loop1")
    shallow = torch.ones_like(tokens)
    full = torch.full_like(tokens, model.cfg.n_loops)
    # Memory differs between the two runs, so compare one step with identical
    # history: the first token, whose memory input is zero in both.
    a = _gate_inputs(model, tokens[:, :1], shallow[:, :1])
    b = _gate_inputs(model, tokens[:, :1], full[:, :1])
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_final_gate_does_see_the_exit() -> None:
    model, tokens = build(memory_residual=True, memory_gate_source="final")
    a = _gate_inputs(model, tokens[:, :1], torch.ones_like(tokens[:, :1]))
    b = _gate_inputs(model, tokens[:, :1], torch.full_like(tokens[:, :1], model.cfg.n_loops))
    assert (a - b).abs().max() > 1e-6


def test_loop1_and_final_gate_agree_with_one_loop() -> None:
    a, tokens = build(n_loops=1, memory_residual=True, memory_gate_source="final")
    b = MaglevModel(dataclasses.replace(a.cfg, memory_gate_source="loop1")).double().eval()
    b.load_state_dict(a.state_dict())
    torch.testing.assert_close(a.forward_recurrent(tokens).m, b.forward_recurrent(tokens).m,
                               rtol=0, atol=1e-12)


def test_exit_depth_is_validated() -> None:
    model, tokens = build()
    with pytest.raises(ValueError):
        model.forward_recurrent(tokens, exit_depth=torch.zeros_like(tokens))
    with pytest.raises(ValueError):
        model.forward_recurrent(tokens, exit_depth=torch.full_like(tokens, 4))
    with pytest.raises(ValueError):
        model.forward_recurrent(tokens, exit_depth=torch.ones(1, 3, dtype=torch.long))


# --------------------------------------------------------------------------
# Config: reach and validation
# --------------------------------------------------------------------------


def test_local_reach_grows_with_loops() -> None:
    assert cfg(n_loops=1).local_reach == 2 * 3
    assert cfg(n_loops=4).local_reach == 4 * 2 * 3


def test_delayed_recall_rejects_distances_inside_looped_reach() -> None:
    model = cfg(n_loops=4, max_seq_len=128, vocab_size=64)
    data = DataConfig(task="delayed_recall", seq_len=104, distances=[24, 32],
                      n_keys=4, n_values=2, n_filler=8, n_distractors=0)
    with pytest.raises(ConfigError):
        data.validate(model)
    dataclasses.replace(data, distances=[32, 48]).validate(model)


def _load(**over):
    base = {
        "model.d_model": 32, "model.n_layers": 1, "model.n_heads": 4, "model.n_kv_heads": 2,
        "model.window": 4, "model.prefiller_pattern": "S", "model.decoder_pattern": "S",
        "model.max_seq_len": 40, "model.n_loops": 2, "model.memory_residual": True,
        "data.task": "delayed_recall", "data.seq_len": 40, "data.distances": [8, 12],
        "data.loss_on_answer_only": True, "data.n_values": 2, "data.n_keys": 4,
        "data.n_filler": 8, "data.n_distractors": 0,
        "optim.total_steps": 4, "optim.warmup": 1, "optim.global_tokens_per_step": 4 * 40,
        "optim.micro_batch": 4, "optim.train_mode": "bptt", "optim.precision": "fp32",
        "run.ckpt_every": 1000, "run.log_every": 1000,
    }
    base.update(over)
    return load_config(CONFIGS / "tiny_synth.yaml", overrides=base, cuda_available=False)


def test_config_validation_of_new_fields() -> None:
    with pytest.raises(ConfigError):
        _load(**{"model.n_loops": 0})
    with pytest.raises(ConfigError):
        _load(**{"model.memory_residual": False, "model.memory_gate_source": "loop1"})
    with pytest.raises(ConfigError):
        _load(**{"model.n_loops": 1, "data.distances": [8, 12], "optim.train_exit_rate": 0.5})
    with pytest.raises(ConfigError):
        _load(**{"optim.train_exit_rate": 1.5})
    _load(**{"model.memory_gate_source": "loop1", "optim.train_exit_rate": 0.5})


# --------------------------------------------------------------------------
# Exit patterns
# --------------------------------------------------------------------------


def _probe(distances=(8, 12), batch=6):
    model = cfg(n_layers=1, decoder_pattern="S", prefiller_pattern="S", n_loops=2,
                max_seq_len=40, vocab_size=64)
    data = DataConfig(task="delayed_recall", seq_len=40, distances=list(distances),
                      n_keys=4, n_values=2, n_filler=8, n_distractors=0,
                      loss_on_answer_only=True)
    gen = SyntheticGenerator(data, model, seed=3)
    return gen, gen.batch(0, batch)


def test_scopes_pick_the_right_tokens() -> None:
    gen, b = _probe()
    q, v = gen.query_pos, gen.vocab
    for i, d in enumerate(b.distance.tolist()):
        p = q - d
        w = scope_mask(b, "write", gen.seq_len)[i].nonzero().flatten().tolist()
        assert w == [p, p + 1]
        assert v.key_lo <= int(b.tokens[i, p]) < v.value_lo
        assert v.value_lo <= int(b.tokens[i, p + 1]) < v.filler_lo
        assert int(b.tokens[i, p + 1]) == int(b.tokens[i, q + 2])  # the answer
        assert scope_mask(b, "carry", gen.seq_len)[i].sum() == d - 2
        assert scope_mask(b, "read", gen.seq_len)[i].nonzero().flatten().tolist() == [q, q + 1]
        assert scope_mask(b, "pre", gen.seq_len)[i].sum() == p
    regions = sum(scope_mask(b, s, gen.seq_len).long() for s in ("pre", "write", "carry", "read"))
    assert int(regions.max()) == 1  # disjoint


def test_forced_and_random_exit_depths() -> None:
    gen, b = _probe()
    d = forced_exit_depth(b, "carry", 1, 2, gen.seq_len)
    assert set(d[scope_mask(b, "carry", gen.seq_len)].tolist()) == {1}
    assert set(d[~scope_mask(b, "carry", gen.seq_len)].tolist()) == {2}
    mask = scope_mask(b, "all", gen.seq_len)
    g = torch.Generator().manual_seed(0)
    assert (random_exit_depth(mask, 0.0, 4, g) == 4).all()
    r = random_exit_depth(mask, 1.0, 4, g)
    assert int(r.min()) >= 1 and int(r.max()) <= 3


def test_training_exit_draws_are_reproducible() -> None:
    a = sample_train_exit_depth(4, 30, 0.5, 4, seed=1, step=7, micro=0)
    b = sample_train_exit_depth(4, 30, 0.5, 4, seed=1, step=7, micro=0)
    c = sample_train_exit_depth(4, 30, 0.5, 4, seed=1, step=8, micro=0)
    assert torch.equal(a, b) and not torch.equal(a, c)
    share = float((a < 4).float().mean())
    assert 0.2 < share < 0.8


# --------------------------------------------------------------------------
# Training and evaluation plumbing
# --------------------------------------------------------------------------


def test_trainer_with_random_exits_is_deterministic(tmp_path) -> None:
    losses = []
    for run in ("a", "b"):
        c = _load(**{"optim.train_exit_rate": 0.5, "run.name": run, "run.out_dir": str(tmp_path)})
        t = Trainer(c, device=torch.device("cpu"))
        t.run(quiet=True)
        losses.append([h.loss for h in t.history])
    assert losses[0] == losses[1]
    assert all(torch.isfinite(torch.tensor(x)) for x in losses[0])


def test_full_condition_matches_the_trainer_deployed_eval(tmp_path) -> None:
    c = _load(**{"run.out_dir": str(tmp_path)})
    t = Trainer(c, device=torch.device("cpu"))
    t.run(quiet=True)
    batches = t.data.eval_batches(batch_size=16, n_per_distance=32)
    model = t.model.eval()
    ref = probe_accuracy(lambda x: model.forward_recurrent(x).logits, batches)
    rows = evaluate_conditions(model, t.data, [ExitCondition()], n_per_distance=32, batch_size=16)
    for r in rows:
        assert r["acc"] == ref[str(r["distance"])]["acc"]
        assert abs(r["nll"] - ref[str(r["distance"])]["nll"]) < 1e-9


def test_conditions_and_drift_run(tmp_path) -> None:
    c = _load(**{"run.out_dir": str(tmp_path)})
    t = Trainer(c, device=torch.device("cpu"))
    conds = default_conditions(c.model.n_loops, rates=(0.5,))
    rows = evaluate_conditions(t.model, t.data, conds, n_per_distance=8, batch_size=8)
    assert len(rows) == len(conds) * len(c.data.distances)
    drift = memory_drift(t.model, t.data, scope="write", exit_loop=1, n_per_distance=8, batch_size=8)
    assert set(drift) == {"8", "12"} and len(drift["8"]) == 9
    assert drift["8"][0] > 0
    none = memory_drift(t.model, t.data, scope="write", exit_loop=c.model.n_loops,
                        n_per_distance=8, batch_size=8)
    assert max(none["12"]) == 0.0


# --------------------------------------------------------------------------
# Two-hop with both pairs beyond the reach
# --------------------------------------------------------------------------


def _hop_gen(beyond: bool, distances=(12, 16, 24, 32)):
    model = cfg(n_layers=1, decoder_pattern="S", prefiller_pattern="S", n_loops=2,
                max_seq_len=48, vocab_size=64)
    data = DataConfig(task="two_hop", seq_len=48, distances=list(distances), n_keys=16,
                      n_values=16, n_filler=16, n_distractors=2, loss_on_answer_only=True,
                      hops_beyond_reach=beyond)
    data.validate(model)
    return SyntheticGenerator(data, model, seed=5), model


def test_two_hop_beyond_reach_places_both_pairs_outside_it() -> None:
    gen, model = _hop_gen(True)
    reach, q, v = model.local_reach, gen.query_pos, gen.vocab
    b = gen.batch(0, 64)
    assert b.hop2_distance is not None
    assert int(b.hop2_distance.min()) > reach
    for i in range(64):
        d1, d2 = int(b.distance[i]), int(b.hop2_distance[i])
        assert d2 <= d1 - 2
        a, bb, c = int(b.tokens[i, q - d1]), int(b.tokens[i, q - d1 + 1]), int(b.tokens[i, q - d2 + 1])
        assert int(b.tokens[i, q - d2]) == bb           # B -> C starts with B
        assert int(b.tokens[i, q + 1]) == a             # query asks for A
        assert int(b.tokens[i, q + 2]) == c and v.value_lo <= c < v.filler_lo


def test_default_two_hop_still_leaks_within_reach() -> None:
    """Without the flag the second pair can sit inside the reach (A-'s generator)."""
    gen, model = _hop_gen(False)
    b = gen.batch(0, 256)
    assert int(b.hop2_distance.min()) <= model.local_reach


def test_two_hop_scopes_cover_both_pairs() -> None:
    gen, _ = _hop_gen(True)
    b = gen.batch(0, 8)
    q = gen.query_pos
    for i in range(8):
        d1, d2 = int(b.distance[i]), int(b.hop2_distance[i])
        w = scope_mask(b, "write", gen.seq_len)[i].nonzero().flatten().tolist()
        assert w == sorted([q - d1, q - d1 + 1, q - d2, q - d2 + 1])
        carry = scope_mask(b, "carry", gen.seq_len)[i]
        assert not carry[q - d2] and not carry[q - d2 + 1] and int(carry.sum()) == d1 - 4


def test_hops_beyond_reach_is_validated() -> None:
    model = cfg(n_layers=1, decoder_pattern="S", prefiller_pattern="S", n_loops=2,
                max_seq_len=48, vocab_size=64)
    bad = DataConfig(task="two_hop", seq_len=48, distances=[8, 16], n_keys=16, n_values=16,
                     n_filler=16, n_distractors=2, hops_beyond_reach=True)
    with pytest.raises(ConfigError):
        bad.validate(model)
    with pytest.raises(ConfigError):
        dataclasses.replace(bad, task="delayed_recall", distances=[12, 16]).validate(model)


def test_two_hop_split_write_scopes() -> None:
    from rwc.exits import HOP_SCOPES
    gen, _ = _hop_gen(True)
    b = gen.batch(0, 8)
    q = gen.query_pos
    w = scope_mask(b, "write", gen.seq_len)
    w1, w2 = (scope_mask(b, s, gen.seq_len) for s in HOP_SCOPES)
    assert torch.equal(w1 | w2, w) and not (w1 & w2).any()
    for i in range(8):
        assert w1[i].nonzero().flatten().tolist() == [q - int(b.distance[i]), q - int(b.distance[i]) + 1]
    names = [c.name for c in default_conditions(2, rates=(0.5,), two_hop=True)]
    assert "write1@1" in names and "write2@1" in names
    gen1, b1 = _probe()
    with pytest.raises(ValueError):
        scope_mask(b1, "write2", gen1.seq_len)
