"""Early exits in a looped decoder whose state is carried across tokens.

The research question of this repository (README.md): a looped Transformer that
lets easy tokens stop looping early is trained at one depth and deployed at
another. When the model also carries a bounded memory from token to token, a
token that exits early writes that memory from a state the readers downstream
never saw in training. Does that break long-range retrieval, does the damage
grow with retrieval distance, and does the retention mechanism (a latch-like
stateless write, an identity path, or an identity path whose gate cannot see the
exit) decide it?

Everything here acts on ``exit_depth``, a (B, T) integer tensor giving each
token's number of loops (1..n_loops); ``MaglevModel.forward_recurrent`` takes it.
Exits are imposed by the experimenter rather than chosen by a halting policy, so
the effect of an exit is measured separately from how good any policy is.

Regions of a delayed-recall / needle sequence, with the query at ``q`` and the
fact (key at ``p = q - D``, value at ``p + 1``):

    pre    0 .. p-1        tokens before the fact: a control, should not matter
    write  p, p+1          the tokens whose memory write first holds the fact
                           (two_hop: both pairs, A -> B at p and B -> C at q - d2;
                           write1 and write2 split them)
    carry  p+2 .. q-1      tokens that only have to keep the fact in memory
                           (two_hop: excluding the second pair)
    read   q, q+1          the query block; the answer is predicted at q+1
    all    every position
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import torch
from torch import Tensor

from .data.synthetic import ProbeBatch, SyntheticGenerator

__all__ = [
    "SCOPES",
    "HOP_SCOPES",
    "ExitCondition",
    "scope_mask",
    "forced_exit_depth",
    "random_exit_depth",
    "sample_train_exit_depth",
    "evaluate_conditions",
    "memory_drift",
    "default_conditions",
]

SCOPES = ("pre", "write", "carry", "read", "all")
HOP_SCOPES = ("write1", "write2")  # two_hop only: the A -> B pair, the B -> C pair


@dataclass(frozen=True)
class ExitCondition:
    """One evaluation condition.

    ``exit_loop`` set: every token in ``scope`` exits after that many loops.
    ``rate`` set instead: each token in ``scope`` independently exits with
    probability ``rate``, at a depth drawn uniformly from 1..n_loops-1 -- the
    exit pattern a halting policy would produce if it stopped that share of
    tokens early. Neither set: the full-depth reference.
    """

    scope: str = "none"
    exit_loop: Optional[int] = None
    rate: Optional[float] = None

    @property
    def name(self) -> str:
        if self.scope == "none":
            return "full"
        if self.exit_loop is not None:
            return f"{self.scope}@{self.exit_loop}"
        return f"{self.scope}~{self.rate:g}"


def _positions(batch: ProbeBatch, seq_len: int):
    q = seq_len - 3  # SyntheticGenerator.query_pos
    p = (q - batch.distance).view(-1, 1)  # fact key position, per row
    pos = torch.arange(seq_len).view(1, -1)
    return q, p, pos


def scope_mask(batch: ProbeBatch, scope: str, seq_len: int) -> Tensor:
    """(B, T) bool: which tokens a condition's exits apply to."""
    if batch.tokens.shape[1] != seq_len:
        raise ValueError(f"batch has length {batch.tokens.shape[1]}, expected {seq_len}")
    q, p, pos = _positions(batch, seq_len)
    facts = (pos == p) | (pos == p + 1)
    if batch.hop2_distance is not None:  # two_hop: the second pair B -> C is a fact too
        p2 = (q - batch.hop2_distance).view(-1, 1)
        facts = facts | (pos == p2) | (pos == p2 + 1)
    if scope == "write":
        return facts
    if scope in HOP_SCOPES:
        if batch.hop2_distance is None:
            raise ValueError(f"scope {scope!r} needs a two_hop batch")
        if scope == "write1":
            return (pos == p) | (pos == p + 1)
        p2 = (q - batch.hop2_distance).view(-1, 1)
        return (pos == p2) | (pos == p2 + 1)
    if scope == "carry":
        return (pos >= p + 2) & (pos < q) & ~facts
    if scope == "read":
        return ((pos == q) | (pos == q + 1)).expand(batch.tokens.shape[0], -1)
    if scope == "pre":
        return pos < p
    if scope == "all":
        return torch.ones_like(batch.tokens, dtype=torch.bool)
    raise ValueError(f"unknown scope {scope!r}; expected one of {SCOPES + HOP_SCOPES}")


def forced_exit_depth(
    batch: ProbeBatch, scope: str, exit_loop: int, n_loops: int, seq_len: int
) -> Tensor:
    """Every token in ``scope`` runs ``exit_loop`` loops; the rest run all."""
    if not 1 <= exit_loop <= n_loops:
        raise ValueError(f"exit_loop={exit_loop} outside 1..{n_loops}")
    depth = torch.full(batch.tokens.shape, n_loops, dtype=torch.long)
    depth[scope_mask(batch, scope, seq_len)] = exit_loop
    return depth


def random_exit_depth(
    mask: Tensor, rate: float, n_loops: int, generator: torch.Generator
) -> Tensor:
    """Tokens in ``mask`` exit with probability ``rate`` at depth U{1..n_loops-1}."""
    if n_loops < 2:
        raise ValueError("random exits need n_loops >= 2")
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"rate={rate} outside [0, 1]")
    shape = mask.shape
    exits = (torch.rand(shape, generator=generator) < rate) & mask
    shallow = torch.randint(1, n_loops, shape, generator=generator)
    depth = torch.full(shape, n_loops, dtype=torch.long)
    return torch.where(exits, shallow, depth)


def sample_train_exit_depth(
    batch_size: int, seq_len: int, rate: float, n_loops: int, *, seed: int, step: int, micro: int
) -> Tensor:
    """Training-time random exits, a pure function of (seed, step, micro).

    Keyed like the data generator so a resumed run draws exactly the exits an
    uninterrupted one would have.
    """
    g = torch.Generator()
    g.manual_seed((seed * 1_000_003 + step * 1_009 + micro * 7 + 0x5EED) % (2**63 - 1))
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    return random_exit_depth(mask, rate, n_loops, g)


def default_conditions(
    n_loops: int, rates: Sequence[float] = (0.25, 0.5, 0.75, 1.0), *, two_hop: bool = False
) -> List[ExitCondition]:
    """Full depth; every scope at every shallower exit loop; random-rate sweeps."""
    out = [ExitCondition()]
    for scope in SCOPES + (HOP_SCOPES if two_hop else ()):
        for k in range(1, n_loops):
            out.append(ExitCondition(scope=scope, exit_loop=k))
    for scope in ("carry", "all"):
        for r in rates:
            out.append(ExitCondition(scope=scope, rate=float(r)))
    return out


def _exit_depth_for(
    cond: ExitCondition, batch: ProbeBatch, n_loops: int, seq_len: int, g: torch.Generator
) -> Optional[Tensor]:
    if cond.scope == "none":
        return None
    if cond.exit_loop is not None:
        return forced_exit_depth(batch, cond.scope, cond.exit_loop, n_loops, seq_len)
    if cond.rate is not None:
        return random_exit_depth(scope_mask(batch, cond.scope, seq_len), cond.rate, n_loops, g)
    raise ValueError(f"condition {cond} sets neither exit_loop nor rate")


@torch.no_grad()
def evaluate_conditions(
    model,
    gen: SyntheticGenerator,
    conditions: Iterable[ExitCondition],
    *,
    n_per_distance: int = 256,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
    seed: int = 0,
    autocast_dtype: Optional[torch.dtype] = None,
) -> List[Dict]:
    """Deployed (recurrent) accuracy and answer NLL per condition and distance.

    Every condition is scored on the SAME fixed evaluation sequences, so the
    difference between a condition and ``full`` is a paired comparison.
    """
    n_loops = model.cfg.n_loops
    seq_len = gen.seq_len
    batches = gen.eval_batches(batch_size=batch_size, n_per_distance=n_per_distance)
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    rows: List[Dict] = []
    try:
        for ci, cond in enumerate(conditions):
            hits: Dict[int, int] = {}
            total: Dict[int, int] = {}
            nll_sum: Dict[int, float] = {}
            for bi, batch in enumerate(batches):
                g = torch.Generator()
                g.manual_seed((seed * 1_000_003 + ci * 10_007 + bi) % (2**63 - 1))
                depth = _exit_depth_for(cond, batch, n_loops, seq_len, g)
                tokens = batch.tokens.to(device)
                ctx = (
                    torch.autocast(device.type, dtype=autocast_dtype)
                    if autocast_dtype is not None
                    else torch.autocast(device.type, enabled=False)
                )
                with ctx:
                    logits = model.forward_recurrent(tokens, exit_depth=depth).logits
                rows_idx = torch.arange(tokens.shape[0], device=logits.device)
                ans = logits[rows_idx, batch.answer_idx.to(logits.device)].float()
                gold = batch.targets[torch.arange(tokens.shape[0]), batch.answer_idx].to(
                    logits.device
                )
                correct = (ans.argmax(-1) == gold).cpu()
                nll = torch.nn.functional.cross_entropy(ans, gold, reduction="none").cpu()
                for i, d in enumerate(batch.distance.tolist()):
                    total[d] = total.get(d, 0) + 1
                    hits[d] = hits.get(d, 0) + int(correct[i])
                    nll_sum[d] = nll_sum.get(d, 0.0) + float(nll[i])
            for d in sorted(total):
                rows.append(
                    {
                        "condition": cond.name,
                        "scope": cond.scope,
                        "exit_loop": cond.exit_loop,
                        "rate": cond.rate,
                        "distance": d,
                        "acc": hits[d] / total[d],
                        "nll": nll_sum[d] / total[d],
                        "n": total[d],
                    }
                )
    finally:
        model.train(was_training)
    return rows


@torch.no_grad()
def memory_drift(
    model,
    gen: SyntheticGenerator,
    *,
    scope: str,
    exit_loop: int,
    n_per_distance: int = 64,
    batch_size: int = 64,
    device: Optional[torch.device] = None,
) -> Dict[str, List[float]]:
    """How far the memory moves from its full-depth trajectory after an exit.

    For each distance D, returns the mean over sequences of
    ``||m_t(exit) - m_t(full)|| / ||m_t(full)||`` at every offset
    ``t - (p + 1)`` from the fact's value token, for offsets 0..D (offset D is
    the answer position). Under ``scope='write'`` this traces how a one-time
    write error persists or decays; under ``scope='carry'`` how errors from
    many shallow carry steps accumulate.
    """
    n_loops = model.cfg.n_loops
    seq_len = gen.seq_len
    device = device or next(model.parameters()).device
    batches = gen.eval_batches(batch_size=batch_size, n_per_distance=n_per_distance)
    was_training = model.training
    model.eval()
    sums: Dict[int, Tensor] = {}
    counts: Dict[int, int] = {}
    try:
        for batch in batches:
            tokens = batch.tokens.to(device)
            depth = forced_exit_depth(batch, scope, exit_loop, n_loops, seq_len)
            with torch.autocast(device.type, enabled=False):
                m_full = model.forward_recurrent(tokens).m.float()
                m_exit = model.forward_recurrent(tokens, exit_depth=depth).m.float()
            rel = (m_exit - m_full).norm(dim=-1) / m_full.norm(dim=-1).clamp_min(1e-12)
            rel = rel.cpu()
            q = seq_len - 3
            for i, d in enumerate(batch.distance.tolist()):
                start = q - d + 1  # value token p + 1
                seg = rel[i, start : start + d + 1]  # offsets 0..D
                sums[d] = sums.get(d, torch.zeros(d + 1)) + seg
                counts[d] = counts.get(d, 0) + 1
    finally:
        model.train(was_training)
    return {str(d): (sums[d] / counts[d]).tolist() for d in sorted(sums)}
