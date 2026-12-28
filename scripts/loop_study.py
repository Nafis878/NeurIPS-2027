"""Early exits in a looped decoder that carries memory across tokens.

Trains looped Maglev decoders through the recurrence (BPTT), then deploys each
one under experimenter-imposed early exits and scores long-range retrieval per
distance. Exits are forced, not chosen by a halting policy, so what an exit does
is measured apart from how good any policy is.

Exits can only be judged where two things hold, and the summary checks both:
the full-depth model solved the task, and the task needs the extra loops
(stopping EVERY token after loop 1, condition all@1, costs accuracy). If the
second fails the verdict is "uninformative", not "no effect".

Geometries (local reach = n_loops * layers * (window - 1); distances 1.33x..4x it):

    ladder   A-'s ladder exactly: 2 separate layers, no loops (positive control)
    loop2    1 shared block x 2 loops: the ladder's depth, reach and distances
    loop4    1 shared block x 4 loops: reach 12, distances 16..48
    deep     2 layers x 4 loops: reach 24, distances 32..96

Tasks:

    recall2   A-'s ladder task: one 2-valued fact (chance 1/2)
    recall16  16 values, 2 distractor pairs (chance 1/16), A-'s breadth setting
    hop2      A -> B and B -> C, both beyond the reach; asked A, answer C (16 values)

Presets (all resumable; a finished cell is cached by its result.json):

    calib    stage 0: which (geometry, task) does the identity path learn, and does
             the task need depth? res, seed 0, 3000 steps, most promising first
    pilot    stage 1: plain and res, 3 seeds, on loop2/hop2 unless --geometries/--task
    main     stage 2: adds the depth-invariant gate (res_loop1) and depth-randomised
             training (res_rand, the CHASE-style fix), 5 seeds
    deep     two layers per loop, 3 seeds

Arms:
    plain           stateless write, m_t = norm(h_t): A-'s latch-like rule
    res             identity path, m_t = f m_{t-1} + (1-f) norm(h_t), f from
                    the state after the token's LAST loop (A-'s rule)
    res_loop1       identity path with f from the state after the FIRST loop,
                    which every token runs: retention cannot see the exit
    res_rand        res, trained with random exits on half the tokens
    res_loop1_rand  res_loop1, trained the same way
    plain_rand      plain, trained the same way

Usage:
    python scripts/loop_study.py --preset calib --out-dir runs/calib --plan
    python scripts/loop_study.py --preset calib --out-dir runs/calib
    python scripts/loop_study.py --out-dir runs/calib --summary
    python scripts/loop_study.py --preset pilot --geometries loop2 --task hop2 --out-dir runs/pilot
    python scripts/loop_study.py --out-dir runs/pilot --reeval
    python scripts/loop_study.py --preset pilot --out-dir /tmp/smoke --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from rwc.analysis import wilson_interval  # noqa: E402
from rwc.config import load_config  # noqa: E402
from rwc.exits import ExitCondition, default_conditions, evaluate_conditions, memory_drift  # noqa: E402
from rwc.model.maglev import MaglevModel  # noqa: E402
from rwc.train import Trainer  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"

# The training recipe is A-'s CPU ladder (scripts/cpu_ladder.py in Nafis878/A-):
# delayed recall, 2 values, answer-only loss, trained through the recurrence,
# 1500 steps of 32 sequences. fp32 throughout: the models are tiny, a T4 gains
# little from fp16 at this size, and fp32 keeps CPU and GPU runs comparable.
BASE: Dict[str, Any] = {
    "model.d_model": 128, "model.n_heads": 4, "model.n_kv_heads": 2, "model.window": 4,
    "data.task": "delayed_recall", "data.loss_on_answer_only": True,
    "data.n_values": 2, "data.n_keys": 4, "data.n_filler": 8, "data.n_distractors": 0,
    "optim.total_steps": 1500, "optim.warmup": 100, "optim.lr": 3e-3, "optim.micro_batch": 32,
    "optim.train_mode": "bptt", "optim.precision": "fp32",
    "run.ckpt_every": 100, "run.log_every": 250,
}


def _geometry(n_layers: int, n_loops: int, distances: List[int], seq_len: int) -> Dict[str, Any]:
    return {
        "model.n_layers": n_layers, "model.n_loops": n_loops,
        "model.prefiller_pattern": "S" if n_layers == 1 else "SL",
        "model.decoder_pattern": "S" * n_layers,
        "data.seq_len": seq_len, "model.max_seq_len": seq_len, "data.distances": distances,
        "optim.global_tokens_per_step": 32 * seq_len,
    }


# Local reach is n_loops * L * (W - 1), and every geometry probes at 1.33x..4x it,
# as A-'s ladder does, so the fact can only come back through memory.
GEOMETRIES: Dict[str, Dict[str, Any]] = {
    # A-'s ladder exactly: two separate layers, no looping. The positive control.
    "ladder": _geometry(2, 1, [8, 12, 16, 24], 48),
    # One shared block looped twice: the ladder's depth (2), reach (6) and
    # distances, with the two layers' weights tied. The closest looped match.
    "loop2": _geometry(1, 2, [8, 12, 16, 24], 48),
    # One shared block looped 4 times: reach 12.
    "loop4": _geometry(1, 4, [16, 24, 32, 48], 56),
    # Two layers looped 4 times: reach 24.
    "deep": _geometry(2, 4, [32, 48, 64, 96], 104),
}

# Seconds per step measured on 2 CPU cores with nothing else running; for --plan only.
S_PER_STEP = {"ladder": 0.25, "loop2": 0.3, "loop4": 0.58, "deep": 2.26}

# Tasks. "solved" is the full-depth accuracy every distance must reach before
# exits are judged on that seed.
TASKS: Dict[str, Dict[str, Any]] = {
    # A-'s ladder task: one 2-valued fact, chance 1/2.
    "recall2": {"over": {}, "solved_acc": 0.95},
    # A-'s 16-value setting (breadth_runs/dr16_* in Nafis878/A-): 16 values, 16
    # keys, 2 distractor pairs, chance 1/16. A-'s identity path reached 0.85-0.95.
    "recall16": {"over": {"data.n_values": 16, "data.n_keys": 16, "data.n_filler": 16,
                          "data.n_distractors": 2}, "solved_acc": 0.80},
    # Two chained facts A -> B and B -> C, both beyond the local reach; asked A,
    # answer C. Two sequential reads from memory, so the extra loop should matter.
    "hop2": {"over": {"data.task": "two_hop", "data.hops_beyond_reach": True,
                      "data.n_values": 16, "data.n_keys": 16, "data.n_filler": 16,
                      "data.n_distractors": 2}, "solved_acc": 0.80,
             # two_hop needs d1 >= reach + 3 so the second pair fits beyond the reach
             "distances": {"ladder": [12, 16, 24, 32], "loop2": [12, 16, 24, 32],
                           "loop4": [16, 24, 32, 48], "deep": [32, 48, 64, 96]}},
}

ARMS: Dict[str, Dict[str, Any]] = {
    "plain": {"model.memory_residual": False},
    "res": {"model.memory_residual": True},
    "res_loop1": {"model.memory_residual": True, "model.memory_gate_source": "loop1"},
    "res_rand": {"model.memory_residual": True, "optim.train_exit_rate": 0.5},
    "res_loop1_rand": {"model.memory_residual": True, "model.memory_gate_source": "loop1",
                       "optim.train_exit_rate": 0.5},
    "plain_rand": {"model.memory_residual": False, "optim.train_exit_rate": 0.5},
}

# A preset is a list of (geometry, task) combos crossed with arms and seeds.
# --geometries and --task replace the combos.
PRESETS: Dict[str, Dict[str, Any]] = {
    # Stage 0. Which (geometry, task) can the identity-path model learn, and does
    # the task need the extra loops? Exits mean nothing until both hold.
    # Ordered most promising first, so a session cut short still answers the
    # main question. loop2/recall2 is left out: on 2 CPU cores it learned
    # perfectly but did not need its second loop (exiting every token after
    # loop 1 cost nothing), so exits cannot be judged on it.
    "calib": {"combos": [("loop2", "hop2"), ("ladder", "hop2"), ("loop4", "hop2"),
                         ("loop2", "recall16"), ("loop4", "recall2"), ("ladder", "recall2")],
              "arms": ["res"], "seeds": [0], "steps": 3000},
    # Stage 1. The go/no-go test, on a combo that calib passed.
    "pilot": {"combos": [("loop2", "hop2")], "arms": ["plain", "res"], "seeds": [0, 1, 2]},
    # Stage 2.
    "main": {"combos": [("loop2", "hop2")],
             "arms": ["plain", "res", "res_loop1", "res_rand", "res_loop1_rand"],
             "seeds": [0, 1, 2, 3, 4]},
    "deep": {"combos": [("deep", "hop2")], "arms": ["res", "res_loop1"], "seeds": [0, 1, 2]},
}

DRIFT_SCOPES = ("write", "carry", "all")

# Decision thresholds. These are my picks for a go/no-go read of a small pilot,
# not a significance test; the main preset reports seed-level spread too.
SOLVED_ACC = 0.95       # full-depth accuracy every distance must reach (presets may lower it)
EFFECT_DROP = 0.10      # accuracy drop that counts as an effect
SLOPE_DROP = 0.10       # extra drop at the longest vs shortest distance


# --------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------


def cells(preset: str, arms: Optional[List[str]], seeds: Optional[List[int]],
          geometries: Optional[List[str]] = None, task: Optional[str] = None) -> List[Dict[str, Any]]:
    p = PRESETS[preset]
    combos = list(p["combos"])
    if geometries is not None or task is not None:
        geoms = geometries if geometries is not None else sorted({g for g, _ in combos}, key=list(GEOMETRIES).index)
        tasks = [task] if task is not None else sorted({t for _, t in combos}, key=list(TASKS).index)
        combos = [(g, t) for g in geoms for t in tasks]
    out = []
    for geom, tname in combos:
        if geom not in GEOMETRIES:
            raise SystemExit(f"unknown geometry {geom!r}; choose from {list(GEOMETRIES)}")
        if tname not in TASKS:
            raise SystemExit(f"unknown task {tname!r}; choose from {list(TASKS)}")
        t = TASKS[tname]
        for seed in (seeds if seeds is not None else p["seeds"]):
            for arm in (arms if arms is not None else p["arms"]):
                if arm not in ARMS:
                    raise SystemExit(f"unknown arm {arm!r}; choose from {list(ARMS)}")
                if GEOMETRIES[geom]["model.n_loops"] == 1 and "optim.train_exit_rate" in ARMS[arm]:
                    raise SystemExit(f"arm {arm} needs a looped geometry, not {geom}")
                over = dict(BASE)
                over.update(GEOMETRIES[geom])
                over.update(t["over"])
                if "distances" in t:
                    over["data.distances"] = t["distances"][geom]
                over.update(ARMS[arm])
                if "steps" in p:
                    over["optim.total_steps"] = p["steps"]
                over["run.seed"] = seed
                out.append({"name": f"{preset}_{geom}_{tname}_{arm}_s{seed}", "preset": preset,
                            "geometry": geom, "task": tname, "arm": arm, "seed": seed,
                            "over": over, "solved_acc": t["solved_acc"]})
    return out


def _git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def _config(cell: Dict[str, Any], out_dir: Path, smoke: bool, steps: Optional[int]):
    over = dict(cell["over"])
    over["run.name"] = cell["name"]
    over["run.out_dir"] = str(out_dir)
    if steps is not None:
        over["optim.total_steps"] = steps
        over["optim.warmup"] = min(over["optim.warmup"], max(1, steps // 10))
    if smoke:
        over["optim.total_steps"] = 12
        over["optim.warmup"] = 2
        over["run.ckpt_every"] = 5
        over["run.log_every"] = 1000
        over["model.d_model"] = 32
    return load_config(CONFIGS / "tiny_synth.yaml", overrides=over,
                       cuda_available=torch.cuda.is_available())


def _evaluate(model: MaglevModel, data, n_eval: int, device: torch.device, seed: int,
              solved_acc: float = SOLVED_ACC) -> Dict[str, Any]:
    n_loops = model.cfg.n_loops
    two_hop = data.data.task == "two_hop"
    conds = default_conditions(n_loops, two_hop=two_hop) if n_loops > 1 else [ExitCondition()]
    rows = evaluate_conditions(model, data, conds, n_per_distance=n_eval,
                               batch_size=min(n_eval, 256), device=device, seed=seed)
    drift = {f"{s}@1": memory_drift(model, data, scope=s, exit_loop=1,
                                    n_per_distance=min(64, n_eval), batch_size=64, device=device)
             for s in DRIFT_SCOPES} if n_loops > 1 else {}
    full = [r for r in rows if r["condition"] == "full"]
    n = sum(r["n"] for r in full)
    mean = sum(r["acc"] * r["n"] for r in full) / n
    chance = 1.0 / data.data.n_values
    hi = wilson_interval(round(chance * n), n)[1]
    return {
        "rows": rows,
        "drift": drift,
        "full_acc_mean": mean,
        "learned": mean > hi,
        "solved": all(r["acc"] >= solved_acc for r in full),
        "solved_acc": solved_acc,
        "chance": chance,
    }


class InterruptedRun(Exception):
    """Training was stopped (Ctrl-C, SIGTERM, a Colab interrupt) before its last step.

    The trainer has already saved a checkpoint; no result is written, so the run
    is not mistaken for a finished one, and re-running resumes it.
    """


def run_cell(cell: Dict[str, Any], out_dir: Path, *, n_eval: int, smoke: bool,
             steps: Optional[int], device: torch.device) -> Dict[str, Any]:
    run_dir = out_dir / cell["name"]
    result = run_dir / "result.json"
    if result.exists():
        return json.loads(result.read_text(encoding="utf-8"))

    cfg = _config(cell, out_dir, smoke, steps)
    started = time.time()
    trainer = Trainer(cfg, device=device)
    resumed_at = trainer.step if trainer.maybe_resume() else 0
    t0, s0 = time.time(), trainer.step
    trainer.run(quiet=True)
    if trainer.step < cfg.optim.total_steps:
        raise InterruptedRun(
            f"{cell['name']} stopped at step {trainer.step}/{cfg.optim.total_steps}; "
            "its checkpoint is saved and re-running resumes it"
        )
    train_s = time.time() - t0
    s_per_step = train_s / max(1, trainer.step - s0)

    model = trainer.model
    weights = run_dir / "model.pt"
    torch.save(model.state_dict(), weights)
    ev = _evaluate(model, trainer.data, n_eval, device, cfg.run.seed, cell["solved_acc"])

    payload = {
        "name": cell["name"], "preset": cell["preset"], "geometry": cell["geometry"],
        "task": cell["task"],
        "arm": cell["arm"], "seed": cell["seed"],
        "n_params": sum(p.numel() for n, p in model.named_parameters()
                        if "embed" not in n and "lm_head" not in n),
        "final_ce": trainer.history[-1].ce if trainer.history else None,
        "steps": trainer.step, "resumed_at": resumed_at,
        "s_per_step": s_per_step, "secs": time.time() - started,
        "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "git_commit": _git_commit(), "n_eval_per_distance": n_eval,
        "torch": torch.__version__, "python": platform.python_version(),
        "config": cfg.to_dict(),
        **ev,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp = result.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    tmp.replace(result)
    if trainer.ckpt_path.exists():
        trainer.ckpt_path.unlink()  # model.pt keeps the weights; optimizer state is not needed
    if trainer._stop_requested:  # a stop that arrived during evaluation: keep the result, then stop
        raise InterruptedRun(f"stop requested; {cell['name']} finished and its result is saved")
    return payload


def reevaluate(out_dir: Path, n_eval: int, device: torch.device) -> None:
    """Re-score every finished cell from its saved weights (e.g. new conditions)."""
    from rwc.config import config_from_dict
    from rwc.data.synthetic import SyntheticGenerator

    for f in sorted(out_dir.glob("*/result.json")):
        payload = json.loads(f.read_text(encoding="utf-8"))
        weights = f.parent / "model.pt"
        if not weights.exists():
            print(f"skip {payload['name']}: no model.pt")
            continue
        cfg = config_from_dict(payload["config"], cuda_available=torch.cuda.is_available())
        model = MaglevModel(cfg.model).to(device)
        model.load_state_dict(torch.load(weights, map_location=device))
        data = SyntheticGenerator(cfg.data, cfg.model, seed=cfg.run.seed,
                                  n_distractors=cfg.data.n_distractors)
        payload.update(_evaluate(model, data, n_eval, device, cfg.run.seed,
                                 payload.get("solved_acc", SOLVED_ACC)))
        payload["n_eval_per_distance"] = n_eval
        f.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"re-evaluated {payload['name']}: full-depth acc {payload['full_acc_mean']:.3f}")


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _sd(xs: List[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _row(r: Dict[str, Any], cond: str, d: int) -> Optional[Dict[str, Any]]:
    return next((x for x in r["rows"] if x["condition"] == cond and x["distance"] == d), None)


def _summarise_geometry(geom: str, runs: List[Dict[str, Any]], out) -> str:
    arms = sorted({r["arm"] for r in runs}, key=lambda a: list(ARMS).index(a))
    dists = sorted({x["distance"] for x in runs[0]["rows"]})
    model = runs[0]["config"]["model"]
    n_loops = model["n_loops"]
    reach = n_loops * model["n_layers"] * (model["window"] - 1)
    out(f"=== {geom} (geometry/task): {model['n_layers']} layer(s) x {n_loops} loop(s), reach {reach}, "
        f"distances {dists}, chance {runs[0]['chance']:.3f}, "
        f"{runs[0]['n_eval_per_distance']} eval sequences per distance")
    out()
    out("1. Did the full-depth model learn? (deployed accuracy, all loops)")
    out(f"   {'arm':<16}{'solved':>8}  " + "  ".join(f"D{d:>3}" for d in dists) + "   min/run, s/step")
    for arm in arms:
        rs = [r for r in runs if r["arm"] == arm]
        accs = {d: _mean([_row(r, "full", d)["acc"] for r in rs]) for d in dists}
        out(f"   {arm:<16}{sum(r['solved'] for r in rs):>3}/{len(rs):<4}  "
            + "  ".join(f"{accs[d]:.2f}" for d in dists)
            + f"   {_mean([r['secs'] for r in rs]) / 60:.0f}, {_mean([r['s_per_step'] for r in rs]):.2f}")
    if n_loops == 1:
        out("   (no loops: exits do not apply; this geometry is the positive control)")
        out()
        solved = sum(r["solved"] for r in runs if r["arm"] == "res")
        return f"{geom}: positive control, res solved {solved}/{sum(r['arm'] == 'res' for r in runs)}"
    out()
    out("2. Accuracy drop from early exits (full - exit), mean over SOLVED seeds; [min, max] over seeds."
        " With no solved seed, seeds that learned (above chance) are shown, marked PROVISIONAL.")
    present = {x["condition"] for x in runs[0]["rows"]}
    conds = [f"{s}@{k}" for s in ("pre", "write", "write1", "write2", "carry", "read", "all")
             for k in range(1, n_loops) if f"{s}@{k}" in present]
    conds += [c for c in dict.fromkeys(x["condition"] for x in runs[0]["rows"]) if "~" in c]
    verdicts = {}
    for arm in arms:
        rs = [r for r in runs if r["arm"] == arm and r["solved"]]
        provisional = False
        if not rs:
            rs = [r for r in runs if r["arm"] == arm and r["learned"]]
            provisional = bool(rs)
        out(f"   -- {arm}: {len(rs)} {'LEARNED BUT UNSOLVED (PROVISIONAL)' if provisional else 'solved'} seed(s)")
        if not rs:
            out("      no seed above chance: exits cannot be judged on a model that never learned the task")
            verdicts[arm] = "NO SOLVED SEED"
            continue
        out(f"      {'condition':<12}" + "".join(f"{'D' + str(d):>17}" for d in dists) + "   dNLL@Dmax")
        drops: Dict[str, Dict[int, List[float]]] = {}
        for c in conds:
            per_d = {d: [_row(r, "full", d)["acc"] - _row(r, c, d)["acc"] for r in rs if _row(r, c, d)]
                     for d in dists}
            if not per_d[dists[0]]:
                continue
            drops[c] = per_d
            nll = _mean([_row(r, c, dists[-1])["nll"] - _row(r, "full", dists[-1])["nll"] for r in rs])
            out(f"      {c:<12}" + "".join(
                f"{_mean(v):>+7.3f} [{min(v):+.2f},{max(v):+.2f}]" for v in (per_d[d] for d in dists))
                + f"   {nll:+.3f}")
        effect = [c for c in ("write@1", "carry@1") if c in drops
                  and max(_mean(drops[c][d]) for d in dists) >= EFFECT_DROP]
        slope = [c for c in ("write@1", "carry@1") if c in drops
                 and _mean(drops[c][dists[-1]]) - _mean(drops[c][dists[0]]) >= SLOPE_DROP]
        ctrl = drops.get("pre@1")
        ctrl_txt = "" if ctrl is None else f"; control pre@1 max drop {max(_mean(ctrl[d]) for d in dists):+.3f}"
        # Uniform shallow depth (all@1) is the reference that separates two
        # stories. If partial exits hurt but stopping EVERY token at loop 1 does
        # not, the damage comes from depth MISMATCH between writers and readers,
        # not from missing depth. If nothing hurts, not even all@1, the task
        # does not need the extra loops and the test is uninformative.
        shallow = drops.get("all@1")
        shallow_max = None if shallow is None else max(_mean(shallow[d]) for d in dists)
        needs_depth = shallow_max is not None and shallow_max >= EFFECT_DROP
        depth_txt = "" if shallow_max is None else f"; all@1 max drop {shallow_max:+.3f}"
        if effect and not needs_depth:
            tag = "MISMATCH: "
        elif not effect and not needs_depth:
            tag = "UNINFORMATIVE: "
        else:
            tag = ""
        verdicts[arm] = ((("PROVISIONAL " if provisional else "") + tag)
                         + f"effect: {', '.join(effect) or 'none'}; "
                         f"grows with distance: {', '.join(slope) or 'no'}{ctrl_txt}{depth_txt}")
    out()
    out(f"3. Verdict (solved >= {runs[0].get('solved_acc', SOLVED_ACC)} at every distance; effect = drop >= {EFFECT_DROP}; "
        f"growth = extra drop >= {SLOPE_DROP} at Dmax vs Dmin)")
    for arm in arms:
        out(f"   {arm:<16}{verdicts[arm]}")
    v = verdicts.get("res", "")
    prov = v.startswith("PROVISIONAL ")
    core = v[len("PROVISIONAL "):] if prov else v
    if not v or v.startswith("NO SOLVED"):
        decision = ("undecided: the identity-path arm never learned the task at full depth, so this "
                    "says nothing about exits yet. Train longer (--steps) or use a geometry/task that "
                    "the calib preset shows it can learn.")
    elif core.startswith("UNINFORMATIVE"):
        decision = ("uninformative: no exit hurts, not even stopping every token after loop 1, so this "
                    "task does not need the extra loops and exits cannot be judged on it. Use a task "
                    "that needs depth or punishes mismatch (calib tries hop2 and more loops).")
    elif "effect: none" in core:
        decision = ("no effect: exits on the fact and carry tokens cost nothing although the task needs "
                    "depth (all@1 hurts). The headline claim, as framed, is dead.")
    elif core.startswith("MISMATCH"):
        growth = "and the damage grows with distance" if "grows with distance: no" not in core else \
                 "though the damage does not grow with distance"
        decision = ("GO (mismatch): exits on the fact or carry tokens hurt, but stopping EVERY token "
                    "after loop 1 does not, so the damage comes from depth inconsistency between "
                    f"writers and readers, not missing depth, {growth}. Run the main preset next.")
    elif "grows with distance: no" in core:
        decision = ("exits hurt, but the damage does not grow with distance: a real but weaker paper. "
                    "Check the drift curves for the mechanism, then run the main preset.")
    else:
        decision = ("GO: exits hurt retrieval and the damage grows with distance. Run the main "
                    "preset next (it adds the depth-invariant gate and the CHASE-style fix).")
    if prov:
        decision = ("PROVISIONAL (no seed reached the solved bar; read from seeds that learned): "
                    + decision)
    out(f"   DECISION: {decision}")
    out()
    out("4. Memory drift ||m_exit - m_full|| / ||m_full|| at the answer position (solved seeds, else all)")
    for arm in arms:
        rs = [r for r in runs if r["arm"] == arm and r["solved"]] or [r for r in runs if r["arm"] == arm]
        for key in sorted(rs[0]["drift"]):
            vals = {d: _mean([r["drift"][key][str(d)][-1] for r in rs]) for d in dists}
            out(f"   {arm:<16}{key:<9}" + "  ".join(f"D{d}:{vals[d]:.3f}" for d in dists))
    out()
    return f"{geom}: {decision}"


def summarise(out_dir: Path) -> int:
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(out_dir.glob("*/result.json"))]
    if not runs:
        print("no finished cells yet")
        return 1
    for r in runs:  # results written before geometries and tasks were named
        r.setdefault("geometry", "loop4" if r["config"]["model"]["n_loops"] == 4 else "unnamed")
        data = r["config"]["data"]
        r.setdefault("task", "hop2" if data["task"] == "two_hop"
                     else ("recall16" if data["n_values"] == 16 else "recall2"))

    long_rows = []
    for r in runs:
        for x in r["rows"]:
            f = _row(r, "full", x["distance"])
            long_rows.append({"run": r["name"], "geometry": r["geometry"], "task": r["task"],
                              "arm": r["arm"],
                              "seed": r["seed"], "learned": r["learned"], "solved": r["solved"], **x,
                              "acc_drop": f["acc"] - x["acc"], "nll_rise": x["nll"] - f["nll"]})
    csv_path = out_dir / "summary_long.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(long_rows[0]))
        w.writeheader()
        w.writerows(long_rows)

    lines: List[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    out(f"{len(runs)} finished cells in {out_dir}")
    out()
    rank = {g: i for i, g in enumerate(GEOMETRIES)}
    trank = {t: i for i, t in enumerate(TASKS)}
    groups = sorted({(r["geometry"], r["task"]) for r in runs},
                    key=lambda gt: (rank.get(gt[0], 99), trank.get(gt[1], 99), gt))
    decisions = [_summarise_geometry(f"{g}/{t}", [r for r in runs if (r["geometry"], r["task"]) == (g, t)], out)
                 for g, t in groups]
    out("Summary")
    for d in decisions:
        out(f"   {d}")
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {csv_path} and {out_dir / 'summary.txt'}")
    return 0


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="pilot")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--geometries", nargs="+", default=None, help=f"any of {list(GEOMETRIES)}")
    ap.add_argument("--task", default=None, choices=list(TASKS))
    ap.add_argument("--steps", type=int, default=None, help="override optim.total_steps")
    ap.add_argument("--eval-n", type=int, default=256, help="eval sequences per distance")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--reeval", action="store_true", help="re-score finished cells from model.pt")
    ap.add_argument("--smoke", action="store_true", help="tiny model, 12 steps: checks the pipeline only")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--shard", default=None,
                    help="K/N: run only every N-th cell starting at K, so N processes can share a GPU")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    if args.smoke:
        args.eval_n = min(args.eval_n, 16)

    if args.summary:
        return summarise(out_dir)
    if args.reeval:
        reevaluate(out_dir, args.eval_n, device)
        return summarise(out_dir)

    todo = cells(args.preset, args.arms, args.seeds, args.geometries, args.task)
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= k < n:
            raise SystemExit(f"--shard {args.shard}: need 0 <= K < N")
        todo = todo[k::n]
        # Several PyTorch processes on a 2-vCPU machine (Colab) thrash if each
        # uses every core: one CPU thread per shard.
        torch.set_num_threads(1)
    if args.plan:
        est = sum((args.steps or c["over"]["optim.total_steps"]) * S_PER_STEP[c["geometry"]]
                  for c in todo) / 3600
        print(f"{len(todo)} cells: {', '.join(c['name'] for c in todo)}")
        print(f"~{est:.1f} h of training at the step costs measured on 2 idle CPU cores, plus evaluation;"
              " the real rate is printed after each cell")
        return 0

    print(f"{len(todo)} cells -> {out_dir} on {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)
    t0 = time.time()
    for i, cell in enumerate(todo, 1):
        cached = (out_dir / cell["name"] / "result.json").exists()
        if not cached and args.max_hours and (time.time() - t0) / 3600 > args.max_hours:
            print(f"stopping: --max-hours {args.max_hours} reached; re-run to continue", flush=True)
            break
        if not cached:
            print(f"[{i}/{len(todo)}] {cell['name']} training...", flush=True)
        try:
            r = run_cell(cell, out_dir, n_eval=args.eval_n, smoke=args.smoke, steps=args.steps,
                         device=device)
        except InterruptedRun as e:
            print(f"stopped: {e}", flush=True)
            return 130
        state = "SOLVED" if r["solved"] else ("learned" if r["learned"] else "at chance")
        print(f"[{i}/{len(todo)}] {r['name']:<28} full-depth acc {r['full_acc_mean']:.3f} {state}"
              f"  [{r['secs'] / 60:.1f} min, {r['s_per_step']:.2f} s/step]", flush=True)
    if args.shard:
        print("shard finished; run --summary once every shard is done", flush=True)
        return 0
    return summarise(out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
