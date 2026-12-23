"""Early exits in a looped decoder that carries memory across tokens.

Trains looped Maglev decoders through the recurrence (BPTT) on delayed recall,
then deploys each one under experimenter-imposed early exits and scores
long-range retrieval per distance. Exits are forced, not chosen by a halting
policy, so what an exit does is measured apart from how good any policy is.

Presets (all resumable; a finished cell is cached by its result.json):

    pilot    the go/no-go test. Arms plain and res, 3 seeds.
    main     the headline grid. Adds the depth-invariant gate (res_loop1) and
             depth-randomised training (res_rand, the CHASE-style baseline),
             5 seeds.
    breadth  16 values with 4 distractors (chance 1/16), so a drop is not a
             coin flip. res, res_loop1, res_rand, 5 seeds.
    deep     two layers per loop (reach 24, distances 32..96), 3 seeds: does
             the result hold with more layers per loop.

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
    python scripts/loop_study.py --preset pilot --out-dir runs/pilot --plan
    python scripts/loop_study.py --preset pilot --out-dir runs/pilot
    python scripts/loop_study.py --preset pilot --out-dir runs/pilot --summary
    python scripts/loop_study.py --preset pilot --out-dir runs/pilot --reeval
    python scripts/loop_study.py --preset pilot --out-dir /tmp/smoke --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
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
from rwc.exits import default_conditions, evaluate_conditions, memory_drift  # noqa: E402
from rwc.model.maglev import MaglevModel  # noqa: E402
from rwc.train import Trainer  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"

# One shared block looped 4 times. Local reach = n_loops * L * (W-1) = 12, so the
# distances 16..48 are 1.33x..4x the reach: the same ratio as A-'s ladder
# (reach 6, distances 8..24). fp32 throughout: the models are tiny, a T4 is
# launch-bound at this size either way, and fp32 keeps CPU and GPU comparable.
BASE: Dict[str, Any] = {
    "model.d_model": 128, "model.n_heads": 4, "model.n_kv_heads": 2,
    "model.n_layers": 1, "model.window": 4,
    "model.prefiller_pattern": "S", "model.decoder_pattern": "S",
    "model.n_loops": 4,
    "data.task": "delayed_recall",
    "data.seq_len": 56, "model.max_seq_len": 56,
    "data.distances": [16, 24, 32, 48],
    "data.loss_on_answer_only": True,
    "data.n_values": 2, "data.n_keys": 4, "data.n_filler": 8, "data.n_distractors": 0,
    "optim.total_steps": 1500, "optim.warmup": 100, "optim.lr": 3e-3,
    "optim.global_tokens_per_step": 32 * 56, "optim.micro_batch": 32,
    "optim.train_mode": "bptt", "optim.precision": "fp32",
    "run.ckpt_every": 100, "run.log_every": 250,
}

BREADTH = {"data.n_values": 16, "data.n_keys": 16, "data.n_filler": 16, "data.n_distractors": 4}

DEEP = {
    "model.n_layers": 2, "model.prefiller_pattern": "SL", "model.decoder_pattern": "SS",
    "data.seq_len": 104, "model.max_seq_len": 104, "data.distances": [32, 48, 64, 96],
    "optim.global_tokens_per_step": 32 * 104,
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

# Measured on 2 CPU cores for BASE (one block x 4 loops, seq 56): 0.58 s/step.
# The deep geometry measured 2.26 s/step. A T4 is not assumed to be faster at
# this size; the runner prints the real rate after the first cell.
PRESETS: Dict[str, Dict[str, Any]] = {
    "pilot": {"arms": ["plain", "res"], "seeds": [0, 1, 2], "extra": {}, "s_per_step": 0.58},
    "main": {"arms": ["plain", "res", "res_loop1", "res_rand", "res_loop1_rand"],
             "seeds": [0, 1, 2, 3, 4], "extra": {}, "s_per_step": 0.58},
    "breadth": {"arms": ["res", "res_loop1", "res_rand"], "seeds": [0, 1, 2, 3, 4],
                "extra": BREADTH, "s_per_step": 0.58},
    "deep": {"arms": ["res", "res_loop1"], "seeds": [0, 1, 2], "extra": DEEP, "s_per_step": 2.26},
}

DRIFT = [("write", 1), ("carry", 1), ("all", 1)]

# Decision thresholds. These are my picks for a go/no-go read of a small pilot,
# not a significance test; the main preset reports seed-level spread too.
SOLVED_ACC = 0.95       # full-depth accuracy every distance must reach
EFFECT_DROP = 0.10      # accuracy drop that counts as an effect
SLOPE_DROP = 0.10       # extra drop at the longest vs shortest distance


# --------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------


def cells(preset: str, arms: Optional[List[str]], seeds: Optional[List[int]]) -> List[Dict[str, Any]]:
    p = PRESETS[preset]
    out = []
    for seed in (seeds if seeds is not None else p["seeds"]):
        for arm in (arms if arms is not None else p["arms"]):
            if arm not in ARMS:
                raise SystemExit(f"unknown arm {arm!r}; choose from {sorted(ARMS)}")
            over = dict(BASE)
            over.update(p["extra"])
            over.update(ARMS[arm])
            over["run.seed"] = seed
            out.append({"name": f"{preset}_{arm}_s{seed}", "preset": preset, "arm": arm,
                        "seed": seed, "over": over})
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


def _evaluate(model: MaglevModel, data, n_eval: int, device: torch.device, seed: int) -> Dict[str, Any]:
    conds = default_conditions(model.cfg.n_loops)
    rows = evaluate_conditions(model, data, conds, n_per_distance=n_eval,
                               batch_size=min(n_eval, 256), device=device, seed=seed)
    drift = {f"{s}@{k}": memory_drift(model, data, scope=s, exit_loop=k,
                                      n_per_distance=min(64, n_eval), batch_size=64,
                                      device=device)
             for s, k in DRIFT}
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
        "solved": all(r["acc"] >= SOLVED_ACC for r in full),
        "chance": chance,
    }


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
    train_s = time.time() - t0
    s_per_step = train_s / max(1, trainer.step - s0)

    model = trainer.model
    weights = run_dir / "model.pt"
    torch.save(model.state_dict(), weights)
    ev = _evaluate(model, trainer.data, n_eval, device, cfg.run.seed)

    payload = {
        "name": cell["name"], "preset": cell["preset"], "arm": cell["arm"], "seed": cell["seed"],
        "n_params": sum(p.numel() for n, p in model.named_parameters()
                        if "embed" not in n and "lm_head" not in n),
        "final_ce": trainer.history[-1].ce if trainer.history else None,
        "steps": trainer.step, "resumed_at": resumed_at,
        "s_per_step": s_per_step, "secs": time.time() - started,
        "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "git_commit": _git_commit(), "n_eval_per_distance": n_eval,
        "config": cfg.to_dict(),
        **ev,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp = result.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    tmp.replace(result)
    if trainer.ckpt_path.exists():
        trainer.ckpt_path.unlink()  # model.pt keeps the weights; optimizer state is not needed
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
        payload.update(_evaluate(model, data, n_eval, device, cfg.run.seed))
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


def summarise(out_dir: Path) -> int:
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(out_dir.glob("*/result.json"))]
    if not runs:
        print("no finished cells yet")
        return 1

    long_rows = []
    for r in runs:
        full = {x["distance"]: x for x in r["rows"] if x["condition"] == "full"}
        for x in r["rows"]:
            f = full[x["distance"]]
            long_rows.append({"run": r["name"], "arm": r["arm"], "seed": r["seed"],
                              "learned": r["learned"], "solved": r["solved"], **x,
                              "acc_drop": f["acc"] - x["acc"], "nll_rise": x["nll"] - f["nll"]})
    csv_path = out_dir / "summary_long.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(long_rows[0]))
        w.writeheader()
        w.writerows(long_rows)

    arms = sorted({r["arm"] for r in runs}, key=lambda a: list(ARMS).index(a))
    dists = sorted({x["distance"] for x in runs[0]["rows"]})
    n_loops = runs[0]["config"]["model"]["n_loops"]
    lines: List[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    out(f"{len(runs)} finished cells in {out_dir}")
    out(f"distances {dists}, n_loops {n_loops}, chance {runs[0]['chance']:.3f}, "
        f"{runs[0]['n_eval_per_distance']} eval sequences per distance")
    out()
    out("1. Did the full-depth model learn? (deployed accuracy, all loops)")
    out(f"{'arm':<16}{'solved':>8}  " + "  ".join(f"D{d:>3}" for d in dists) + "   min/run, s/step")
    for arm in arms:
        rs = [r for r in runs if r["arm"] == arm]
        accs = {d: _mean([next(x["acc"] for x in r["rows"] if x["condition"] == "full"
                               and x["distance"] == d) for r in rs]) for d in dists}
        out(f"{arm:<16}{sum(r['solved'] for r in rs):>3}/{len(rs):<4}  "
            + "  ".join(f"{accs[d]:.2f}" for d in dists)
            + f"   {_mean([r['secs'] for r in rs]) / 60:.0f}, {_mean([r['s_per_step'] for r in rs]):.2f}")
    out()
    out("2. Accuracy drop from early exits (full - exit), mean over SOLVED seeds; [min, max] over seeds")
    conds = [f"{s}@{k}" for s in ("pre", "write", "carry", "read", "all") for k in range(1, n_loops)]
    conds += [c for c in dict.fromkeys(x["condition"] for x in runs[0]["rows"]) if "~" in c]
    verdicts = {}
    for arm in arms:
        rs = [r for r in runs if r["arm"] == arm and r["solved"]]
        out(f"-- {arm}: {len(rs)} solved seed(s)")
        if not rs:
            out("   no solved seed: exits cannot be judged on a model that never learned the task")
            verdicts[arm] = "NO SOLVED SEED"
            continue
        out(f"   {'condition':<12}" + "".join(f"{'D' + str(d):>17}" for d in dists) + "   dNLL@Dmax")
        drops: Dict[str, Dict[int, List[float]]] = {}
        for c in conds:
            per_d = {}
            for d in dists:
                vals = []
                for r in rs:
                    full = next(x for x in r["rows"] if x["condition"] == "full" and x["distance"] == d)
                    cx = next((x for x in r["rows"] if x["condition"] == c and x["distance"] == d), None)
                    if cx is not None:
                        vals.append(full["acc"] - cx["acc"])
                per_d[d] = vals
            if not per_d[dists[0]]:
                continue
            drops[c] = per_d
            nll = _mean([next(x["nll"] for x in r["rows"] if x["condition"] == c and x["distance"] == dists[-1])
                         - next(x["nll"] for x in r["rows"] if x["condition"] == "full" and x["distance"] == dists[-1])
                         for r in rs])
            out(f"   {c:<12}" + "".join(
                f"{_mean(v):>+7.3f} [{min(v):+.2f},{max(v):+.2f}]" for v in (per_d[d] for d in dists))
                + f"   {nll:+.3f}")
        effect = [c for c in ("write@1", "carry@1") if c in drops
                  and max(_mean(drops[c][d]) for d in dists) >= EFFECT_DROP]
        slope = [c for c in ("write@1", "carry@1") if c in drops
                 and _mean(drops[c][dists[-1]]) - _mean(drops[c][dists[0]]) >= SLOPE_DROP]
        ctrl = drops.get("pre@1")
        ctrl_txt = "" if ctrl is None else f"; control pre@1 max drop {max(_mean(ctrl[d]) for d in dists):+.3f}"
        verdicts[arm] = (f"effect: {', '.join(effect) or 'none'}; "
                         f"grows with distance: {', '.join(slope) or 'no'}{ctrl_txt}")
    out()
    out(f"3. Verdict (thresholds: solved >= {SOLVED_ACC} at every distance; "
        f"effect = drop >= {EFFECT_DROP}; growth = extra drop >= {SLOPE_DROP} at Dmax vs Dmin)")
    for arm in arms:
        out(f"   {arm:<16}{verdicts[arm]}")
    v = verdicts.get("res", "")
    out()
    if v.startswith("NO SOLVED") or not v:
        out("   DECISION: undecided. The identity-path arm never solved the task at full depth, so")
        out("   the pilot says nothing about exits yet. Train longer (--steps) before reading it.")
    elif "effect: none" in v:
        out("   DECISION: no exit effect on the identity-path arm. The headline claim, as framed, is")
        out("   dead; read the plain arm and the drift curves before choosing a new framing.")
    elif "grows with distance: no" in v:
        out("   DECISION: exits hurt, but the damage does not grow with distance. A real but")
        out("   weaker paper: check drift curves for the mechanism, then run the main preset.")
    else:
        out("   DECISION: GO. Exits hurt retrieval and the damage grows with distance.")
        out("   Run the main preset next (it adds the depth-invariant gate and the CHASE-style fix).")
    out()
    out("4. Memory drift ||m_exit - m_full|| / ||m_full|| at the answer position, mean over solved seeds")
    for arm in arms:
        rs = [r for r in runs if r["arm"] == arm and r["solved"]] or [r for r in runs if r["arm"] == arm]
        for key in [f"{s}@{k}" for s, k in DRIFT]:
            vals = {d: _mean([r["drift"][key][str(d)][-1] for r in rs]) for d in dists}
            out(f"   {arm:<16}{key:<9}" + "  ".join(f"D{d}:{vals[d]:.3f}" for d in dists))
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

    todo = cells(args.preset, args.arms, args.seeds)
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= k < n:
            raise SystemExit(f"--shard {args.shard}: need 0 <= K < N")
        todo = todo[k::n]
    p = PRESETS[args.preset]
    steps = args.steps or BASE["optim.total_steps"]
    if args.plan:
        est = len(todo) * steps * p["s_per_step"] / 3600
        print(f"{len(todo)} cells ({', '.join(c['name'] for c in todo)})")
        print(f"~{est:.1f} h if a step costs what it did on 2 CPU cores ({p['s_per_step']} s); "
              "the real rate is printed after the first cell")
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
        r = run_cell(cell, out_dir, n_eval=args.eval_n, smoke=args.smoke, steps=args.steps, device=device)
        state = "SOLVED" if r["solved"] else ("learned" if r["learned"] else "at chance")
        print(f"[{i}/{len(todo)}] {r['name']:<24} full-depth acc {r['full_acc_mean']:.3f} {state}"
              f"  [{r['secs'] / 60:.1f} min, {r['s_per_step']:.2f} s/step]", flush=True)
    if args.shard:
        print("shard finished; run --summary once every shard is done", flush=True)
        return 0
    return summarise(out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
