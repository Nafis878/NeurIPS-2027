"""Check a campaign's runs: is each one finished, complete and trustworthy?

Redoes, from the run folders alone, every check made by hand on the campaign_v1
sessions: which runs of each session are done, half-done, failed or not
started; whether each finished run trained every step, logged every step with
finite numbers and was evaluated on every exit condition at every distance;
whether it ever left the chance plateau; which code commit and GPU it ran on;
how much each forced exit costs it; and how long the unfinished sessions still
need at the speeds measured so far.

Point it at a folder of run folders, laid out as a session writes them on
Drive or as ``campaign.py --unpack`` merges them:

    RUNS/<run name>/result.json, metrics.csv, model.pt   (finished)
    RUNS/<run name>/checkpoint.pt, metrics.csv           (cut off mid-run)
    RUNS/_failures/<run name>.txt                        (crashed; retried on re-run)

Usage (from the repository root):
    python scripts/check_results.py --out-dir MERGED                  # every check
    python scripts/check_results.py --out-dir MERGED --drops          # + exit-cost tables
    python scripts/check_results.py --out-dir MERGED --drops --runs main_loop2_hop2_res_s0
    python scripts/check_results.py --out-dir MERGED --eta            # + time left per session
    python scripts/check_results.py --out-dir MERGED --csv checks     # also write CSV tables

Exit status 0 when every finished run passes its checks, 1 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS.parent))
sys.path.insert(0, str(SCRIPTS))

import campaign  # noqa: E402
from rwc.exits import default_conditions  # noqa: E402

PLATEAU_WINDOW = 100      # steps in the running mean of the training CE
PLATEAU_MARGIN = 0.1      # "left the plateau": running mean below ln(n_values) - this
DRIFT_SCOPES = ("write", "carry", "all")

# Block applications per training step (sequence length x layers x loops). On a
# T4 these tiny models are bound by kernel launches, so run time scales with
# this; used only for geometries with no finished run to time.
CALLS = {"ladder": 48 * 2 * 1, "loop2": 48 * 1 * 2, "loop4": 56 * 1 * 4, "deep": 104 * 2 * 4}


# --------------------------------------------------------------------------
# Reading one run
# --------------------------------------------------------------------------


def read_metrics(path: Path) -> List[Dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def plateau_exit_step(rows: List[Dict[str, float]], n_values: int) -> Optional[int]:
    """First step at which the 100-step mean training CE is below ln(n_values) - 0.1."""
    level = math.log(n_values) - PLATEAU_MARGIN
    ce = [r["ce"] for r in rows]
    total = 0.0
    for i, x in enumerate(ce):
        total += x
        if i >= PLATEAU_WINDOW:
            total -= ce[i - PLATEAU_WINDOW]
        if i >= PLATEAU_WINDOW - 1 and total / PLATEAU_WINDOW < level:
            return int(rows[i]["step"])
    return None


def check_finished(run_dir: Path) -> Dict[str, Any]:
    """Every check on one finished run. ``problems`` is empty when it passes."""
    r = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    cfg = r["config"]
    total = int(cfg["optim"]["total_steps"])
    n_values = int(cfg["data"]["n_values"])
    n_loops = int(cfg["model"].get("n_loops", 1))
    two_hop = cfg["data"]["task"] == "two_hop"
    problems: List[str] = []

    if r["steps"] != total:
        problems.append(f"trained {r['steps']} of {total} steps")

    escape = None
    mpath = run_dir / "metrics.csv"
    if not mpath.exists():
        problems.append("no metrics.csv")
        n_logged = 0
    else:
        rows = read_metrics(mpath)
        n_logged = len(rows)
        steps = [int(x["step"]) for x in rows]
        # A resumed run logs again the steps since its last checkpoint: repeats are fine.
        missing = sorted(set(range(1, total + 1)) - set(steps))
        if missing:
            problems.append(f"metrics.csv lacks {len(missing)} step(s), first {missing[0]}")
        bad = [x["step"] for x in rows
               if not all(math.isfinite(x[k]) for k in ("loss", "ce", "grad_norm"))]
        if bad:
            problems.append(f"non-finite loss or gradient at {len(bad)} step(s), first {int(bad[0])}")
        escape = plateau_exit_step(rows, n_values)

    expected = ({c.name for c in default_conditions(n_loops, two_hop=two_hop)}
                if n_loops > 1 else {"full"})
    distances = sorted({row["distance"] for row in r["rows"] if row["condition"] == "full"})
    got = {(row["condition"], row["distance"]) for row in r["rows"]}
    want = {(c, d) for c in expected for d in distances}
    if got != want:
        problems.append(f"evaluation: {len(want - got)} condition-distance cell(s) missing, "
                        f"{len(got - want)} unexpected")
    n_eval = r.get("n_eval_per_distance")
    short = [row for row in r["rows"] if row["n"] != n_eval]
    if short:
        problems.append(f"{len(short)} evaluation row(s) on fewer than {n_eval} sequences")
    if n_loops > 1 and sorted(r.get("drift", {})) != sorted(f"{s}@1" for s in DRIFT_SCOPES):
        problems.append("memory drift missing")
    if not (run_dir / "model.pt").exists():
        problems.append("no model.pt (cannot be re-evaluated)")

    full = {row["distance"]: row["acc"] for row in r["rows"] if row["condition"] == "full"}
    return {
        "name": r["name"], "state": "done", "geometry": r["geometry"], "task": r["task"],
        "arm": r["arm"], "seed": r["seed"], "steps": r["steps"], "resumed_at": r["resumed_at"],
        "logged_steps": n_logged, "s_per_step": r["s_per_step"], "minutes": r["secs"] / 60,
        "gpu": r.get("gpu"), "commit": (r.get("git_commit") or "?")[:8],
        "final_ce": r["final_ce"], "chance_ce": math.log(n_values), "left_plateau_at": escape,
        "full_acc_mean": r["full_acc_mean"], "full_acc": full,
        "verdict": "SOLVED" if r["solved"] else ("learned" if r["learned"] else "AT CHANCE"),
        "problems": problems,
    }


def last_logged_step(run_dir: Path) -> int:
    try:
        lines = (run_dir / "metrics.csv").read_text(encoding="utf-8").strip().splitlines()
        return int(lines[-1].split(",")[0]) if len(lines) > 1 else 0
    except (OSError, ValueError, IndexError):
        return 0


def run_state(out_dir: Path, cell: Dict[str, Any]) -> Dict[str, Any]:
    run_dir = out_dir / cell["name"]
    base = {"name": cell["name"], "geometry": cell["geometry"], "task": cell["task"],
            "arm": cell["arm"], "seed": cell["seed"], "problems": []}
    if (run_dir / "result.json").exists():
        return check_finished(run_dir)
    failure = out_dir / "_failures" / f"{cell['name']}.txt"
    step = last_logged_step(run_dir)
    if failure.exists():
        lines = [x for x in failure.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
        return {**base, "state": "FAILED", "step": step, "error": lines[-1] if lines else "?"}
    if (run_dir / "checkpoint.pt").exists() or step:
        return {**base, "state": "in progress", "step": step}
    return {**base, "state": "not started", "step": 0}


# --------------------------------------------------------------------------
# Exit costs
# --------------------------------------------------------------------------


def drop_table(run_dir: Path) -> Tuple[List[int], Dict[str, Dict[int, float]], Dict[int, float]]:
    """Accuracy at full depth minus accuracy under each exit condition, per distance."""
    r = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    acc: Dict[str, Dict[int, float]] = {}
    for row in r["rows"]:
        acc.setdefault(row["condition"], {})[row["distance"]] = row["acc"]
    full = acc.pop("full")
    ds = sorted(full)
    return ds, {c: {d: full[d] - v[d] for d in ds} for c, v in acc.items()}, full


def _cond_key(c: str) -> Tuple[int, int, str]:
    if "@" in c:
        return (0, int(c.split("@")[1]), c)
    return (1, 0, c)


def print_drops(out_dir: Path, names: List[str]) -> List[Dict[str, Any]]:
    long_rows = []
    for name in names:
        ds, drops, full = drop_table(out_dir / name)
        print(f"\n{name}\n  full-depth accuracy: " + "  ".join(f"D{d} {full[d]:.3f}" for d in ds))
        print("  drop = full - exit (positive: the exit hurts)")
        print("  " + f"{'condition':<12}" + "".join(f"{'D' + str(d):>8}" for d in ds))
        for c in sorted(drops, key=_cond_key):
            print("  " + f"{c:<12}" + "".join(f"{drops[c][d]:>+8.3f}" for d in ds))
            for d in ds:
                long_rows.append({"run": name, "condition": c, "distance": d,
                                  "full_acc": full[d], "drop": drops[c][d]})
    return long_rows


# --------------------------------------------------------------------------
# Time left
# --------------------------------------------------------------------------


def measured_minutes(states: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    per: Dict[str, List[float]] = {}
    for s in states:
        if s["state"] == "done":
            per.setdefault(s["geometry"], []).append(s["minutes"])
    return per


def minutes_per_run(per: Dict[str, List[float]], pick) -> Dict[str, float]:
    """One run's minutes per geometry: measured where possible, else scaled by CALLS
    from the measured geometry nearest in cost, corrected by how far CALLS was off
    wherever two geometries were both measured."""
    have = {g: pick(v) for g, v in per.items() if v}
    if not have:
        return {}
    ratios = [(have[g] / have[h]) / (CALLS[g] / CALLS[h]) for g in have for h in have if g != h]
    corr = statistics.median(ratios) if ratios else 1.0
    out = dict(have)
    for g in CALLS:
        if g not in out:
            h = min(have, key=lambda x: abs(math.log(CALLS[x] / CALLS[g])))
            out[g] = have[h] * CALLS[g] / CALLS[h] * (corr if CALLS[g] > CALLS[h] else 1.0)
    return out


def print_eta(out_dir: Path, sessions: int, procs: int, states: Dict[str, Dict[str, Any]]) -> None:
    per = measured_minutes(list(states.values()))
    if not per:
        print("\ntime left: no finished run to time yet")
        return
    speeds = {"fastest": minutes_per_run(per, min), "slowest": minutes_per_run(per, max)}
    print("\nminutes per run (training + evaluation): "
          + "; ".join(f"{g}: measured {len(per[g])} run(s), {min(per[g]):.0f}-{max(per[g]):.0f}"
                      if g in per else f"{g}: not measured, ~{speeds['fastest'][g]:.0f}-{speeds['slowest'][g]:.0f} scaled"
                      for g in CALLS))
    print(f"time left per session with {procs} process(es), at the fastest and slowest speeds measured:")
    for k in range(1, sessions + 1):
        share = campaign.session_cells(k, sessions)
        left = [c for c in share if states[c["name"]]["state"] != "done"]
        parts = []
        for label, mins in speeds.items():
            for skip in (False, True):
                proc_h = []
                for p in range(procs):
                    t = 0.0
                    for c in share[p::procs]:
                        s = states[c["name"]]
                        if s["state"] == "done" or (skip and c["geometry"] == "deep"):
                            continue
                        t += mins[c["geometry"]] * (1 - s.get("step", 0) / campaign.STEPS)
                    proc_h.append(t / 60)
                parts.append(f"{max(proc_h):.1f} h {label}{' without deep' if skip else ''}")
        print(f"  session {k}: {len(left)} of {len(share)} runs left; " + ", ".join(parts))
    print("  (a session's processes run side by side; its time is the slower process. "
          "Checkpoint progress counts; state is as of the files read now.)")


# --------------------------------------------------------------------------


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})
    print(f"wrote {path}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="folder of run folders (a session's Drive folder or a merge)")
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--procs", type=int, default=2, help="processes per session, for --eta")
    ap.add_argument("--drops", action="store_true", help="print exit-cost tables")
    ap.add_argument("--runs", nargs="+", default=None, help="runs for --drops (default: every run that learned)")
    ap.add_argument("--eta", action="store_true", help="estimate time left per session")
    ap.add_argument("--csv", default=None, help="prefix for CSV outputs: PREFIX_runs.csv, PREFIX_drops.csv")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    if not out_dir.is_dir():
        ap.error(f"{out_dir} is not a folder")

    states = {c["name"]: run_state(out_dir, c) for c in campaign.campaign_cells()}
    n_bad = 0
    for k in range(1, args.sessions + 1):
        share = campaign.session_cells(k, args.sessions)
        ss = [states[c["name"]] for c in share]
        counts = {st: sum(s["state"] == st for s in ss) for st in ("done", "in progress", "FAILED", "not started")}
        print(f"\nsession {k} of {args.sessions}: " + ", ".join(f"{v} {st}" for st, v in counts.items() if v)
              + f" (of {len(share)})")
        for s in ss:
            if s["state"] == "done":
                esc = s["left_plateau_at"]
                print(f"  {s['name']:<40} done  {s['verdict']:<9} acc {s['full_acc_mean']:.3f}  "
                      f"ce {s['final_ce']:.3f} (chance {s['chance_ce']:.2f}, left plateau "
                      f"{'step ' + str(esc) if esc else 'never'})  {s['minutes']:.0f} min "
                      f"{s['s_per_step']:.2f} s/step  {s['gpu']}  {s['commit']}"
                      + (f"  resumed at {s['resumed_at']}" if s["resumed_at"] else ""))
                for p in s["problems"]:
                    print(f"      PROBLEM: {p}")
                n_bad += bool(s["problems"])
            elif s["state"] == "FAILED":
                print(f"  {s['name']:<40} FAILED at step {s['step']}: {s['error']}  (retried on re-run)")
            elif s["state"] == "in progress":
                print(f"  {s['name']:<40} in progress, step {s['step']}/{campaign.STEPS}")
            else:
                print(f"  {s['name']:<40} not started")

    done = [s for s in states.values() if s["state"] == "done"]
    commits = sorted({s["commit"] for s in done})
    print(f"\n{len(done)} of {len(states)} runs finished; "
          f"{sum(s['verdict'] != 'AT CHANCE' for s in done)} learned, "
          f"{sum(s['verdict'] == 'SOLVED' for s in done)} solved, "
          f"{sum(s['verdict'] == 'AT CHANCE' for s in done)} at chance")
    if len(commits) > 1:
        print("WARNING: finished runs come from different code commits: " + ", ".join(commits))
    elif commits:
        print(f"all finished runs from commit {commits[0]}")
    print(f"{n_bad} finished run(s) with problems" if n_bad else "every finished run passes its checks")

    long_rows: List[Dict[str, Any]] = []
    if args.drops:
        names = args.runs or [s["name"] for s in done if s["verdict"] != "AT CHANCE"]
        unknown = [n for n in names if states.get(n, {}).get("state") != "done"]
        if unknown:
            ap.error("not finished runs: " + ", ".join(unknown))
        long_rows = print_drops(out_dir, names)
    if args.eta:
        print_eta(out_dir, args.sessions, args.procs, states)
    if args.csv:
        flat = [{k: v for k, v in s.items() if k != "full_acc"}
                | {f"acc_D{d}": a for d, a in sorted(s.get("full_acc", {}).items())}
                | {"problems": "; ".join(s["problems"])} for s in states.values()]
        _write_csv(Path(f"{args.csv}_runs.csv"), flat)
        _write_csv(Path(f"{args.csv}_drops.csv"), long_rows)
    return 1 if n_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
