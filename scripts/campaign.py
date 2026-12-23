"""The whole study as one campaign, split across several Colab T4 sessions.

Every training run of the study is listed once and dealt to N fixed shares with
near-equal estimated work. The sessions never overlap, and each runs its share in
priority order, so the most important runs finish first everywhere. They need not share a Google
account: each saves to its own Drive, and the per-session zips merge into one
folder for the summary.

A session is resumable: a finished run is cached by its result.json, and a run
cut off mid-training resumes from its last checkpoint (every 100 steps). After a
disconnect, run the same session notebook again.

Inside a session, --procs 2 runs two training processes side by side. These
models are tiny, so one process leaves most of a T4 idle.

Usage (from the repository root):
    python scripts/campaign.py --plan --sessions 4
    python scripts/campaign.py --session 1 --sessions 4 --out-dir DRIVE/runs/campaign_v1
    python scripts/campaign.py --status --sessions 4 --out-dir DRIVE/runs/campaign_v1
    python scripts/campaign.py --pack --session 1 --sessions 4 --out-dir RUNS --zip OUT.zip
    python scripts/campaign.py --unpack A.zip B.zip --out-dir MERGED
    python scripts/campaign.py --summary --out-dir MERGED
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS.parent))
sys.path.insert(0, str(SCRIPTS))

import loop_study  # noqa: E402

CAMPAIGN = "campaign_v1"
CAMPAIGN_STEPS = 3000   # every run; the 1500-step CPU check left two-hop unsolved at D24, D32
STEPS = CAMPAIGN_STEPS
LOCK_STALE_S = 300      # a session lock whose heartbeat is older than this is dead
PROGRESS_EVERY_S = 120
INTERRUPTED = -1        # worker() return value when a run was stopped by a signal
PILOT_BLOCK = 6         # campaign_cells()[:6]: loop2/hop2 res and plain, seeds 0-2


def campaign_cells() -> List[Dict[str, Any]]:
    """Every run of the study, most important first.

    1. loop2/hop2, res and plain, seeds 0-2: the pilot question (does a
       mismatched exit hurt, on a solved model, across seeds?).
    2. loop2/hop2, res_loop1 and res_rand, seeds 0-2: the two fixes.
    3. Calibration of the other geometry/task combinations (res, seed 0).
    4. The rest of the main grid: res_loop1_rand seeds 0-2, all five arms
       seeds 3-4.
    5. deep/hop2 (two layers x 4 loops), res and res_loop1, seeds 0-2: the
       costliest runs, last.
    """
    c = loop_study.cells
    main5 = ["plain", "res", "res_loop1", "res_rand", "res_loop1_rand"]
    out: List[Dict[str, Any]] = []
    out += c("main", ["res", "plain"], [0, 1, 2], ["loop2"], "hop2")
    out += c("main", ["res_loop1", "res_rand"], [0, 1, 2], ["loop2"], "hop2")
    for geom, task in [("ladder", "hop2"), ("loop4", "hop2"), ("loop2", "recall16"),
                       ("loop4", "recall2"), ("ladder", "recall2")]:
        out += c("calib", ["res"], [0], [geom], task)
    out += c("main", ["res_loop1_rand"], [0, 1, 2], ["loop2"], "hop2")
    out += c("main", main5, [3, 4], ["loop2"], "hop2")
    out += c("deep", ["res", "res_loop1"], [0, 1, 2], None, "hop2")
    for cell in out:
        cell["over"]["optim.total_steps"] = STEPS
    names = [cell["name"] for cell in out]
    if len(set(names)) != len(names):
        raise RuntimeError("campaign has duplicate run names")
    return out


def _cost(cell: Dict[str, Any]) -> float:
    return STEPS * loop_study.S_PER_STEP[cell["geometry"]]


def assignment(sessions: int) -> List[List[Dict[str, Any]]]:
    """Split the campaign into ``sessions`` fixed shares.

    Assignment and execution order are separate. The first PILOT_BLOCK runs
    (the pilot question) are dealt first, one per session in turn. The rest
    are ASSIGNED longest first (ties in priority order), each to the session
    with the least
    estimated work so far, which evens the loads even though a deep run costs
    several times a loop2 run. Each session then RUNS its share in priority
    order, so every session starts on the most important runs it holds.
    Deterministic in ``sessions``: every session computes the same split.
    """
    if sessions < 1:
        raise SystemExit("--sessions must be >= 1")
    cells = campaign_cells()
    # The pilot block goes first, in priority order, so it is spread over as
    # many sessions as possible; the rest is dealt longest first for balance.
    head = list(range(min(PILOT_BLOCK, len(cells))))
    order = head + sorted(range(len(head), len(cells)), key=lambda i: (-_cost(cells[i]), i))
    shares: List[List[int]] = [[] for _ in range(sessions)]
    load = [0.0] * sessions
    for i in order:
        k = min(range(sessions), key=lambda j: (load[j], j))
        shares[k].append(i)
        load[k] += _cost(cells[i])
    return [[cells[i] for i in sorted(share)] for share in shares]


def session_cells(session: int, sessions: int) -> List[Dict[str, Any]]:
    if sessions < 1 or not 1 <= session <= sessions:
        raise SystemExit(f"--session must be in 1..{sessions}, got {session}")
    return assignment(sessions)[session - 1]


def _done(out_dir: Path, cell: Dict[str, Any]) -> bool:
    return (out_dir / cell["name"] / "result.json").exists()


def _est_hours(cells: List[Dict[str, Any]]) -> float:
    return sum(_cost(c) for c in cells) / 3600


# --------------------------------------------------------------------------
# Session lock: refuses a second runtime started with the same session number
# on the same Drive, which would train the same runs twice and clobber their
# checkpoints. Different Google accounts never see each other's lock.
# --------------------------------------------------------------------------


def _lock_path(out_dir: Path, session: int, sessions: int) -> Path:
    return out_dir / "_sessions" / f"session_{session}_of_{sessions}.json"


def acquire_lock(out_dir: Path, session: int, sessions: int, *, force: bool) -> Path:
    path = _lock_path(out_dir, session, sessions)
    path.parent.mkdir(parents=True, exist_ok=True)
    me = socket.gethostname()
    if path.exists() and not force:
        try:
            held = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            held = {}
        age = time.time() - float(held.get("heartbeat", 0))
        if held.get("host") not in (None, me) and age < LOCK_STALE_S:
            raise SystemExit(
                f"session {session} of {sessions} looks like it is already running on another "
                f"runtime ({held.get('host')}, heartbeat {age:.0f} s ago). Running it twice would "
                f"train the same runs into the same folders. If that runtime is gone, wait "
                f"{LOCK_STALE_S // 60} minutes or pass --force."
            )
    _write_lock(path, me, started=time.time())
    return path


def _write_lock(path: Path, host: str, *, started: float) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"host": host, "pid": os.getpid(), "started": started,
                               "heartbeat": time.time()}), encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------
# Running a session
# --------------------------------------------------------------------------


def _progress(out_dir: Path, cell: Dict[str, Any]) -> str:
    f = out_dir / cell["name"] / "metrics.csv"
    try:
        lines = f.read_text(encoding="utf-8").strip().splitlines()
    except OSError:
        return "starting"
    if len(lines) < 3:
        return "starting"
    last, prev = lines[-1].split(","), lines[max(1, len(lines) - 51)].split(",")
    step, t = int(last[0]), float(last[6])
    rate = (t - float(prev[6])) / max(1, step - int(prev[0]))
    eta = (STEPS - step) * rate / 60
    return f"step {step}/{STEPS}, loss {float(last[2]):.3f}, {rate:.2f} s/step, ~{eta:.0f} min left"


def worker(cells: List[Dict[str, Any]], out_dir: Path, *, n_eval: int, smoke: bool,
           tag: str, threads: Optional[int]) -> int:
    """Run cells one after another in this process. Returns the number that failed."""
    import torch

    if threads:
        torch.set_num_threads(threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    current: Dict[str, Any] = {}
    stop = threading.Event()

    def report() -> None:
        while not stop.wait(PROGRESS_EVERY_S):
            if current:
                print(f"[{tag}] {current['name']}: {_progress(out_dir, current)}", flush=True)

    threading.Thread(target=report, daemon=True).start()
    failed = 0
    for i, cell in enumerate(cells, 1):
        if _done(out_dir, cell):
            print(f"[{tag}] {i}/{len(cells)} {cell['name']}: already done", flush=True)
            continue
        print(f"[{tag}] {i}/{len(cells)} {cell['name']}: training on {device}", flush=True)
        current.clear()
        current.update(cell)
        try:
            r = loop_study.run_cell(cell, out_dir, n_eval=n_eval, smoke=smoke, steps=None,
                                    device=device)
            state = "SOLVED" if r["solved"] else ("learned" if r["learned"] else "at chance")
            print(f"[{tag}] {i}/{len(cells)} {cell['name']}: full-depth acc "
                  f"{r['full_acc_mean']:.3f} {state} [{r['secs'] / 60:.1f} min, "
                  f"{r['s_per_step']:.2f} s/step]", flush=True)
        except loop_study.InterruptedRun as e:
            print(f"[{tag}] stopped: {e}", flush=True)
            stop.set()
            return INTERRUPTED
        except Exception:
            failed += 1
            err = traceback.format_exc()
            print(f"[{tag}] {cell['name']} FAILED:\n{err}", flush=True)
            fdir = out_dir / "_failures"
            fdir.mkdir(parents=True, exist_ok=True)
            (fdir / f"{cell['name']}.txt").write_text(err, encoding="utf-8")
        current.clear()
    stop.set()
    return failed


def _pump(children, offsets: Dict[str, int]) -> None:
    """Copy new lines from each child's log to this process's stdout."""
    for _, log, _ in children:
        try:
            with open(log, encoding="utf-8", errors="replace") as fh:
                fh.seek(offsets[str(log)])
                chunk = fh.read()
                offsets[str(log)] = fh.tell()
            if chunk:
                print(chunk, end="", flush=True)
        except OSError:
            pass


def run_session(session: int, sessions: int, out_dir: Path, *, procs: int, n_eval: int,
                smoke: bool, limit: Optional[int], force: bool) -> int:
    cells = session_cells(session, sessions)
    if limit is not None:
        cells = cells[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(out_dir, session, sessions, force=force)
    started = time.time()
    host = socket.gethostname()
    todo = [c for c in cells if not _done(out_dir, c)]
    print(f"{CAMPAIGN}: session {session} of {sessions}, {len(cells)} runs "
          f"({len(cells) - len(todo)} already done), {procs} process(es), results in {out_dir}",
          flush=True)
    if not todo:
        print("nothing left to do in this session", flush=True)
        return 0

    if procs == 1:
        stop = threading.Event()

        def beat() -> None:
            while not stop.wait(60):
                _write_lock(lock, host, started=started)

        threading.Thread(target=beat, daemon=True).start()
        failed = worker(cells, out_dir, n_eval=n_eval, smoke=smoke, tag=f"s{session}", threads=None)
        stop.set()
        if failed == INTERRUPTED:
            print("\nstopped; run the same session again to resume", flush=True)
            return 130
    else:
        logs = out_dir / "_logs"
        logs.mkdir(parents=True, exist_ok=True)
        children = []
        for j in range(procs):
            log = logs / f"session_{session}_of_{sessions}_proc_{j}.log"
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
                   "--session", str(session), "--sessions", str(sessions),
                   "--proc", str(j), "--procs", str(procs), "--out-dir", str(out_dir),
                   "--eval-n", str(n_eval)]
            if smoke:
                cmd.append("--smoke")
            if STEPS != CAMPAIGN_STEPS:
                cmd += ["--test-steps", str(STEPS)]
            if limit is not None:
                cmd += ["--limit", str(limit)]
            fh = open(log, "a", encoding="utf-8")
            children.append((subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                              cwd=str(SCRIPTS.parent)), log, fh))
        offsets = {str(log): log.stat().st_size if log.exists() else 0 for _, log, _ in children}
        last_beat = 0.0
        interrupted = False
        while not interrupted:
            try:
                _pump(children, offsets)
                if time.time() - last_beat > 60:
                    _write_lock(lock, host, started=started)
                    last_beat = time.time()
                if all(p.poll() is not None for p, _, _ in children):
                    _pump(children, offsets)
                    break
                time.sleep(5)
            except KeyboardInterrupt:
                interrupted = True
        if interrupted:
            # Colab's stop button: ask each process to stop; each saves a
            # checkpoint at its next step and writes no result for that run.
            print("\nstopping: each process saves a checkpoint at its next step...", flush=True)
            for p, _, _ in children:
                if p.poll() is None:
                    p.send_signal(signal.SIGINT)
            for p, _, _ in children:
                try:
                    p.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    p.kill()
            _pump(children, offsets)
        for _, _, fh in children:
            fh.close()
        codes = [p.returncode for p, _, _ in children]
        if interrupted or any(c == 130 for c in codes):
            print("\na process was stopped; run the same session again to resume", flush=True)
            return 130
        failed = sum(1 for c in codes if c != 0)

    done = sum(_done(out_dir, c) for c in cells)
    print(f"\nsession {session} of {sessions}: {done}/{len(cells)} runs done"
          + (f", {failed} process(es) or run(s) failed: see {out_dir / '_failures'}" if failed else ""),
          flush=True)
    return 1 if failed else 0


# --------------------------------------------------------------------------
# Plan, status, pack, unpack, summary
# --------------------------------------------------------------------------


def plan(sessions: int, only: Optional[int] = None) -> None:
    allc = campaign_cells()
    print(f"{CAMPAIGN}: {len(allc)} runs of {STEPS} steps, split over {sessions} session(s)")
    print(f"~{_est_hours(allc):.1f} h of training in total at the step costs measured on 2 idle "
          "CPU cores; the T4 rate is printed as runs finish\n")
    for k in range(1, sessions + 1):
        if only is not None and k != only:
            continue
        mine = session_cells(k, sessions)
        print(f"session {k}: {len(mine)} runs, ~{_est_hours(mine):.1f} h")
        for c in mine:
            print(f"    {c['name']}")


def status(sessions: int, out_dir: Path) -> None:
    shares = assignment(sessions)
    print(f"{CAMPAIGN} in {out_dir}")
    for k in range(1, sessions + 1):
        mine = shares[k - 1]
        done = [c for c in mine if _done(out_dir, c)]
        lock = _lock_path(out_dir, k, sessions)
        beat = ""
        if lock.exists():
            try:
                age = time.time() - float(json.loads(lock.read_text(encoding="utf-8"))["heartbeat"])
                beat = f", last heartbeat {age / 60:.0f} min ago"
            except (OSError, ValueError, KeyError):
                pass
        print(f"session {k}: {len(done)}/{len(mine)} done{beat}")
        for c in mine:
            if _done(out_dir, c):
                r = json.loads((out_dir / c["name"] / "result.json").read_text(encoding="utf-8"))
                state = "SOLVED" if r["solved"] else ("learned" if r["learned"] else "at chance")
                print(f"    done     {c['name']:<36} acc {r['full_acc_mean']:.3f} {state}")
            elif (out_dir / c["name"] / "metrics.csv").exists():
                print(f"    partial  {c['name']:<36} {_progress(out_dir, c)}")
            else:
                print(f"    pending  {c['name']}")
    commits: Dict[str, int] = {}
    for f in out_dir.glob("*/result.json"):
        try:
            c = json.loads(f.read_text(encoding="utf-8")).get("git_commit") or "unknown"
        except (OSError, ValueError):
            continue
        commits[c] = commits.get(c, 0) + 1
    if len(commits) > 1:
        print("\nWARNING: finished runs come from different code commits: "
              + ", ".join(f"{c[:8]} ({n} runs)" for c, n in sorted(commits.items(), key=lambda kv: -kv[1]))
              + ". Every session should check out the same CODE_VERSION.")
    elif commits:
        print(f"\nall finished runs from commit {next(iter(commits))[:8]}")
    fails = sorted((out_dir / "_failures").glob("*.txt")) if (out_dir / "_failures").exists() else []
    if fails:
        print(f"\n{len(fails)} failed run(s): " + ", ".join(f.stem for f in fails))


def pack(session: int, sessions: int, out_dir: Path, zip_path: Path) -> None:
    """Zip this session's finished runs (results, training logs, weights)."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for c in session_cells(session, sessions):
            run = out_dir / c["name"]
            if not (run / "result.json").exists():
                continue
            for name in ("result.json", "metrics.csv", "model.pt"):
                if (run / name).exists():
                    zf.write(run / name, f"{c['name']}/{name}")
            n += 1
    print(f"packed {n} finished run(s) of session {session} into {zip_path}")


def unpack(zips: List[Path], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir.resolve()
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                dest = (out_dir / info.filename).resolve()
                if root not in dest.parents or info.filename.endswith("/"):
                    continue  # nothing outside the target folder, no bare directories
                if not dest.name in ("result.json", "metrics.csv", "model.pt"):
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(info))
        print(f"unpacked {z}")
    print(f"{len(list(out_dir.glob('*/result.json')))} finished run(s) in {out_dir}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", type=int, default=1, help="how many sessions share the campaign")
    ap.add_argument("--session", type=int, default=None, help="this session's number, 1..sessions")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--procs", type=int, default=1, help="training processes in this session")
    ap.add_argument("--eval-n", type=int, default=256)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--pack", action="store_true")
    ap.add_argument("--zip", default=None)
    ap.add_argument("--unpack", nargs="+", default=None)
    ap.add_argument("--force", action="store_true", help="ignore another runtime's session lock")
    ap.add_argument("--smoke", action="store_true", help="tiny models, 12 steps: checks the plumbing")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N runs of the session")
    ap.add_argument("--test-steps", type=int, default=None, help=argparse.SUPPRESS)  # plumbing tests only
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--proc", type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.test_steps is not None:
        global STEPS
        STEPS = args.test_steps

    if args.plan:
        plan(args.sessions, args.session)
        return 0
    if args.out_dir is None:
        ap.error("--out-dir is required")
    out_dir = Path(args.out_dir)
    if args.smoke:
        args.eval_n = min(args.eval_n, 16)
    if args.status:
        status(args.sessions, out_dir)
        return 0
    if args.summary:
        return loop_study.summarise(out_dir)
    if args.unpack:
        unpack([Path(z) for z in args.unpack], out_dir)
        return 0
    if args.session is None:
        ap.error("--session is required")
    if args.pack:
        pack(args.session, args.sessions, out_dir,
             Path(args.zip or out_dir / f"{CAMPAIGN}_session_{args.session}_of_{args.sessions}.zip"))
        return 0
    if args.worker:
        cells = session_cells(args.session, args.sessions)
        if args.limit is not None:
            cells = cells[: args.limit]
        cells = cells[args.proc :: args.procs]
        failed = worker(cells, out_dir, n_eval=args.eval_n, smoke=args.smoke,
                        tag=f"s{args.session}p{args.proc}", threads=1)
        if failed == INTERRUPTED:
            return 130
        return 1 if failed else 0
    if args.procs < 1:
        ap.error("--procs must be >= 1")
    return run_session(args.session, args.sessions, out_dir, procs=args.procs, n_eval=args.eval_n,
                       smoke=args.smoke, limit=args.limit, force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
