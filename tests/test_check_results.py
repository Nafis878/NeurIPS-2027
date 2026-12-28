"""check_results.py: the per-run checks, and the Drive retry in the trainer."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_results  # noqa: E402
from rwc.exits import default_conditions  # noqa: E402
from rwc.train import CSV_COLUMNS, _retry_fs  # noqa: E402

TOTAL = 200
DISTANCES = [12, 16, 24, 32]


def _fake_run(root: Path, name="main_loop2_hop2_res_s0", *, n_loops=2, ce_after=0.5,
              escape_at=60) -> Path:
    run = root / name
    run.mkdir(parents=True)
    conds = [c.name for c in default_conditions(n_loops, two_hop=True)]
    rows = [{"condition": c, "scope": "x", "exit_loop": None, "rate": None, "distance": d,
             "acc": 0.9 if c == "full" else (0.6 if c == "write2@1" else 0.9), "nll": 0.1, "n": 256}
            for c in conds for d in DISTANCES]
    result = {
        "name": name, "preset": "main", "geometry": "loop2", "task": "hop2", "arm": "res", "seed": 0,
        "steps": TOTAL, "resumed_at": 0, "s_per_step": 0.6, "secs": 120.0, "gpu": "Tesla T4",
        "git_commit": "54d36ea5" + "0" * 32, "n_eval_per_distance": 256, "final_ce": ce_after,
        "full_acc_mean": 0.9, "learned": True, "solved": True,
        "config": {"optim": {"total_steps": TOTAL}, "data": {"n_values": 16, "task": "two_hop"},
                   "model": {"n_loops": n_loops}},
        "rows": rows, "drift": {f"{s}@1": {} for s in ("write", "carry", "all")},
    }
    (run / "result.json").write_text(json.dumps(result))
    with (run / "metrics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for s in range(1, TOTAL + 1):
            ce = math.log(16) if s < escape_at else ce_after
            w.writerow({k: 0.0 for k in CSV_COLUMNS} | {"step": s, "loss": ce, "ce": ce, "grad_norm": 1.0})
    (run / "model.pt").write_bytes(b"")
    return run


def test_a_complete_run_passes(tmp_path) -> None:
    s = check_results.check_finished(_fake_run(tmp_path))
    assert s["problems"] == []
    assert s["verdict"] == "SOLVED"
    # the 100-step mean drops below ln16 - 0.1 a few steps after the switch at step 60
    assert 60 < s["left_plateau_at"] < 160


def test_a_run_that_never_learns_never_leaves_the_plateau(tmp_path) -> None:
    s = check_results.check_finished(_fake_run(tmp_path, ce_after=math.log(16), escape_at=TOTAL + 1))
    assert s["left_plateau_at"] is None


def test_missing_evaluation_and_log_steps_are_reported(tmp_path) -> None:
    run = _fake_run(tmp_path)
    r = json.loads((run / "result.json").read_text())
    r["rows"] = [x for x in r["rows"] if not (x["condition"] == "carry@1" and x["distance"] == 32)]
    (run / "result.json").write_text(json.dumps(r))
    lines = (run / "metrics.csv").read_text().splitlines()
    (run / "metrics.csv").write_text("\n".join(lines[:50] + lines[60:]) + "\n")
    (run / "model.pt").unlink()
    problems = " | ".join(check_results.check_finished(run)["problems"])
    assert "1 condition-distance cell(s) missing" in problems
    assert "lacks 10 step(s), first 50" in problems
    assert "no model.pt" in problems


def test_repeated_steps_from_a_resume_are_fine(tmp_path) -> None:
    run = _fake_run(tmp_path)
    lines = (run / "metrics.csv").read_text().splitlines()
    (run / "metrics.csv").write_text("\n".join(lines[:101] + lines[91:]) + "\n")  # steps 91-100 twice
    assert check_results.check_finished(run)["problems"] == []


def test_non_finite_loss_is_reported(tmp_path) -> None:
    run = _fake_run(tmp_path)
    text = (run / "metrics.csv").read_text().splitlines()
    head, rows = text[0], text[1:]
    cols = head.split(",")
    bad = rows[120].split(",")
    bad[cols.index("loss")] = "nan"
    rows[120] = ",".join(bad)
    (run / "metrics.csv").write_text("\n".join([head] + rows) + "\n")
    assert any("non-finite" in p for p in check_results.check_finished(run)["problems"])


def test_drop_is_full_minus_exit(tmp_path) -> None:
    ds, drops, full = check_results.drop_table(_fake_run(tmp_path))
    assert ds == DISTANCES
    assert all(abs(drops["write2@1"][d] - 0.3) < 1e-12 for d in ds)
    assert all(abs(drops["all@1"][d]) < 1e-12 for d in ds)


def test_states_of_unfinished_runs(tmp_path) -> None:
    import campaign
    cells = {c["name"]: c for c in campaign.campaign_cells()}
    (tmp_path / "_failures").mkdir()
    (tmp_path / "_failures" / "main_loop2_hop2_res_s2.txt").write_text("Traceback\nFileNotFoundError: x\n")
    half = tmp_path / "main_loop2_hop2_plain_s0"
    half.mkdir()
    (half / "metrics.csv").write_text("step,loss\n1,2.7\n2,2.7\n1500,2.6\n")
    assert check_results.run_state(tmp_path, cells["main_loop2_hop2_res_s2"])["state"] == "FAILED"
    st = check_results.run_state(tmp_path, cells["main_loop2_hop2_plain_s0"])
    assert (st["state"], st["step"]) == ("in progress", 1500)
    assert check_results.run_state(tmp_path, cells["main_loop2_hop2_plain_s1"])["state"] == "not started"


def test_cli_exit_status(tmp_path) -> None:
    _fake_run(tmp_path)
    assert check_results.main(["--out-dir", str(tmp_path), "--drops", "--eta"]) == 0
    (tmp_path / "main_loop2_hop2_res_s0" / "model.pt").unlink()
    assert check_results.main(["--out-dir", str(tmp_path)]) == 1


def test_retry_fs_survives_a_brief_missing_folder() -> None:
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise FileNotFoundError("Drive has not shown the folder yet")
        return "ok"

    assert _retry_fs(flaky, retries=5, base_s=0) == "ok"
    assert len(calls) == 3


def test_retry_fs_gives_up_on_a_real_missing_folder() -> None:
    def gone():
        raise FileNotFoundError("really gone")

    with pytest.raises(FileNotFoundError):
        _retry_fs(gone, retries=3, base_s=0)


def test_metrics_log_recreates_a_vanished_run_folder(tmp_path) -> None:
    """The campaign_v1 crash: the run folder is not there at the first append."""
    from types import SimpleNamespace
    from rwc.train import Trainer

    fake = SimpleNamespace(run_dir=tmp_path / "gone" / "run")
    m = SimpleNamespace(**{k: 0.0 for k in CSV_COLUMNS})
    Trainer._log_csv(fake, m)
    Trainer._log_csv(fake, m)
    rows = list(csv.DictReader((fake.run_dir / "metrics.csv").open()))
    assert len(rows) == 2
