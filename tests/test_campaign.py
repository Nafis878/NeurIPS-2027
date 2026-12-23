"""The multi-session campaign: the split, the zips, the lock, failures."""

from __future__ import annotations

import json
import socket
import sys
import time
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import campaign  # noqa: E402


def _key(c):
    return (c["geometry"], c["task"], c["arm"], c["seed"])


def test_campaign_lists_each_run_once() -> None:
    cells = campaign.campaign_cells()
    assert len(cells) == 36
    assert len({c["name"] for c in cells}) == len(cells)
    assert len({_key(c) for c in cells}) == len(cells)  # no config trained twice
    assert all(c["over"]["optim.total_steps"] == campaign.STEPS for c in cells)
    head = cells[: campaign.PILOT_BLOCK]
    assert {(c["arm"], c["seed"]) for c in head} == {(a, s) for a in ("res", "plain") for s in (0, 1, 2)}
    assert all((c["geometry"], c["task"]) == ("loop2", "hop2") for c in head)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8])
def test_shares_partition_the_campaign(n) -> None:
    cells = campaign.campaign_cells()
    rank = {c["name"]: i for i, c in enumerate(cells)}
    shares = campaign.assignment(n)
    names = [c["name"] for share in shares for c in share]
    assert sorted(names) == sorted(c["name"] for c in cells)
    for k, share in enumerate(shares, 1):
        assert [rank[c["name"]] for c in share] == sorted(rank[c["name"]] for c in share)
        assert [c["name"] for c in campaign.session_cells(k, n)] == [c["name"] for c in share]
    if n <= campaign.PILOT_BLOCK:
        pilot = {c["name"] for c in cells[: campaign.PILOT_BLOCK]}
        assert all(any(c["name"] in pilot for c in share) for share in shares)
    loads = [sum(campaign._cost(c) for c in share) for share in shares]
    if n <= 6:
        assert max(loads) / min(loads) < 1.15


def test_session_number_is_checked() -> None:
    with pytest.raises(SystemExit):
        campaign.session_cells(0, 4)
    with pytest.raises(SystemExit):
        campaign.session_cells(5, 4)


def _fake_run(root: Path, name: str, finished: bool = True) -> None:
    d = root / name
    d.mkdir(parents=True)
    (d / "metrics.csv").write_text("step\n", encoding="utf-8")
    (d / "checkpoint.pt").write_bytes(b"x" * 10)
    if finished:
        (d / "result.json").write_text(json.dumps({"name": name}), encoding="utf-8")
        (d / "model.pt").write_bytes(b"w")


def test_pack_and_unpack_round_trip(tmp_path) -> None:
    runs = tmp_path / "runs"
    mine = campaign.session_cells(2, 4)
    _fake_run(runs, mine[0]["name"])
    _fake_run(runs, mine[1]["name"], finished=False)
    _fake_run(runs, campaign.session_cells(1, 4)[0]["name"])  # another session's run
    z = tmp_path / "s2.zip"
    campaign.pack(2, 4, runs, z)
    with zipfile.ZipFile(z) as zf:
        names = set(zf.namelist())
    assert names == {f"{mine[0]['name']}/{f}" for f in ("result.json", "metrics.csv", "model.pt")}
    merged = tmp_path / "merged"
    campaign.unpack([z], merged)
    assert (merged / mine[0]["name"] / "result.json").exists()
    assert not (merged / mine[0]["name"] / "checkpoint.pt").exists()


def test_unpack_refuses_paths_outside_and_unknown_files(tmp_path) -> None:
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../escape/result.json", "{}")
        zf.writestr("run_a/notes.sh", "rm -rf /")
        zf.writestr("run_a/result.json", "{}")
    out = tmp_path / "merged"
    campaign.unpack([z], out)
    assert not (tmp_path / "escape").exists()
    assert not (out / "run_a" / "notes.sh").exists()
    assert (out / "run_a" / "result.json").exists()


def test_session_lock(tmp_path) -> None:
    path = campaign.acquire_lock(tmp_path, 1, 4, force=False)
    assert json.loads(path.read_text())["host"] == socket.gethostname()
    campaign.acquire_lock(tmp_path, 1, 4, force=False)  # same host: a restart, allowed
    path.write_text(json.dumps({"host": "another-runtime", "heartbeat": time.time()}))
    with pytest.raises(SystemExit):
        campaign.acquire_lock(tmp_path, 1, 4, force=False)
    campaign.acquire_lock(tmp_path, 1, 4, force=True)
    path.write_text(json.dumps({"host": "another-runtime",
                                "heartbeat": time.time() - campaign.LOCK_STALE_S - 1}))
    campaign.acquire_lock(tmp_path, 1, 4, force=False)  # stale: that runtime is gone
    campaign.acquire_lock(tmp_path, 2, 4, force=False)  # other sessions are independent


def test_a_failing_run_is_recorded_and_the_rest_continue(tmp_path, monkeypatch) -> None:
    cells = campaign.session_cells(1, 4)[:3]
    ran = []

    def fake_run_cell(cell, out_dir, **kw):
        ran.append(cell["name"])
        if len(ran) == 2:
            raise RuntimeError("boom")
        return {"solved": True, "learned": True, "full_acc_mean": 1.0, "secs": 1.0, "s_per_step": 0.1}

    monkeypatch.setattr(campaign.loop_study, "run_cell", fake_run_cell)
    failed = campaign.worker(cells, tmp_path, n_eval=8, smoke=True, tag="t", threads=1)
    assert failed == 1 and len(ran) == 3
    assert "RuntimeError: boom" in (tmp_path / "_failures" / f"{cells[1]['name']}.txt").read_text()
