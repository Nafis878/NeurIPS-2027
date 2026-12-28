# Reproducing every result, and running new experiments

This is the working guide for everyone on the project. Each result we have, the
command that rebuilds it, and the rules for adding experiments without breaking
the ones already running.

Everything runs from the repository root. Python 3.10+, PyTorch 2.1+
(`pip install -r requirements.txt`; on Colab only `pip install pyyaml scipy pytest`
is needed). Check the install first:

```bash
python -m pytest -q            # 223 tests, about 30 s on a CPU
```

## 1. Where every result comes from

| Result | Where it lives | Rebuild it with |
|---|---|---|
| CPU checks (identity path `res`, seed 0, 1500 steps): loop2/recall2 solved but uninformative, loop2/recall16 and loop4/recall2 at chance, loop2/hop2 shows the depth-mismatch effect | `evidence/cpu_checks/` (results, logs, weights) | Train: `python scripts/loop_study.py --preset calib --geometries loop2 --task hop2 --arms res --seeds 0 --steps 1500 --device cpu --out-dir runs/cpu` (swap `--task`/`--geometries` for the others; the evidence folders drop the `calib_` prefix). Tables: `python scripts/loop_study.py --out-dir evidence/cpu_checks --summary`. Re-score saved weights: add `--reeval`. |
| Campaign v1: 36 runs, 3000 steps, on 4 Colab T4 sessions | each session's Drive: `MyDrive/NeurIPS-2027/runs/campaign_v1/` | Open `notebooks/campaign/session_K_of_4.ipynb` in Colab and Run all (one session number per Colab runtime). It clones the frozen branch `campaign-v1`. See section 2. |
| Which runs of each session are done, half-done, failed or not started; whether each finished run is complete (every step logged and finite, every exit condition scored at every distance, 256 sequences each, weights saved); code commit and GPU per run; when each run left the chance plateau | computed from the run folders | `python scripts/check_results.py --out-dir RUNS` |
| Exit-cost tables (accuracy at full depth minus accuracy under each forced or random exit, per distance), e.g. `res` s0's +0.23 at distance 12 under `write2@1` | from each `result.json` | `python scripts/check_results.py --out-dir RUNS --drops` (every run that learned) or `--drops --runs NAME ...` |
| Time left per session, at the fastest and slowest speeds measured so far | from run times in `result.json` | `python scripts/check_results.py --out-dir RUNS --eta` |
| Study verdicts per geometry (GO / GO (mismatch) / UNINFORMATIVE / no effect / undecided; PROVISIONAL when no seed is solved) and `summary.txt`, `summary_long.csv` | the merged folder | `python scripts/campaign.py --summary --out-dir MERGED` (or the merge notebook) |
| Any table as CSV | | add `--csv PREFIX` to `check_results.py`: writes `PREFIX_runs.csv` and `PREFIX_drops.csv` |

`RUNS` is any folder of run folders: one session's Drive folder (mounted in
Colab), or the folder `campaign.py --unpack` merges into.

Numbers depend on the GPU only through floating-point order; the same seed on the
same code gives the same run to within that noise. Each `result.json` records
the commit (`git_commit`), the GPU, and from now on the PyTorch and Python
versions.

## 2. Running and merging the campaign

1. One Colab runtime per session number (1 to 4). Different Google accounts are
   fine. Each notebook mounts that account's Drive, clones `campaign-v1`, runs the
   tests, trains its share with two processes on the T4, and zips its finished
   runs into `MyDrive/NeurIPS-2027/exports/campaign_v1_session_K_of_4.zip`.
2. Disconnected? Run the same notebook again. Finished runs are skipped,
   half-done runs resume from their last checkpoint (every 100 steps), and crashed
   runs (listed in `_failures/`) are retried.
3. Check a session at any time, in a Colab cell after the mount cell:
   `!python scripts/check_results.py --out-dir "{OUT}"`.
4. Merge: put every session's zip in one account's `exports/` folder and run
   `notebooks/campaign/merge_results.ipynb`. Use the zips the notebooks write
   (they hold `result.json`, `metrics.csv` and `model.pt` per run). Drive's own
   "Download folder" flattens the folders and renames files, and a zip of CSV
   tables only cannot be merged.
5. Then `check_results.py --out-dir MERGED --drops --eta` and
   `campaign.py --summary --out-dir MERGED`.

What a run folder holds: `result.json` (everything evaluated, plus the config),
`metrics.csv` (one row per training step), `model.pt` (final weights; needed to
re-score with new exit conditions), and while running `checkpoint.pt` and
`heartbeat`.

## 3. The code, file by file

| File | What it does |
|---|---|
| `rwc/config.py` | Every setting, with validation. Looping (`model.n_loops`), the retention gate's source (`model.memory_gate_source`), beyond-reach two-hop (`data.hops_beyond_reach`), random-exit training (`optim.train_exit_rate`). |
| `rwc/model/maglev.py` | The model: sliding-window decoder that carries one memory vector token to token. `_forward_decoder_looped` ties the block's weights over loops and applies per-token exit depths (copy-on-exit). |
| `rwc/exits.py` | Exit conditions (`scope@k` forced, `scope~r` random), the token scopes (pre, write, write1, write2, carry, read, all), evaluation per distance, memory drift. |
| `rwc/data/synthetic.py` | Recall and two-hop tasks; probe batches with the fact positions. |
| `rwc/train.py` | Training through the recurrence (BPTT), checkpoints, `metrics.csv`, resume, Ctrl-C handling, Drive-safe writes. |
| `scripts/loop_study.py` | Geometries, tasks, arms, presets; `run_cell` (train, evaluate, write `result.json`); `--summary` and the verdict rules. |
| `scripts/campaign.py` | The 36-run campaign, its split into sessions, the session lock, multi-process sessions, pack/unpack, status. |
| `scripts/check_results.py` | The checks of section 1. |
| `scripts/make_notebooks.py` | Writes every notebook in `notebooks/`. Edit this, never the `.ipynb` files. |
| `tests/` | `test_loops.py` (model, exits, config), `test_campaign.py` (split, lock, zips, interrupts), `test_check_results.py` (the checks, the Drive retry), and A-'s original tests. |

## 4. Adding an experiment

**Never change a campaign that is running.** Every session of a campaign must
train on the same code, or its runs cannot be pooled. `campaign-v1` is frozen:
do not push to that branch. New work goes on `main` (or a feature branch), and
new runs go into a new campaign.

- **A new arm** (a new training or memory rule): add it to `ARMS` in
  `scripts/loop_study.py` as a set of config overrides. If it needs a new
  setting, add the field to `rwc/config.py` with validation, and a test in
  `tests/test_loops.py` that the default leaves old behaviour unchanged.
- **A new geometry**: add it in `_geometry`/`GEOMETRIES`. Probe distances must
  exceed the local reach `n_loops * layers * (window - 1)`; the config refuses
  any that do not. Add its cost to `S_PER_STEP` and to `CALLS` in
  `check_results.py`.
- **A new exit scope**: `SCOPES`/`HOP_SCOPES` and `scope_mask` in `rwc/exits.py`,
  with a test of which tokens it selects.
- **A new campaign** (e.g. more seeds, more steps):
  1. In `scripts/campaign.py` set `CAMPAIGN = "campaign_v2"` and edit
     `campaign_cells()`.
  2. In `scripts/make_notebooks.py` set `TAG = "campaign-v2"` and replace
     `campaign_v1` with `campaign_v2` in the Drive paths and zip names (so the
     new runs never land in the old folder); run `python scripts/make_notebooks.py`.
  3. `python -m pytest -q` and a smoke run:
     `python scripts/campaign.py --session 1 --sessions 4 --out-dir /tmp/smoke --smoke --procs 2 --limit 4`.
  4. Commit, then push a branch named `campaign-v2` from that commit and do not
     move it again. Only then start the sessions.
- **Re-scoring old runs** with a new exit condition needs no training:
  `python scripts/loop_study.py --out-dir MERGED --reeval` uses the saved
  `model.pt`.

Before any push: tests pass, the smoke run passes, and `README.md` says what
changed if a result's meaning changed.

## 5. Known issues in campaign v1

- **Drive crash at a run's first log write.** Two runs of session 1 failed with
  `FileNotFoundError: .../metrics.csv` when two processes started new runs at
  the same moment. Fixed on `main` (writes retry for up to ~16 s, and recreate
  the folder). `campaign-v1` keeps the old code so the campaign stays on one
  commit. Re-running the session retries the two runs, and a second crash is
  unlikely.
- **Many seeds stay at chance.** In 3000 steps some seeds never leave the
  loss plateau at ln 16 (`res` s3, `plain` s4, deep `res_loop1` s2 among the
  first ten). `check_results.py` reports this per run ("left plateau never").
  They are finished runs, but say nothing about exits.
- **Colab speed varies by a factor of 2** between runtimes (0.6 vs 1.2 s per
  step on loop2 with two processes). A deep run takes about 4 h on a fast runtime and
  about 8 h on a slow one, near Colab's 12 h cap.
