"""Write the Colab notebooks in notebooks/ (they are generated: edit this file, not them).

    python scripts/make_notebooks.py               # 4 campaign sessions
    python scripts/make_notebooks.py --sessions 6  # any other number

Writes notebooks/01_pilot_T4.ipynb and notebooks/02_main_study_T4.ipynb (one
session, step by step), and notebooks/campaign/session_K_of_N.ipynb for K = 1..N
plus notebooks/campaign/merge_results.ipynb (the whole study over N sessions).
"""

import argparse
import json
import shutil
from pathlib import Path

REPO_URL = "https://github.com/Nafis878/NeurIPS-2027.git"
TAG = "campaign-v1"  # a frozen branch: every session checks it out

def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}
def nb(cells): return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 0}

SETUP = [
md("""
## 1. Setup
Run these four cells first, every session. If Colab disconnects, run them again and then re-run the study cell: finished runs are cached in Drive and a run cut off mid-training resumes from its last checkpoint.
"""),
code("""
import torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
else:
    print("No GPU. Runtime > Change runtime type > T4 GPU. (The code also runs on CPU, more slowly.)")
"""),
code("""
# Results go to Google Drive so they survive a disconnect. Set USE_DRIVE = False to keep them in /content.
import os
USE_DRIVE = True
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = "/content/drive/MyDrive/NeurIPS-2027/runs"
else:
    ROOT = "/content/runs"
os.makedirs(ROOT, exist_ok=True)
print("results in", ROOT)
"""),
code("""
REPO = "/content/NeurIPS-2027"
if os.path.isdir(REPO + "/.git"):
    !git -C {REPO} pull --ff-only
else:
    !git clone https://github.com/Nafis878/NeurIPS-2027.git {REPO}
%cd {REPO}
!git log -1 --format="code at %h (%cd)" --date=short
"""),
code("""
# Colab already has torch and numpy.
!pip -q install pyyaml scipy pytest
!python -m pytest tests/test_loops.py -q -p no:cacheprovider
"""),
]

pilot = nb([
md("""
# Stages 0 and 1: find a task that needs depth, then test early exits

A looped Transformer that lets easy tokens stop looping early is trained at one depth and deployed at another. Here the model also carries a bounded memory from token to token, so a token that exits early writes memory that later tokens read. The question is whether that hurts long-range retrieval, and whether the damage grows with distance.

Exits can only be judged where two things hold:
1. **The full-depth model learned the task.**
2. **The task needs the extra loops.** Stopping *every* token after loop 1 (condition `all@1`) must cost accuracy. If it doesn't, no exit can hurt, and "no effect" says nothing about memory.

Neither holds yet for the obvious setups. Checks on 2 CPU cores, 1500 steps, identity-path model, seed 0:

| geometry / task | learned at full depth? | needs the extra loop? |
|---|---|---|
| 1 block x 2 loops, A-'s 2-value recall | yes, 1.00 at every distance | **no**: `all@1` cost 0.000 |
| 1 block x 4 loops, 2-value recall, distances 16-48 | no, at chance | - |
| 1 block x 2 loops, 16 values + 2 distractors | no, at chance | - |
| 1 block x 2 loops, **two-hop** (`hop2`) | yes: 0.98, 0.89, 0.74, 0.54 at D12 to D32 (chance 0.06) | `all@1` costs 0.01, but **`write2@1` costs 0.26 to 0.10** |

In two-hop recall, A -> B and B -> C are both placed beyond the attention reach, and asked "A?" the model must answer C. In that one provisional seed, stopping only the B -> C tokens after loop 1 hurt retrieval, while stopping every token after loop 1 did not. The damage came from **depth mismatch** between writers and readers, not missing depth. So for exits, "needs depth" means "punishes mismatch". The verdict now says **GO (mismatch)** in that case and "uninformative" only when no exit hurts at all.

**Stage 0 (calib)** re-checks this with 3000 steps on the T4 and tries other combinations. **Stage 1 (pilot)** defaults to `loop2` / `hop2`.

**Stage 1 (pilot)** then runs the go/no-go test on the combination that passed: plain and identity-path memory, 3 seeds, with exits forced on the fact tokens (`write`), the tokens between fact and question (`carry`), the question (`read`), tokens before the fact (`pre`, a control), all tokens, and random rates.
"""),
*SETUP,
md("""
## 2. Stage 0: calibration
Six single-seed runs of 3000 steps, most promising first. Read the summary: for each `geometry/task` it shows whether `res` solved the task (table 1) and the `all@1` drop (tables 2 and 3). You want **solved**, plus an effect from some exit: a `write@1` or `carry@1` drop of at least 0.10, which reads "GO" or "GO (mismatch)". "Uninformative" means no exit hurt at all. A cut-off session still leaves the first combinations answered; re-run the cell to continue.
"""),
code("""
CAL = f"{ROOT}/calib"
!python scripts/loop_study.py --preset calib --out-dir "{CAL}" --plan
!python scripts/loop_study.py --preset calib --out-dir "{CAL}"
"""),
code("""
!python scripts/loop_study.py --out-dir "{CAL}" --summary
"""),
md("""
## 3. Stage 1: the pilot
Set `GEOM` and `TASK` to a combination that calibration passed. The default is the most likely one. If calibration needed more than 1500 steps to solve it, set `STEPS` too.
"""),
code("""
GEOM, TASK, STEPS = "loop2", "hop2", 3000
OUT = f"{ROOT}/pilot_{GEOM}_{TASK}"
!python scripts/loop_study.py --preset pilot --geometries {GEOM} --task {TASK} --steps {STEPS} --out-dir "{OUT}" --plan
!python scripts/loop_study.py --preset pilot --geometries {GEOM} --task {TASK} --steps {STEPS} --out-dir "{OUT}"
"""),
md("""
### Optional: two runs at once
A model this small leaves most of a T4 idle, so two processes can share it, with one CPU thread each. Use this cell *instead of* the one above, then run the summary cell.
"""),
code("""
# import subprocess
# cmd = f'python scripts/loop_study.py --preset pilot --geometries {GEOM} --task {TASK} --steps {STEPS} --out-dir "{OUT}"'
# procs = [subprocess.Popen(f'{cmd} --shard {k}/2 > "{OUT}/shard{k}.log" 2>&1', shell=True) for k in range(2)]
# print([p.wait() for p in procs])
"""),
md("""
## 4. Results
`summary.txt` and `summary_long.csv` are written next to the runs.
- **Table 1:** did each arm solve the task at full depth? Exits are judged only on solved seeds.
- **Table 2:** accuracy lost under each exit condition, by distance. `carry@1` means every token between the fact and the question stopped after loop 1; `pre@1` is a control and should be near zero.
- **Verdict:**
  - **GO** if `write@1` or `carry@1` costs at least 0.10 on `res`, and at least 0.10 more at the longest distance than the shortest.
  - **GO (mismatch)** if partial exits hurt while stopping every token after loop 1 (`all@1`) does not.
  - **Uninformative** if no exit hurts at all.
  - On two-hop, `write1@1` and `write2@1` split the damage between the A -> B and B -> C pairs.
- **Table 4:** how far the memory moved from its full-depth value, at the answer position.
"""),
code("""
!python scripts/loop_study.py --out-dir "{OUT}" --summary
"""),
md("""
## 5. Next
If the verdict is **GO**, open `notebooks/02_main_study_T4.ipynb` with the same `GEOM` and `TASK`.
"""),
])

main_study = nb([
md("""
# Stage 2: the main study

Run this after the pilot (`01_pilot_T4.ipynb`) says GO, with the same geometry and task.

| Preset | Arms | Seeds | What it answers |
|---|---|---|---|
| `main` | plain, res, res_loop1, res_rand, res_loop1_rand | 5 | the headline: is the exit damage fixed by a gate that cannot see the exit, and how does that compare with depth-randomised training? |
| `deep` | res, res_loop1 | 3 | two layers per loop: does it hold with more layers? |

Arms:
- `res_loop1`: the identity-path gate is computed from the state after the first loop, which every token runs, so how much memory a token keeps cannot depend on how long it looped.
- `res_rand` and `res_loop1_rand`: trained with random exits on half the tokens (the CHASE-style fix).

**Time:** `main` is 25 runs and `deep` 6 longer runs, more than one Colab session. Every cell resumes where it stopped.
"""),
*SETUP,
md("""
## 2. Main grid
"""),
code("""
GEOM, TASK, STEPS = "loop2", "hop2", 3000   # what the pilot used
OUT = f"{ROOT}/main_{GEOM}_{TASK}"
!python scripts/loop_study.py --preset main --geometries {GEOM} --task {TASK} --steps {STEPS} --out-dir "{OUT}" --plan
!python scripts/loop_study.py --preset main --geometries {GEOM} --task {TASK} --steps {STEPS} --out-dir "{OUT}"
"""),
code("""
!python scripts/loop_study.py --out-dir "{OUT}" --summary
"""),
md("""
## 3. Deep: two layers per loop
Each run here costs several times a `main` run.
"""),
code("""
DEEP = f"{ROOT}/deep_{TASK}"
!python scripts/loop_study.py --preset deep --task {TASK} --steps {STEPS} --out-dir "{DEEP}"
!python scripts/loop_study.py --out-dir "{DEEP}" --summary
"""),
md("""
## 4. Re-scoring
After adding exit conditions to `rwc/exits.py`, re-score finished runs from their saved weights without retraining:
"""),
code("""
# !python scripts/loop_study.py --out-dir "{OUT}" --reeval
"""),
])


# --------------------------------------------------------------------------
# Campaign: one notebook per session, plus a merge notebook
# --------------------------------------------------------------------------


def _fill(text, **kw):
    for k, v in kw.items():
        text = text.replace("<<" + k + ">>", str(v))
    return text


CAMPAIGN_SETUP = [
code("""
import torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
else:
    print("No GPU! Runtime > Change runtime type > T4 GPU, then Run all again.")
"""),
code("""
import os
from google.colab import drive
drive.mount("/content/drive")
ROOT = "/content/drive/MyDrive/NeurIPS-2027"
OUT = f"{ROOT}/runs/campaign_v1"       # every session of this account writes here
EXPORTS = f"{ROOT}/exports"            # zips for merging across accounts
os.makedirs(OUT, exist_ok=True)
os.makedirs(EXPORTS, exist_ok=True)
print("results in", OUT)
"""),
code("""
REPO = "/content/NeurIPS-2027"
if not os.path.isdir(REPO + "/.git"):
    !git clone -q <<REPO_URL>> {REPO}
!git -C {REPO} fetch -q origin {CODE_VERSION}
!git -C {REPO} checkout -q -B {CODE_VERSION} FETCH_HEAD
%cd {REPO}
!git log -1 --format="code: %h (%cd)" --date=short
"""),
code("""
!pip -q install pyyaml scipy pytest
!python -m pytest tests/test_loops.py tests/test_campaign.py -q -p no:cacheprovider
"""),
]


def session_nb(k, n):
    intro = md(_fill("""
# Campaign session <<K>> of <<N>>

This notebook trains **its own share** of the whole study: 36 training runs of 3000 steps, split into <<N>> shares that never overlap. Open each of the <<N>> session notebooks in its own Colab T4 runtime, on one Google account or several.

- **Start:** Runtime > Change runtime type > T4 GPU, then Runtime > Run all. Allow Drive access when asked.
- **Keep this tab open** while it trains. Progress prints every 2 minutes.
- **After a disconnect or crash:** reconnect and Run all again. Finished runs are skipped, and a run cut off mid-training resumes from its last checkpoint (saved every 100 steps).
- **To stop:** press the stop button. Each run saves a checkpoint first, and the next Run all resumes it.
- **At the end** the last cell zips this session's results into `MyDrive/NeurIPS-2027/exports/`. If your sessions run on different Google accounts, put every zip in one account's `exports/` folder and run `merge_results.ipynb` there.

Every session checks out the same frozen code version, the branch `CODE_VERSION`, so results from different sessions are comparable. The status warns if finished runs ever come from different commits. Don't change `N_SESSIONS` once the campaign has started: it decides which runs belong to which session.
""", K=k, N=n))
    settings = code(_fill("""
SESSION = <<K>>              # this notebook's share
N_SESSIONS = <<N>>           # sessions running the campaign: the SAME number in every notebook
PROCS = 2                    # training processes on this T4; 2 uses the GPU better, 1 if it slows a lot
CODE_VERSION = "<<TAG>>"     # frozen branch that every session runs
""", K=k, N=n, TAG=TAG))
    setup = [code(_fill("".join(c["source"]), REPO_URL=REPO_URL)) for c in CAMPAIGN_SETUP]
    return nb([
        intro,
        md("## 1. Settings and setup"),
        settings,
        *setup,
        md("## 2. This session's runs\nIn priority order: the first runs answer the pilot question."),
        code("""
!python scripts/campaign.py --plan --sessions {N_SESSIONS} --session {SESSION}
"""),
        md("""
## 3. Train
This cell runs until the session's share is done, printing a line per finished run and progress every 2 minutes. If it says another runtime already holds this session, that session is running somewhere else on this Google account: don't start it twice.
"""),
        code("""
!python scripts/campaign.py --session {SESSION} --sessions {N_SESSIONS} --procs {PROCS} --out-dir "{OUT}"
"""),
        md("""
## 4. Status and export
The status shows every session that writes to this account's Drive. The zip holds this session's finished runs (results, training logs, weights), and can be made at any time.
"""),
        code("""
!python scripts/campaign.py --status --sessions {N_SESSIONS} --out-dir "{OUT}"
ZIP = f"{EXPORTS}/campaign_v1_session_{SESSION}_of_{N_SESSIONS}.zip"
!python scripts/campaign.py --pack --session {SESSION} --sessions {N_SESSIONS} --out-dir "{OUT}" --zip "{ZIP}"
"""),
    ])


def merge_nb(n):
    setup = [code(_fill("".join(c["source"]), REPO_URL=REPO_URL)) for c in CAMPAIGN_SETUP[1:]]
    return nb([
        md(_fill("""
# Merge the campaign sessions and summarise

Run this in any runtime (no GPU needed) on the Google account that should hold the merged results.

- **All sessions on this account:** their runs are already together in `runs/campaign_v1`. Use section 2.
- **Sessions on different accounts:** copy each session's zip into this account's `MyDrive/NeurIPS-2027/exports/`, either downloaded and uploaded, or shared and added with "Organise > Add shortcut". Then use section 3.

Partial results are fine: the summary covers whatever has finished.
""")),
        code(_fill("""
N_SESSIONS = <<N>>           # as in the session notebooks
CODE_VERSION = "<<TAG>>"
""", N=n, TAG=TAG)),
        *setup,
        md("## 2. All sessions on this account"),
        code("""
!python scripts/campaign.py --status --sessions {N_SESSIONS} --out-dir "{OUT}"
!python scripts/campaign.py --summary --out-dir "{OUT}"
"""),
        md("## 3. Sessions on different accounts: merge their zips"),
        code("""
import glob, subprocess
zips = sorted(glob.glob(f"{EXPORTS}/campaign_v1_session_*_of_{N_SESSIONS}.zip"))
print(len(zips), "zip(s):", *[os.path.basename(z) for z in zips], sep="\\n  ")
MERGED = f"{ROOT}/runs/campaign_v1_merged"
subprocess.run(["python", "scripts/campaign.py", "--unpack", *zips, "--out-dir", MERGED], check=True)
!python scripts/campaign.py --status --sessions {N_SESSIONS} --out-dir "{MERGED}"
!python scripts/campaign.py --summary --out-dir "{MERGED}"
"""),
        md("""
## 4. Keep the summary
`summary.txt` (the tables and verdicts) and `summary_long.csv` (every run, condition and distance) are written into the results folder. This copies them to `exports/`.
"""),
        code("""
import shutil
SRC = MERGED if "MERGED" in globals() and os.path.isdir(MERGED) else OUT
for f in ("summary.txt", "summary_long.csv"):
    if os.path.exists(f"{SRC}/{f}"):
        shutil.copy(f"{SRC}/{f}", f"{EXPORTS}/campaign_v1_{f}")
        print("copied", f, "to", EXPORTS)
"""),
    ])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "notebooks"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "01_pilot_T4.ipynb").write_text(json.dumps(pilot, indent=1) + "\n", encoding="utf-8")
    (out / "02_main_study_T4.ipynb").write_text(json.dumps(main_study, indent=1) + "\n", encoding="utf-8")
    camp = out / "campaign"
    if camp.exists():
        shutil.rmtree(camp)
    camp.mkdir()
    for k in range(1, args.sessions + 1):
        (camp / f"session_{k}_of_{args.sessions}.ipynb").write_text(
            json.dumps(session_nb(k, args.sessions), indent=1) + "\n", encoding="utf-8")
    (camp / "merge_results.ipynb").write_text(json.dumps(merge_nb(args.sessions), indent=1) + "\n",
                                              encoding="utf-8")
    print("wrote", ", ".join(sorted(str(p.relative_to(out)) for p in out.rglob("*.ipynb"))))


if __name__ == "__main__":
    main()
