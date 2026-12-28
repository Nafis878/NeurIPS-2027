# Early exits versus carried memory in looped Transformers

Working repository for a NeurIPS 2027 main-track submission. It merges two lines of work:

- **A-** ([Nafis878/A-](https://github.com/Nafis878/A-)): a bounded-memory Transformer (a Maglev-style sliding-window decoder that carries one memory vector from token to token), with the finding that the memory you train is not the memory you deploy, and that an identity path on the memory fixes it.
- **Clepsydra**: adaptive depth, where a looped model stops early on easy tokens.

## The question

A looped Transformer applies one block several times per token, and adaptive depth lets easy tokens stop early. Such a model is trained at one depth and deployed at another. When it also carries a memory from token to token, a token that exits early writes that memory from a state that the tokens reading it never saw in training.

1. **H1.** Do early exits on the tokens that write a fact, or on the tokens that only carry it, damage long-range retrieval?
2. **H2.** Does the damage grow with retrieval distance?
3. **H3.** Does the retention rule decide it? A stateless write (`plain`) re-derives the memory every token. An identity path (`res`) keeps a share `f` of the old memory, but reads `f` off the token's final state, so an early exit also changes how much it keeps. The depth-invariant gate (`res_loop1`), new here, reads `f` off the state after the first loop, which every token runs. Retention then cannot see the exit; only the write content can.
4. **H4.** How does the depth-invariant gate compare with depth-randomised training (`res_rand`), the CHASE-style fix?

Each is falsifiable from the pilot and the main grid. H1 fails if forced exits on `write` or `carry` tokens cost no accuracy. H2 fails if the cost is flat in distance. H3 fails if `res_loop1` loses as much under `carry` exits as `res`.

## Why it is new

As of December 2026:

- [Yu 2026, CHASE](https://arxiv.org/abs/2607.10110) shows that early exit leaves holes in a looped Mamba's recurrent state and that perplexity collapses, and fixes it with cache-hole-consistent training. It does not measure damage against retrieval distance, use exact-retrieval tasks or bounded memory, or analyse the retention mechanism. Its fix does not cover attention-cache holes in hybrids.
- [Josyula 2026](https://doi.org/10.5281/zenodo.24854570) (not read in full) proves when exact caching in looped models collapses to full depth, and repairs Ouro-2.6B by pinning first-loop cache cells. It is about KV caches and stopping decisions, not retrieval across distance.
- [Popescu 2026](https://arxiv.org/abs/2607.20519), [Wu 2026](https://arxiv.org/abs/2610.32246) and [Kohli 2026](https://arxiv.org/abs/2604.07822) study whether halting works and tracks difficulty, with no state carried across tokens.
- [Kavuncu 2026](https://arxiv.org/abs/2609.19521) and [RecurTrace](https://arxiv.org/abs/2609.03379) carry memory across loops, not across tokens.

Before submitting, re-check arXiv: this field moves monthly.

## What is in the repository

To rebuild any result or add an experiment, start with [REPRODUCE.md](REPRODUCE.md).


| Path | What it is |
|---|---|
| `rwc/` | A-'s code (model, data, trainer, analysis), copied from Nafis878/A- at commit `ea342e2`, plus the extension below |
| `rwc/model/maglev.py` | `n_loops`: the decoder stack looped with tied weights, per-(loop, layer) K/V caches, per-token `exit_depth` with copy-on-exit, and the `loop1` gate |
| `rwc/exits.py` | Exit patterns (`pre`, `write`, `carry`, `read`, `all`; forced or random rate), paired evaluation by distance, and memory drift |
| `rwc/config.py` | New fields `model.n_loops`, `model.memory_gate_source`, `optim.train_exit_rate`, `data.hops_beyond_reach`; the reach check now uses `n_loops * L * (W-1)` |
| `rwc/data/synthetic.py` | Two-hop with both pairs beyond the reach (`hops_beyond_reach`), which removes the local leak that made A- drop two-hop |
| `scripts/campaign.py` | The whole study split across several Colab sessions: plan, run a session's share, status, zip, merge, summary |
| `scripts/check_results.py` | Checks every run of the campaign: done, half-done, failed or not started; complete logs and evaluation; commit and GPU; exit-cost tables; time left per session |
| `REPRODUCE.md` | How to rebuild every result, and how to add experiments without disturbing a running campaign |
| `scripts/make_notebooks.py` | Generates every notebook in `notebooks/` |
| `notebooks/campaign/` | One notebook per Colab session (`session_K_of_4`) and `merge_results` |
| `scripts/loop_study.py` | Resumable runner: geometries `ladder`, `loop2`, `loop4`, `deep`; tasks `recall2`, `recall16`, `hop2`; presets `calib`, `pilot`, `main`, `deep`; summary, decision, re-scoring, sharding |
| `notebooks/01_pilot_T4.ipynb` | Stages 0 and 1 on Colab T4: calibration, then the go/no-go pilot |
| `notebooks/02_main_study_T4.ipynb` | Stage 2 on Colab T4: main grid and deep |
| `tests/` | A-'s 157 tests, unchanged, plus 41 in `tests/test_loops.py`, 14 in `tests/test_campaign.py` and 11 in `tests/test_check_results.py` |
| `evidence/cpu_checks/` | The CPU checks below: results, training logs and weights; `--summary` rebuilds them |

## Running

**Colab T4:** open `notebooks/01_pilot_T4.ipynb` in Colab (File > Open notebook > GitHub, `Nafis878/NeurIPS-2027`), set the runtime to T4 GPU, and run the cells in order. Results go to `MyDrive/NeurIPS-2027/runs/`. Every run is cached or resumed, so a disconnect costs at most 100 training steps.

**Locally:**

```bash
pip install -r requirements.txt
python -m pytest tests -q
python scripts/loop_study.py --preset calib --out-dir runs/calib
python scripts/loop_study.py --out-dir runs/calib --summary
python scripts/loop_study.py --preset pilot --geometries loop2 --task hop2 --out-dir runs/pilot
python scripts/loop_study.py --out-dir runs/pilot --summary
```

## The whole study on several Colab sessions

`scripts/campaign.py` lists every training run of the study once (36 runs, 3000 steps each) and splits them into fixed shares, one per Colab T4 session. Each session has its own notebook in `notebooks/campaign/`.

1. Open `notebooks/campaign/session_1_of_4.ipynb` in Colab (File > Open notebook > GitHub, `Nafis878/NeurIPS-2027`), set the runtime to T4 GPU, and Run all. Do the same with `session_2_of_4` to `session_4_of_4`, each in its own runtime, on one Google account or several.
2. Each session clones the repository and checks out the frozen branch `campaign-v1`, so every session runs identical code. Don't push to that branch while a campaign runs; the status warns if finished runs come from different commits. It trains its share into `MyDrive/NeurIPS-2027/runs/campaign_v1/` and prints progress every 2 minutes.
3. After a disconnect, crash or stop button, Run all again: finished runs are skipped and an unfinished run resumes from its last checkpoint. Resuming gives the same result as an uninterrupted run (tested: a run stopped at step 62 of 300 and resumed finished with the same accuracy as one never stopped).
4. The last cell of each session zips its finished runs into `MyDrive/NeurIPS-2027/exports/`. `notebooks/campaign/merge_results.ipynb` reads all sessions, from one Drive or from the zips, and writes the summary.

How the work is split:
- Each share is about 4.8 h of training at the step costs measured on CPU; the T4 rate is printed after each run.
- The six pilot runs (two-hop, `res` and `plain`, seeds 0 to 2) are dealt one per session, so every session starts on them.
- The rest is dealt longest first for an even load, and each session runs its share in priority order.
- A session refuses to start twice on the same Drive, since two copies would train into the same folders.
- `PROCS = 2` runs two training processes per T4, because these models leave most of a GPU idle. Set it to 1 if runs slow down a lot.

For a different number of sessions, run `python scripts/make_notebooks.py --sessions N`, commit, and point the `campaign-v1` branch at that commit (or start a `campaign-v2`). The split depends only on N, so all sessions must use the same N from the start.

| priority | runs |
|---|---|
| 1 | `loop2`/`hop2`, `res` and `plain`, seeds 0 to 2: the pilot question |
| 2 | `loop2`/`hop2`, `res_loop1` and `res_rand`, seeds 0 to 2: the two fixes |
| 3 | calibration, `res`, seed 0: `ladder`/`hop2`, `loop4`/`hop2`, `loop2`/`recall16`, `loop4`/`recall2`, `ladder`/`recall2` |
| 4 | `loop2`/`hop2`: `res_loop1_rand` seeds 0 to 2, and all five arms at seeds 3 and 4 |
| 5 | `deep`/`hop2`, `res` and `res_loop1`, seeds 0 to 2: the costliest runs |

## Stages and decision rules

Exits can only be judged where two things hold, and the runner checks both: the full-depth model solved the task, and the task needs the extra loops. If stopping **every** token after loop 1 (`all@1`) costs nothing, no exit can hurt, and the verdict is "uninformative", not "no effect".

0. **Calibration** (`calib`: `res`, seed 0, 3000 steps). It searches geometry/task combinations for one that is both solved and needs depth, most promising first.
1. **Pilot** (`pilot`: `plain` and `res`, 3 seeds) on a combination that passed. GO if, on solved `res` seeds, `write@1` or `carry@1` exits cost at least 10 accuracy points, and at least 10 points more at the longest distance than the shortest. These thresholds are a go/no-go read, not a test, and the runner prints the decision.
2. **Main grid** (`main`: 5 arms, 5 seeds) and **deep** (two layers per loop).
3. **Not built yet:** a real-model check, with early exits on Ouro-1.4B on a needle task scored by distance, and learned halting policies (Clepsydra's code is not on GitHub). Build these only after stage 1 says GO.

### What the CPU checks found so far

Identity-path arm, seed 0, 1500 steps, 2 CPU cores (files in `evidence/cpu_checks/`):

| geometry / task | full-depth accuracy | `all@1` cost | reading |
|---|---|---|---|
| `loop2` / `recall2` (A-'s ladder task, one block looped twice) | 1.00 at every distance | 0.000 | learned, but the second loop is not needed: uninformative |
| `loop4` / `recall2` (distances 16 to 48) | at chance (loss 0.693 = ln 2) | - | not learned in 1500 steps |
| `loop2` / `recall16` (16 values, 2 distractors) | 0.04 to 0.09 (chance 0.06) | - | not learned in 1500 steps; A-'s untied two-layer model reached 0.85 to 0.95 |

| `loop2` / `hop2` (two-hop, both pairs beyond reach, 16 values) | 0.98, 0.89, 0.74, 0.54 at D12, D16, D24, D32 (chance 0.06) | 0.012 | learned; **partial exits hurt** (below) |

In the `loop2` / `recall2` run, exits moved the memory 25 to 28% (relative norm at the answer position, `carry@1` and `all@1`) without changing a single answer. A one-bit fact survives that drift. Hence `hop2`: two chained facts, both beyond the reach.

**First informative result (`loop2` / `hop2`, one seed, 1500 steps, not yet at the 0.80 solved bar at D24 and D32, so provisional).** Accuracy drop against full depth, D12 / D16 / D24 / D32, 256 sequences per distance:

| exit | drop | reading |
|---|---|---|
| `write2@1`: the B -> C pair stops after loop 1 | 0.26 / 0.16 / 0.08 / 0.10 | where the second fact meets the stored first, a shallow write breaks retrieval |
| `write1@1`: the A -> B pair stops after loop 1 | 0.00 / -0.01 / 0.00 / 0.00 | harmless |
| `read@1`: the question stops after loop 1 | 0.00 / 0.00 / 0.00 / 0.00 | a shallow reader reads full-depth memory fine |
| `carry@1` | 0.01 / 0.01 / 0.01 / 0.00 | carrying at shallow depth is harmless |
| `all@1`: every token stops after loop 1 | 0.01 / 0.01 / 0.01 / 0.00 | uniform shallow depth is harmless |

So the damage comes from **depth mismatch, not missing depth**. Memory written at loop 1 by the token that composes the two facts breaks a reader that runs both loops, while a model run at loop 1 throughout is fine. The damage shrinks with distance, which goes against H2. That suggests two new hypotheses for the main grid. **H5:** partial exits are worse than uniform shallow depth. **H6:** the damage sits at composition tokens. Both need 3+ seeds and a solved model before they count.


## Design choices

- **Geometry.** Looping multiplies local reach: each sliding layer is applied once per loop over its own per-loop K/V, so reach is `n_loops * L * (W-1)`. Every geometry probes at 1.33 to 4 times its reach, the same ratio as A-'s ladder, and the data generator refuses any distance inside the reach, so the fact can only come back through memory. `loop2` (one block, window 4, looped twice) has the ladder's depth, reach (6) and distances (8 to 24); `loop4` has reach 12; `deep` (two layers looped 4 times) has reach 24.
- **Tasks.** As in A-: answer-only loss, trained through the recurrence (BPTT), batch 32. `recall2` is the ladder task (2 values, chance 0.5). `recall16` is A-'s breadth setting (16 values, 2 distractor pairs). `hop2` is two-hop recall with 16 values and both pairs beyond the reach.
- **Forced exits.** Exits are imposed, not chosen by a policy, so what an exit does is measured apart from how good a policy is. Random-rate conditions (`carry~0.5`, `all~0.5`, ...) mimic the exit pattern a halting policy would produce.
- **Copy-on-exit.** An exited token keeps its state, writes memory from it, and at deeper loops shows later tokens the K/V it produced in its last loop. Exited tokens still go through the deeper blocks, with the result discarded, so the batch stays rectangular. This costs compute and changes no result.
- **Paired evaluation.** Every condition is scored on the same fixed evaluation sequences (256 per distance by default). Both accuracy and answer NLL are reported, since NLL is the finer signal on a 2-value task.
- **fp32.** The models are tiny, so a T4 gains little from fp16, and fp32 keeps CPU and GPU runs comparable.

## Tests

```bash
python -m pytest tests -q   # 223 tests, about 30 s on CPU
```

`tests/test_loops.py` checks the following:
- One loop is the original model.
- A full-depth exit pattern equals no exits.
- Parallel and recurrent paths agree with random exits, across four model variants.
- A lone token that exits at k equals a k-loop model.
- Exits are causal.
- The `loop1` gate's input does not change with the exit.
- The reach check uses the loop count.
- Exit regions land on the right tokens.
- Training exits are reproducible.
- Beyond-reach two-hop places both pairs outside the reach.
- The new evaluator agrees with A-'s deployed evaluation.
