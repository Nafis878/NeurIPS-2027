# CPU checks behind the README's "What the CPU checks found so far"

Identity-path arm (`res`), seed 0, 1500 steps, run on 2 CPU cores with
`scripts/loop_study.py` at the commits recorded in each `result.json`.

| folder | geometry / task | files |
|---|---|---|
| `loop2_recall2_res_s0` | 1 block x 2 loops, A-'s 2-value recall | result, training log, weights |
| `loop2_recall16_res_s0` | 1 block x 2 loops, 16 values + 2 distractors | result, training log, weights |
| `loop2_hop2_res_s0` | 1 block x 2 loops, two-hop beyond reach | result (re-scored with `write1`/`write2`), training log, weights |
| `loop4_recall2_res_s0_stopped` | 1 block x 4 loops, 2-value recall, distances 16-48 | training log only: stopped at step 1404 of 1500 with the loss at ln 2 |

`python scripts/loop_study.py --out-dir evidence/cpu_checks --summary` rebuilds
`summary.txt`; `--reeval` re-scores the saved weights.
