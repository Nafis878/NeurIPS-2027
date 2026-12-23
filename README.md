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

| Path | What it is |
|---|---|
| `rwc/` | A-'s code (model, data, trainer, analysis), copied from Nafis878/A- at commit `ea342e2`, plus the extension below |
| `rwc/model/maglev.py` | `n_loops`: the decoder stack looped with tied weights, per-(loop, layer) K/V caches, per-token `exit_depth` with copy-on-exit, and the `loop1` gate |
| `rwc/exits.py` | Exit patterns (`pre`, `write`, `carry`, `read`, `all`; forced or random rate), paired evaluation by distance, and memory drift |
| `rwc/config.py` | New fields `model.n_loops`, `model.memory_gate_source`, `optim.train_exit_rate`; the reach check now uses `n_loops * L * (W-1)` |
| `scripts/loop_study.py` | Resumable runner: presets `pilot`, `main`, `breadth`, `deep`, with summary, decision, re-scoring and sharding |
| `notebooks/01_pilot_T4.ipynb` | Stage 1 on Colab T4: the go/no-go pilot |
| `notebooks/02_main_study_T4.ipynb` | Stage 2 on Colab T4: main grid, breadth and deep |
| `tests/` | A-'s 157 tests, unchanged, plus 36 in `tests/test_loops.py` |

## Running

**Colab T4:** open `notebooks/01_pilot_T4.ipynb` in Colab (File > Open notebook > GitHub, `Nafis878/NeurIPS-2027`), set the runtime to T4 GPU, and run the cells in order. Results go to `MyDrive/NeurIPS-2027/runs/`. Every run is cached or resumed, so a disconnect costs at most 100 training steps.

**Locally:**

```bash
pip install -r requirements.txt
python -m pytest tests -q
python scripts/loop_study.py --preset pilot --out-dir runs/pilot --plan
python scripts/loop_study.py --preset pilot --out-dir runs/pilot
python scripts/loop_study.py --out-dir runs/pilot --summary
```

## Stages and decision rules

1. **Pilot** (`pilot`: `plain` and `res`, 3 seeds). GO if, on `res` seeds that solve the task at full depth (at least 0.95 at every distance), `write@1` or `carry@1` exits cost at least 10 accuracy points, and that cost is at least 10 points larger at distance 48 than at 16. These thresholds are a go/no-go read, not a test. The runner prints the decision.
2. **Main grid** (`main`: 5 arms, 5 seeds), **breadth** (16 values, 4 distractors), **deep** (two layers per loop).
3. **Not built yet:** a real-model check, with early exits on Ouro-1.4B on a needle task scored by distance, and learned halting policies (Clepsydra's code is not on GitHub). Build these only after stage 1 says GO.

## Design choices

- **Geometry.** One shared block (d=128, 4 heads, window 4) looped 4 times. Looping multiplies local reach: each sliding layer is applied once per loop over its own per-loop K/V, so reach is `n_loops * L * (W-1)` = 12. The distances 16, 24, 32 and 48 are 1.33 to 4 times that, the same ratio as A-'s ladder. The data generator refuses any distance inside the reach, so the fact can only come back through memory. `deep` uses two layers per loop: reach 24, distances 32 to 96.
- **Task.** Delayed recall as in A-'s ladder: 2 values (chance 0.5), answer-only loss, trained through the recurrence (BPTT), 1500 steps, batch 32. `breadth` uses 16 values and 4 distractors.
- **Forced exits.** Exits are imposed, not chosen by a policy, so what an exit does is measured apart from how good a policy is. Random-rate conditions (`carry~0.5`, `all~0.5`, ...) mimic the exit pattern a halting policy would produce.
- **Copy-on-exit.** An exited token keeps its state, writes memory from it, and at deeper loops shows later tokens the K/V it produced in its last loop. Exited tokens still go through the deeper blocks, with the result discarded, so the batch stays rectangular. This costs compute and changes no result.
- **Paired evaluation.** Every condition is scored on the same fixed evaluation sequences (256 per distance by default). Both accuracy and answer NLL are reported, since NLL is the finer signal on a 2-value task.
- **fp32.** The models are tiny, so a T4 gains little from fp16, and fp32 keeps CPU and GPU runs comparable.

## Tests

```bash
python -m pytest tests -q   # 193 tests, about 30 s on CPU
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
- The new evaluator agrees with A-'s deployed evaluation.
