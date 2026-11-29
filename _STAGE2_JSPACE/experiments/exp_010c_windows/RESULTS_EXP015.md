# EXP_015 — Results Record

**Spec:** `../../EXP_015_SPEC.md` (pre-registered; committed with the
EXP_015 and H15 register rows at `514caaa`, before any analysis output
existed).
**Status:** run complete; verdict recorded below.

---

## 2026-08-01 — Natural-loudness partition vs the Small reference partition

**The answer first: the resemblance does not survive at natural loudness.**
The medium model's natural-strength end states group the 25 prompts no
better than chance against the small model's reference grouping: the
agreement score is -0.113 on the adjusted Rand index scale, where 0 means
no more agreement than a random regrouping and 1 means identical grouping,
and the permutation p is 1.000, meaning all 10,000 random regroupings
matched or beat the observed agreement. The loud-convention baseline for
this same comparison was 0.200 with p = 0.0009. Under the pre-registered
verdict table, H15 is **REFUTED** and the apparatus-mask hypothesis
weakens.

**What ran:** `exp015_natural_ari.py` (this directory) with the registered
parameters: greedy leader clustering at cosine threshold 0.999, adjusted
Rand index, 10,000-shuffle permutation null with seed 42 and the add-one
correction, all imported unmodified from the EXP_010d machinery
(`compare_small_basins.py`, `analyze_terminals.py`). Analysis only; no
language model was loaded. [Environment note: a torch-only virtual
environment without numpy; torch emits a harmless numpy-absent warning,
visible in the run log.]

### Reproduction gate (spec §5 step 1): PASS

Before the new comparison was read, the machinery recomputed the recorded
loud-convention comparison from the committed `terminals_full.pt` and got
the recorded values back: adjusted Rand index 0.2001 against the recorded
0.200, permutation p 0.00090 against the recorded 0.0009, with Small at 7
basins and the loud A0 arm at 4 basins, both as recorded in
`RESULTS_EXP010D.md`. The machinery is the machinery of record, so the
STOP condition did not fire.

### Primary comparison (threshold 0.999, as pre-registered)

| Pair | ARI | perm p | Basin count |
|---|---|---|---|
| Small vs A0-natural | **-0.1134** | **1.0000** | Small 7 vs natural A0 14 |

For scale: the adjusted Rand index runs from 1 (identical grouping) down
through 0 (chance-level agreement), and a negative value means slightly
less agreement than the average random regrouping; here it is statistically
indistinguishable from chance. The permutation p of 1.0000 means the
observed agreement was matched or beaten by every one of the 10,000
shuffles. The degenerate-partition guard did not fire: the natural A0 end
states formed 14 basins at the registered threshold, matching the 14
recorded for this arm in the Control B characterisation
(`RESULTS_EXP010C.md`), so there was substructure to compare.

### Threshold sweep (descriptive only, per spec §5 step 5)

| threshold | Small basins | natural A0 basins | ARI | perm p |
|---|---|---|---|---|
| 0.99 | 4 | 8 | -0.0530 | 0.8716 |
| 0.995 | 5 | 10 | -0.0263 | 0.7968 |
| 0.999 | 7 | 14 | -0.1134 | 1.0000 |
| 0.9995 | 8 | 17 | -0.0563 | 1.0000 |

The agreement sits at or below chance at every threshold (p at least
0.797 everywhere), so the null result is not an artifact of where the
clustering gate falls. This mirrors, in the opposite direction, the
EXP_010d sweep in which the loud-convention agreement was significant at
every threshold that left substructure to compare.

### Verdict (mechanical application of spec §6)

**H15 REFUTED.** The pre-registered reading for this outcome, applied
verbatim: the structure EXP_010d measured is bound to the loud convention,
and the apparatus-mask hypothesis weakens. Per the same pre-registered
reading, this outcome does not by itself separate injection strength from
the mask; the follow-up control named in the spec (a natural-strength arm
engineered to still produce the `D` readout) remains the registered next
step before this result is treated as decisive against the mask
hypothesis. No interpretation beyond the pre-registered readings is
recorded here.

### The mandatory caveat, carried from the spec (§7)

At natural loudness the medium model's runs do not settle: 0 of 25 runs
reached the stability criterion and every run hit the 1,000-iteration cap,
so the compared end states are snapshots of unsettled trajectories, not
settled basins. Injection strength, the suspected mask, and settledness
all vary together between the loud and natural conditions, so this result
alone cannot say which of the three the loud-convention resemblance
depends on. Standing caveats inherited from EXP_010d also apply: single
seed, one 25-prompt subset, the Small reference itself settled on only 18
of 25 prompts, and partition-level agreement is a proxy, not a proof, of
shared geometry.

### Deviations

None. The run followed the spec's frozen parameters exactly.

### Artifacts

`output/exp015_natural_ari.json` (gate values, partitions, ARI, p-values,
sweep), `output/exp015_run.log` (run log), `exp015_natural_ari.py` (the
input-adaptation script).

---

## 2026-08-03 (consolidated 2026-11-29): EXP_015-FORCED natural-strength forced-seed control

**Spec:** `../../EXP_015_FORCED_SPEC.md` (pre-registered at `aa079c7` on 2026-08-02 with the `EXP_015-FORCED` register row, before any run output existed; chartered under issue #72 part 1).
**Consolidation provenance:** executed on 2026-08-02 and 2026-08-03 on branch `claude/issue-72-exp015-followup` (`3e5b027` gates, `65fe951` attempt 1) and merged onto `main` on 2026-11-29 under operator consolidation delegation.

**The answer first: starting the medium model directly inside the loud `D` state at natural loudness does not sustain `D`.** Across all 25 registered prompts, initializing the full-stack loop with the prompt's own committed loud-run `D` terminal tensor rescaled to natural first-layer entry loudness and iterating at natural loudness for 300 steps produced the `D` readout on **0 of 25** prompts (pre-registered pass criterion: at least 13 of 25) and reached the registered lag-1 settling gate on **0 of 25** prompts. Every run left the seeded `D` state and ended in the same function-word and article readout family observed in unseeded natural-loudness runs. Because attempt 1 committed 12 hours 44 minutes after the spec (`12:09 UTC` on 2026-08-02 to `00:53 UTC` on 2026-08-03), exceeding the specification's 12-hour wall-clock budget cap (spec section 8), attempts 2 and 3 did not execute in that container session. Under spec section 8, reading (2) holds on the executed attempt: `D` is not merely unreached from prompt seeds at natural loudness, it is unstable there even when the loop starts inside it.

### Machinery gates (spec section 4): PASS

Before attempt 1 ran, `exp015_forced.py --attempt gates` verified input weight and tokenizer SHA-256 digests against the three digests recorded in `EXP_010c_PERM_SPEC.md`, verified all 25 natural layer-0 norms against `output/natural_resid_norms_energynorm_A0.json` to four decimal places, and passed both loop gates (`output/exp015_forced_gates.json`, log `output/exp015_forced_gates.log`):

| Gate | Prompt | Observed | Criterion | Status |
|---|---|---|---|---|
| G1 (loud replication) | `E01_politics` | token `D` (id 35), lock at iteration 120, cosine 0.9999999 vs committed mean | token `D`, lock 120, cosine above 0.9999 | PASS |
| G1 (loud replication) | `D01_water` | token `D` (id 35), lock at iteration 120, cosine 1.0000000 vs committed mean | token `D`, lock 120, cosine above 0.9999 | PASS |
| G2 (engine equivalence at natural strength, cap 60) | `E01_politics` | maximum elementwise absolute difference `0.0` vs `atr_engine2.run_atr_gated` | at most `1e-5` | PASS |
| G2 (engine equivalence at natural strength, cap 60) | `D01_water` | maximum elementwise absolute difference `0.0` vs `atr_engine2.run_atr_gated` | at most `1e-5` | PASS |

### Attempt 1, FORCED-SEED (25 prompts, cap 300, natural loudness)

Each prompt's committed loud A0 last-position vector from `output/terminals_full.pt` was tiled across token positions, rescaled to that prompt's natural layer-0 norm, and iterated for up to 300 steps under the registered lag-1 gate (cosine above 0.999 across three checks every 10 steps from step 100).

| Quantity | Observed | Scale and baseline |
|---|---|---|
| Endpoint `D` readouts (token id 35) | **0 of 25** | Pre-registered pass bar: at least 13 of 25; loud A0 baseline: 25 of 25 |
| Runs passing the lag-1 settling gate by step 300 | **0 of 25** | Loud A0 baseline: 25 of 25 lock at step 120, the earliest check window |
| Endpoint readout tokens across the 25 prompts | `A` on 17, `An` on 3, `The` on 3, `,` on 1, `1` on 1 | Same unspaced function-word and article family as unseeded Control B natural runs |
| Final step-to-step mean-vector cosine (`final_cos_sim_mean`) | median **0.8158** (range 0.4631 to 0.8922) | Scale -1 to 1; gate requires above 0.999 on three consecutive checks |
| Lag-scan cosine at lag 4 (descriptive, recorded per run) | at or above 0.999 on **20 of 25** prompts (median **1.0000**, range 0.6510 to 1.0000) | Lag 1 median 0.5537, lag 2 median 0.4476, lag 3 median 0.5815 (0 of 25 at or above 0.999 at lags 1, 2, 3) |

Because attempt 1 failed its `D`-retention criterion (`0 of 25` vs `13 of 25`), the conditional partition comparison of spec section 6 did not run. The descriptive lag scan recorded inside `output/exp015_forced_attempt1.json` adds one established mechanical observation: rather than wandering unstructured, 20 of the 25 forced-seed natural-loudness trajectories locked into a period-4 oscillation (cosine 1.0000 at lag 4) that a lag-1 gate scores as unsettled.

### Budget disposition and remaining probes (spec section 8)

Attempt 1 finished at `00:53 UTC` on 2026-08-03, 12 hours 44 minutes after the spec commit (`12:09 UTC` on 2026-08-02), after container process interruptions handled by deterministic per-prompt shard and mid-prompt checkpoint resume (verified in the commit record on the first three prompts). Per spec section 8 ("If wall-clock time exceeds 12 hours before the menu completes, the remaining attempts are recorded as not executed within budget and reading (2) is evaluated on the attempts that did run"), attempts 2 (`EXTENDED-CAP`, 5 prompts, cap 2,000) and 3 (`MID-BAND`, 5 prompts, cap 1,000, diagnostic) are recorded as not executed within budget, and reading (2) applies to the executed attempt. Issue #72 stays open so the operator can decide whether to commission the two 5-prompt probes on a machine with cached `gpt2-medium` weights or close #72 on reading (2).

### Deviations

Chunked execution with exact per-prompt shard and mid-prompt state checkpointing in `exp015_forced.py` to survive container process kills; per-iteration determinism verified (`0.0` elementwise difference in G2 and exact reproduction across resume). Attempts 2 and 3 unexecuted under the spec section 8 12-hour wall-clock cap.

### Artifacts

`exp015_forced.py`, `output/exp015_forced_gates.json`, `output/exp015_forced_gates.log`, `output/exp015_forced_attempt1.json`, `output/exp015_forced_attempt1.log`, `output/terminals_exp015_forced_attempt1.pt`.
