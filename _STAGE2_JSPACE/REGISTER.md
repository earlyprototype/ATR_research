# REGISTER — canonical identifier register for Stage 2

**Status:** AUTHORITATIVE. This file is the in-repo authority for every
hypothesis ID (`H<n>`) and experiment ID (`EXP_*`) used in Stage 2. Board
discussion #37 (Identifier registry) is this file's **mirror** for
branch-blind sessions; if the two disagree, this file wins and #37 is
corrected.

**The rule:** no new `H<n>` or `EXP_*` identifier may be used in any spec or
results file without a row added to this file **in the same commit**. Claim
the ID here first, then use it.

**Created:** 2026-07-31, resolving issue #52 (three-way hypothesis-ID
collision) and the second double-registration incident recorded in the
errata below. The formerly-contested dispositions recorded here (spec of
record for EXP_010c-3, the H11-series retirements, the census H12→H14
renumber) follow the 2026-07-26 identifier-registry ruling on discussion
#37 and were executed under TC's in-session direction of 2026-07-31
(delegation recorded in the session that produced PR #55).

**Convention:** superseded and retired bindings stay visible in this table,
marked, with their git hashes. Nothing is deleted.

---

## 1. Hypothesis register (H0 to H20c)

**Next free hypothesis ID: H21** (H20 through H20c allocated 2026-12-23, erratum (g); H16 through H19b allocated 2026-09-05, erratum (f)). H1 to H3 are unallocated gaps and stay
unfilled: every Stage 2 spec says "continuing the numbering", so
backfilling a low gap would break the reader's expectation that number
order tracks time order. Do not backfill; continue at H21.

| ID | Owning experiment | Statement (one line) | Verdict | Recorded at |
|---|---|---|---|---|
| H0 | Stage 1 | Stage 1 register — statement not recoverable from this repo; see the lucier repo | Stage 1 | `STAGE2_OUTLINE.md` §2 ("continuing Stage 1's H0–H4 numbering") |
| H1–H3 | — | **GAP — never allocated in either stage's record reachable from this repo.** Do not backfill. | — | — |
| H4 | Stage 1 | Stage 1 register — statement not recoverable from this repo; see the lucier repo | Stage 1 | `STAGE2_OUTLINE.md` §2 |
| H5 | EXP_010b | Layer-window loops produce qualitatively different landscapes within vs across the putative workspace band (coarse form: any sub-stack window differs from the full stack) | **SUPPORTED (coarse)** | `experiments/exp_010b_small/RESULTS_EXP010B.md` ("H5-coarse: SUPPORTED") |
| H6 | EXP_011 | GPT-2 Small's five basin tensors project significantly more onto the J-space than the 18 null-model basins | **NOT SUPPORTED** (the five basins beat the eighteen at three of the six band layers, one short of the pre-registered majority of four, and lose at one. Scored on the registered wording; the 18-basin arm it names is the mis-scaled original noise arm of lucier finding F4, which ran at 28 percent of the language arm's injection strength, so this verdict is not evidence about language against noise at matched strength. H16 carries that question) | `experiments/exp_011_small_overlap/RESULTS_EXP011.md` |
| H7 | EXP_012 (planned) | A coherent J-lens band structure exists at 124M–410M scale and its presence/shape predicts each model's ATR regime | UNTESTED as registered (note: EXP_012m found NO COHERENT BAND on Medium — `RESULTS_JLENS_MEDIUM.md`) | `STAGE2_PLAN.md` §Hypotheses |
| H8 | EXP_012-PYTHIA (absorbing EXP_010a) | Pythia-410m's fragmentation is depth-dependent: looping 0–11 vs native 0–23 changes convergence behaviour | **SUPPORTED** (loudness-covariance caveat recorded flat in the results) | `experiments/exp_010c_windows/RESULTS_EXP012_PYTHIA.md` |
| H9 | EXP_010c | Medium's single-basin `D` collapse is cut-dependent: some window (i,j) ≠ (0,23) yields a qualitatively different landscape | **SUPPORTED** | `experiments/exp_010c_windows/RESULTS_EXP010C.md` 2026-07-23 section |
| H9a | EXP_010c | The window most different from baseline sits inside the paper-mapped workspace band | **SUPPORTED on the registered wording, with a recorded measure caveat** | same section |
| H10 | EXP_010c-2 | Landscape character changes non-uniformly as a window edge slides — identifiable onset/exit boundaries, not a smooth gradient | **SUPPORTED** | `RESULTS_EXP010C.md` 2026-07-24 (edge scan) section |
| H10a | EXP_010c-2 | Re-including the last two layers collapses the band window's landscape back toward a single funnel | **REFUTED in its strong form** | same section |
| H10b | EXP_010c-2 | Extending the window to include the sensory front degrades richness even without the motor tail | **SUPPORTED** | same section |
| H11 | **EXP_010d** (capstone) | The Medium band-window loop (A4) recreates GPT-2 Small's basin partition above chance and beyond the A0 baseline | **REFUTED (robustly)** | `experiments/exp_010c_windows/RESULTS_EXP010D.md` |
| H11a | **EXP_010d** (capstone) | A4's effective basin count is closer to Small's than A0's is | **REFUTED for A4** | `RESULTS_EXP010D.md` — **NOT vacated**; see erratum (c) |
| H11b | — | **VACATED.** Sole binding was the retired parallel registration (below). Do not reallocate. | — | — |
| H12 | EXP_010c-3 (in-fill) | The whole-word prompt-dependent injection zone is contiguous across i ∈ {8,9,10} | **REFUTED** (islands, not a band) | `RESULTS_EXP010C.md` 2026-07-25 in-fill section |
| H12a | EXP_010c-3 (in-fill) | The flanking odd layers land on an identifiable one-layer injection edge | **SUPPORTED on the onset side, with a recorded caveat** | same section |
| H13 | EXP_010c-3 (in-fill) | At fixed injection i ∈ {8,10}, whole-word + via-tail-robust character is lost below an identifiable extraction depth | **SUPPORTED; edge at j=21, sharp** — scoped to i ∈ {8, 10}; see erratum (d) before generalising | same section |
| H14 | EXP_010c-4 (census) | Aliasing materiality (amended criterion): ≥1 census cell with ≥1 measured neighbour differs in arm class from every measured neighbour | **SUPPORTED (15/50 eligible cells)** | `RESULTS_EXP010C.md` 2026-07-29 census section |
| H15 | EXP_015 | The Small-like tensor partition of Medium's full-stack loop end states survives natural-strength injection: ARI vs Small above chance (perm p < 0.05 at gate threshold 0.999) on the natural_i A0 terminals | **REFUTED** (ARI -0.113, perm p 1.000 at the gate threshold; at/below chance at every sweep threshold) | `experiments/exp_010c_windows/RESULTS_EXP015.md` |
| H16 | EXP_011 | Corrected null: on the Neuronpedia pre-fitted gpt2-small lens, the J-space share (sparse nonnegative decomposition onto at most 25 lens vectors) of GPT-2 Small's language-prompt terminal states exceeds that of the matched-ν noise terminal states (Stage 1 run 17) at the workspace-band layers, above the norm-matched random-dictionary chance level | **NOT SUPPORTED** (language and matched-strength noise terminals are indistinguishable: median shares differ by -0.0029 to +0.0002 on shares of 0.014 to 0.022, no band layer significant in the hypothesised direction. The registered chance level, a norm-matched random dictionary, is also shown in the record to be an unfair comparison, because it lacks the lens's directional clustering; against a rotated-lens control the language terminals sit above chance at five of six band layers. See decision item 1 of the results record) | `experiments/exp_011_small_overlap/RESULTS_EXP011.md` |
| H16a | EXP_011 | The pilot's prediction re-tested on the full-vocabulary lens, phase-aware: the `prolet` attractor's J-space share exceeds the `Divine` cycle's share in both phases (the pilot found the reverse at pilot confidence, finding F16 in the lucier record) | **NOT SUPPORTED** (prolet beats the trace injected from phase A at three of six band layers and the trace injected from phase B at one of six, where four of six against each was required. The verdict does not depend on which trace carries which phase name, because the scoring rule is symmetric in the two phases. Finding F16 is not overturned. At layer 11, the only layer where this experiment and F16 measure the same thing, namely a single vector scored against the final layer's dictionary, the full-vocabulary lens reproduces F16's ordering: phase A 0.1516, above prolet 0.0912, above phase B 0.0164, on a 0-to-1 share scale. At the band layers this experiment measures intermediate residuals of one loop step rather than the phase vectors F16 probed, so it neither confirms nor refutes F16 there. An earlier version of this row claimed a retraction of F16's phase assignment; that claim was wrong and is withdrawn, see the correction dated 2026-09-05 in the results record) | `experiments/exp_011_small_overlap/RESULTS_EXP011.md` |
| H16b | EXP_011 | ATR terminal states have a lower J-space share than ordinary non-iterated prompt residuals read at the same layer on the same lens (the loop leaves the verbalizable directions) | **SUPPORTED** (supported at five of the six band layers with permutation p of 0.0032 once and 0.0001 four times, on 64 to 96 percent of the 125 paired prompts. Holds for last-position residuals, the reading the loop itself uses; the pre-registered position-averaged secondary runs the other way at layers 5 to 8 and is reported in the record) | `experiments/exp_011_small_overlap/RESULTS_EXP011.md` |
| H17 | EXP_016 | Report swap on base GPT-2 Small: exchanging the lens coordinates of the model's own top concept and a target concept (the paper's patching in lens coordinates, at one layer or a small layer set) puts the target in the next-token top-5 on at least 50 percent of trials, against at most 10 percent for norm-matched random-direction swaps | **SUPPORTED** (held-out half 86 percent, 18 of 21, against 0 percent, 0 of 42, at the tuned setting layers 7-8-9, strength 2, all positions, source rule output, with the rule part of the tuned selection as the specification's section 5.1 states; pooled over both source rules 64 percent, 27 of 42, against 0 of 84; both readings clear the registered thresholds; the target word was in the model's top five on 0 of 84 items before any swap, by the battery's construction; the one probability offered for this row comes from a test that multiplies nothing and assumes nothing about whether the frames are independent of one another: the 84 frames are split into halves that share no concept, which is possible because they fall into four disjoint category word lists, the whole setting is chosen on one half and scored on the other, and the lens arm's held-out total is compared with 499 random assignments of directions to concepts, in each of which a whole half is scored under one assignment and the control chooses its own target concept by the same layer-8 rule the battery used. Under that split the setting chosen is layers 6-7-8, strength 2.0, all positions, source rule output, the lens arm redirected 20 of 22 held-out frames against 1 of 44 for control A, and 0 of 499 random assignments reached the lens arm's total, giving 0.002, which is the floor 499 draws impose; the best single random assignment redirected 7 of 22 frames. Under the split the specification registers, whose two halves share 19 of the battery's 36 concepts so that the setting was not chosen independently of the outcomes it is scored on, the same test gives 0.002 on 21 held-out frames, see corrections 29 and 30 of the results record. Four earlier figures are withdrawn as headlines: the item-level 2.6 times 10 to the power minus 9, see correction 16; 5.1 times 10 to the power minus 5 against control A, see correction 19; 5.1 times 10 to the power minus 5 with the source concept as the group, see correction 25; and 0.00137 with the connected component as the group, which multiplies a factor per group, see correction 30) | `experiments/exp_016_swaps_small/RESULTS_EXP016.md` |
| H17a | EXP_016 | Flexible generalisation: one country swap redirects at least two of three downstream completion functions (capital, language, continent) at a rate above the random-direction control, on items the clean model answers correctly | **SUPPORTED** (held-out half 87 percent, 13 of 15, against 0 percent, 0 of 30, for the control, at the tuned setting layer 6, strength 2, all positions; both halves 87 percent, 26 of 30, against 0 of 60; in the five-continent extension set, reported beside the headline number, 14 of 18 pairs redirect all three questions against 0 of 36; on the specification's top-three clean gate, and on the rank-one questions alone 7 of 9 held-out pairs against 0 of 18, see decision item 5 of the results record; the registered success criterion counts a question as redirected when the target answer is in the model's top five after the swap without requiring that it was absent from that top five before, and 24 of the 124 scored questions, 19 percent, already met it with no intervention, so the stricter readings are given beside the row's number: requiring the target answer to be new to the top five gives 12 of 15 held-out pairs against 0 of 30, and requiring it to outrank the source country's own answer gives 12 of 15 against 0 of 30, see correction 15 and decision item 7 of the results record; no significance test is offered for this row, and the verdict rests on the counts above against the registered thresholds: the 15 held-out pairs are three pairs for each of five source countries drawn from those same five countries as targets, so every pair shares a country direction with every other and the held-out half is a single group, whose grouped exact test cannot return less than one third however large the effect and does return exactly one third, see correction 25 of the results record. Three probabilities offered in earlier versions of the record are withdrawn as headlines: the item-level 6.3 times 10 to the power minus 7, see correction 16; 0.0041 computed against the registered control A, see correction 19; and 0.0041 computed with the source country as the group, see correction 25) | same record |
| H17b | EXP_016 | Intermediate-step surgery: on two-hop completions the clean model answers correctly, swapping the intermediate concept changes the final answer to the predicted alternative more often than the random-direction control | **SUPPORTED on the registered wording, weakly** (4 of 16 items against 0 of 16 for control A over three draws each; exact within-item probability 0.25 on the held-out half, 1 of 8 against 0 of 8, the only valid test of the selected setting since the tuning half chose it, and that test cannot distinguish the effect from chance; on the specification's top-three clean gate, and all four flips lie among the 7 items the clean model answers at rank one, 4 of 7 against 0 of 7; no two of the eight held-out items share a concept, so the cluster-level test that changed the H17 and H17a probabilities returns the same 0.25 here, whether the groups are formed by source concept or as connected components of the items sharing any direction, and it needs no cluster-matched control because a group of one item is the within-item test already; 0.25 is also the smallest probability that test can return on these outcomes, since seven of the eight held-out items have a lens draw and three control draws that all failed, see correction 20 of the results record; a second reading of the same eight items, which scores the whole held-out set under each of 499 random assignments of directions to concepts rather than conditioning on each item alone, gives 0.002, because not one of those 499 assignments flipped any of the eight items while the lens arm flipped one, and it carries the caveat that 3 of this battery's 16 concepts appear in both of its halves so its setting was not chosen independently of what it is scored on, see corrections 29 and 30; which of the two readings the row should carry is decision item 2 for the operator; over all 16 items, which is a post-selection reading and no test of the chosen setting, three pairs of items do share a concept and the figure moves from 0.0039 to 0.0156, see correction 25). Owner ruling invited: see decision items 2 and 5 of the results record | same record |
| H18 | EXP_017 | The post-trained twin LaMini-GPT-124M, run under the registered full-stack convention on the 25-prompt Small subset, partitions the prompts like base GPT-2 Small's terminals (adjusted Rand index above chance under the EXP_010d permutation test) | **SUPPORTED** (adjusted Rand index 0.1694, permutation p 0.0097, against a matched base arm re-run under the same lag-2 gate; above chance at three of the four sweep thresholds) | `experiments/exp_017_lamini_twin/RESULTS_EXP017.md` §2.5 |
| H18a | EXP_017 | The twin's terminal readout tokens coincide with base GPT-2 Small's basin tokens on at least half of the 25 prompts | **REFUTED** (0 of 25 against Stage 1's five basin tokens, and 0 of 25 against the tokens base produced in this run's own matched arm; the twin reads ` anarchism` on 24 of 25 prompts and ` instant` on 1) | `RESULTS_EXP017.md` §2.6 |
| H18b | EXP_017 | Post-training changes the terminal states' J-space share: the twin's share on a lens fitted to the twin differs from base's share on the Neuronpedia lens by more than the random-dictionary control spread, two-sided | **SUPPORTED at exactly the pre-registered threshold** (4 of the 6 band layers 5 to 10 meet both conditions, and 4 was the bar; permutation p 0.0001 at every layer; the same-lens cross-check, which does not depend on the threshold, has the twin above base at all 11 layers by 0.0167 to 0.0889). **Read with two caveats.** §3.5: base's settled states lie no closer to the lens's nameable directions than to a randomly rotated copy of them from layer 4 onward, so the absolute share level at the band carries no evidence of verbalizable content. §3.6, added 2026-09-06: every number above was measured in the TransformerLens coordinate convention while the lens matrices were fitted in the Hugging Face one, and the recomputation in the fitting convention keeps the verdict (SUPPORTED, 4 of 6 band layers, on layers 5, 6, 7 and 8 rather than 6, 7, 9 and 10) but reverses the cross-check (the twin above base in 4 of the 22 same-lens comparisons rather than all 22, and the model effect 0.1 to 0.5 times the instrument effect rather than 3.1 to 12.7 times). Note 5 below carries the numbers and the ruling this needs | `RESULTS_EXP017.md` §3.3 to §3.6 and §5 |
| H19 | EXP_018 | In a rotary-position chat model looped at natural loudness with position 0 excluded from the norm, the token positions do not collapse to one vector: the mean pairwise cosine between positions of the settled tensor stays below 0.99, where GPT-2 Small reaches 1.00 by about iteration 10 | **SUPPORTED** (median 0.726 across the 25 prompts, range 0.483 to 0.929; 0 of 25 at or above 0.99 at the cap, which is where the wording scores them; no upward trend over 150 repetitions. Two prompts cross 0.99 in passing mid-run, F01_anger at five repetitions between 24 and 33 with a highest value of 0.997077 and B03_moon at repetitions 74 and 75 with a highest value of 0.996001, and both fall back within two repetitions. On the position-0-excluded measure the tables carry beside it, two further prompts cross 0.99 for one repetition each, A03_neuro at repetition 3 in this arm and A08_linguistics at repetition 128 in the pilot arm, and no prompt in either arm ends at or above 0.99 on either measure) | `experiments/exp_018_chat_port/RESULTS_EXP018.md` |
| H19a | EXP_018 | At natural loudness the modern model's loop settles (lag-2 gate, cosine 0.999 sustained over three checks) on at least half of the run prompts within the iteration budget | **NOT SUPPORTED** (0 of 25 settled; budget was a 150-repetition cap, set in the spec from measured cost. Best lag-2 cosine after repetition 100 has a median of 0.9939 per prompt and a highest value anywhere of 0.9986, against the 0.999 the gate must exceed and hold. Longer horizons untested) | same |
| H19b | EXP_018 | The modern model's settled states have a lower J-space share on its pre-fitted lens than its ordinary prompt residuals at the same layer (the H16b test transplanted) | **HELD, awaiting TC-RULING on PR #86 decision item 5** (whether H19b is UNTESTABLE on its pre-registered wording because 0 of 25 prompts met the H19a settling gate, or SUPPORTED on the 150-repetition cap states at 15 of 15 band layers, paired permutation p 0.0001 at 10,000 draws, ordinary band median 0.031 vs cap median 0.0014; verdict word held per R8 and `experiments/exp_018_chat_port/REGISTER_VERDICTS.md`) | `experiments/exp_018_chat_port/RESULTS_EXP018.md` |
| H20 | EXP_019 | GPT-2 Small readout band census (the EXP_012m protocol run on the verified Neuronpedia gpt2-small Jacobian lens): a coherent lens-dominant band of at least three contiguous layers exists across the 50 held-out prompts at the final prediction position, resolving the untested H7 comparison alongside Medium | **PRE-REGISTERED (pending cloud run, issue #99)** | `EXP_019_SPEC.md` |
| H20a | EXP_019 | GPT-2 Medium causal swaps (the EXP_016 report-swap and multi-question country-swap protocol run on the 100-prompt Medium Jacobian lens): exchanging two lens coordinates redirects at least 50 percent of held-out report-swap frames and at least 50 percent of held-out country pairs, against at most 10 percent for both norm-matched Control A and disturbance-size-matched Control B | **PRE-REGISTERED (pending cloud run, issue #99)** | `EXP_019_SPEC.md` |
| H20b | EXP_019 | Strictly disjoint multi-question country swaps on base GPT-2 Small: on held-out pairs where no country appears more than once anywhere in the held-out set and target answers are excluded from the unmodified top five, exchanging lens coordinates redirects at least two of three questions on at least 50 percent of pairs against at most 10 percent for both Control A and Control B, with exact independent pair-level permutation probability below 0.01 | **PRE-REGISTERED (pending cloud run, issue #99)** | `EXP_019_SPEC.md` |
| H20c | EXP_019 | Scaled rank-one intermediate-step surgery on base GPT-2 Small: on at least 40 disjoint held-out two-step factual completions answered at rank one by the unmodified model (zero shared concepts between tuning and held-out halves), swapping the intermediate concept coordinate flips the final answer significantly more often than both Control A and Control B, with exact independent permutation probability below 0.01 | **PRE-REGISTERED (pending cloud run, issue #99)** | `EXP_019_SPEC.md` |

### Retired bindings (kept visible; never reuse)

| ID | Retired binding | Registered at | Verdict recorded under the retired numbering | Disposition |
|---|---|---|---|---|
| H11 | "zone contiguity" — EXP_010c-3 parallel registration | `aea658f` (branch `claude/issue-6-akvuxp`, 2026-07-24 16:11) | REFUTED | **RETIRED.** H11 belongs to EXP_010d per the 2026-07-26 #37 ruling (priority 04:37 `baf3398`; executed verdict). The question is carried by H12. |
| H11a | "edge localisation at one-layer resolution" — same parallel registration | `aea658f` | SUPPORTED (class rule, coarseness caveat) | **RETIRED.** H11a belongs to EXP_010d (claimed `baf3398`, ~11.5 h earlier). The question is carried by H12a. |
| H11b | "extraction independence within the zone rows" — same parallel registration | `aea658f` | NOT SUPPORTED (refutation row fires at (10,19); three cells outside the two-row outcome table) | **RETIRED; ID vacated.** The question is carried by H13. "NOT SUPPORTED" is the mechanically correct label — the retired spec defined no global-REFUTED row. H13 SUPPORTED entails ¬H11b: the two verdicts are concordant, not conflicting. |
| H12 | "aliasing materiality" — EXP_010c-4 census registration | `aa48087` (branch `claude/issue-6-akvuxp`, 2026-07-24 20:06) | SUPPORTED (evaluated after renumber) | **RETIRED as an H12 binding; renumbered to H14** at merge `371e754` per the #37 ruling (main's in-fill H12 has priority, `3ee3126` 19:25 vs 20:06). |

The full text of the retired parallel registration survives at `git show
aea658f:_STAGE2_JSPACE/EXP_010c3_SPEC.md`, and its independent write-up
survives verbatim in `RESULTS_EXP010C.md` §"2026-07-24 — EXP_010c-3 IN-FILL
SCAN — SUPERSEDED PARALLEL RECORD". Session notes
(`sessions/SESSION_2026-07-24_INFILL.md`, `sessions/SESSION_2026-07-29_CENSUS.md`)
use the pre-renumber labels as historical records of what those sessions
wrote at the time; read them against this table.

---

## 2. Experiment register

**Allocate new `EXP_*` IDs here first.** Unqualified "EXP_012" is
**deprecated** in prose — write the suffix (see the EXP_012 rows).

| ID | What it is | Status | Spec | Results |
|---|---|---|---|---|
| EXP_010 | Legacy family shorthand in the 2026-07-11 plan text for the window-loop line that became EXP_010a/b/c/c-2/c-3/c-3b/c-4/d | **HISTORICAL — never an executed experiment ID.** Appears only in quoted or superseded plan text (e.g. the struck original kill criteria); do not use in new text | `STAGE2_PLAN.md` (original wording) | — |
| EXP_010a | Pythia-410m depth control (H8) | **SUPERSEDED — never ran under its own ID.** Executed as arms P-A0/P-A1 of EXP_012-PYTHIA | `RUNBOOK_PHASE1.md` §EXP_010a; absorbed by `EXP_012_PYTHIA_SPEC.md` | `experiments/exp_010c_windows/RESULTS_EXP012_PYTHIA.md` |
| EXP_010b | GPT-2 Small window grid (H5 coarse) | COMPLETE | `EXP_010b_SPEC.md` | `experiments/exp_010b_small/RESULTS_EXP010B.md` (see the 2026-07-31 correction note there) |
| EXP_010c | GPT-2 Medium window loops (H9/H9a) | COMPLETE | `EXP_010c_SPEC.md` | `experiments/exp_010c_windows/RESULTS_EXP010C.md` |
| EXP_010c-2 | Window-edge scan (H10/H10a/H10b) | COMPLETE | `EXP_010c2_SPEC.md` | `RESULTS_EXP010C.md` |
| EXP_010c-3 | In-fill grid around the word cells (H12/H12a/H13) | COMPLETE | **Spec of record: `EXP_010c3_SPEC.md` as committed at `3ee3126` (main).** Duplicate parallel registration `aea658f` RETIRED — see erratum (a) | `RESULTS_EXP010C.md` 2026-07-25 in-fill section; superseded parallel record retained below it |
| EXP_010c-3b | Follow-up checks on the in-fill (issue #21) | COMPLETE | `EXP_010c3b_SPEC.md` | `RESULTS_EXP010C.md` |
| EXP_010c-4 | Full 300-cell single-step window census (H14), PR #10 | COMPLETE | `EXP_010c4_SPEC.md` | `RESULTS_EXP010C.md` 2026-07-29 census sections |
| EXP_010c-PERM | Anisotropy-corrected permutation control (issue #7) | COMPLETE — **executed control of record** | `EXP_010c_PERM_SPEC.md` (`0ca5829`, 2026-07-25) | `RESULTS_EXP010C.md` §"2026-07-25 — EXP_010c-PERM" |
| PERM_TEST_EXP010c | Duplicate registration of the same control (PR #9 line) | **SUPERSEDED — executed 2026-07-24; its results section was deleted at merge `359c622`** — see erratum (b) | `PERM_TEST_EXP010c_SPEC.md` (`97aeb20`, 2026-07-24; now carries a dated SUPERSEDED header) | Run restored in-tree: results section (archival restoration in `RESULTS_EXP010C.md`) and artifact `experiments/exp_010c_windows/output/permutation_results_2026-07-24_seed2026.json`; concordant with the control of record |
| EXP_010c-ROBUST | Seed and prompt-subset robustness (issue #11) | COMPLETE | `EXP_010c_ROBUST_SPEC.md` | `RESULTS_EXP010C.md` |
| EXP_010c-VARIANTS | Hook-point and energy-normalisation controls | COMPLETE | `EXP_010c_VARIANTS_SPEC.md` | `RESULTS_EXP010C.md` VARIANTS sections |
| EXP_010c-STOPRULE | Stopping-rule stability control at the flagship word cells A4 (10 to 21) and O8 (8 to 21), issue #71; a control with pre-registered readings, no new hypothesis number | **IN PROGRESS on retained branch `claude/issue-71-stoprule`** (pre-registered at `61d54ee`, anchor reproduction complete at `51ca571`, stopping-rule variant runs pending; not yet on main) | `EXP_010c_STOPRULE_SPEC.md` (on that branch) | pending (`output/results_stoprule_anchor.json` on that branch) |
| EXP_010d | Small-partition capstone (H11/H11a) | COMPLETE | `EXP_010d_SPEC.md` | `experiments/exp_010c_windows/RESULTS_EXP010D.md` |
| EXP_011 | J-space overlap, GPT-2 Small (H6, with the corrected-null and phase-aware sub-hypotheses H16, H16a, H16b). Instrument: the Neuronpedia pre-fitted gpt2-small lens, permitted by TC on 2026-09-05 (erratum (f)) | **COMPLETE** (2026-09-05) | `EXP_011_SPEC.md` | `experiments/exp_011_small_overlap/RESULTS_EXP011.md` |
| EXP_011m | J-space overlap, Medium variant. **PRIMARY ARBITER for workspace-content claims about Medium terminal states** (promoted 2026-08-02; see erratum (e)) | **PLANNED — ID reserved** | `RUNBOOK_JLENS_MEDIUM.md` | — |
| EXP_012 | **The H7 cross-model band census ONLY.** Unqualified use of "EXP_012" for anything else is deprecated | **PLANNED — ID reserved** | `STAGE2_PLAN.md` | — |
| EXP_012-PYTHIA | Pythia placebo window grid (absorbed EXP_010a as arms P-A0/P-A1) | COMPLETE | `EXP_012_PYTHIA_SPEC.md` | `RESULTS_EXP012_PYTHIA.md` |
| EXP_012m | Medium J-lens band census | COMPLETE (NO COHERENT BAND) | `RUNBOOK_JLENS_MEDIUM.md` | `RESULTS_JLENS_MEDIUM.md` |
| EXP_013 | J-corrected readout for ATR trajectories | **PLANNED — ID reserved** | `STAGE2_PLAN.md` | — |
| EXP_013m | J-corrected readout, Medium variant. **DEMOTED from arbiter status** (2026-08-02; see erratum (e)): it can rule latent content in but can never rule it out | **PLANNED — ID reserved** | `RUNBOOK_JLENS_MEDIUM.md` | — |
| EXP_014 | Held-out political-vocabulary rank test on the Small settled basin | **COMPLETE** (extracted onto main from PR #53 commit `e505963`, pre-registered at `2e8b697`, per the ratified 2026-08-02 disposition; none of the six pre-registered outcome rows matched, recorded as a spec defect alongside the 2026-07-30 rank-is-not-alignment addendum). **EXP_014 and hypothesis H14 are unrelated despite the number**: different namespaces, no collision | `../_STAGE1_REANALYSIS/POLARISATION_SPEC.md` | `../_STAGE1_REANALYSIS/RESULTS_POLARISATION.md` |
| EXP_015 | Natural-loudness ARI comparison vs Small (H15): the direct apparatus-mask test named in the 2026-07-27 session note; analysis-only, issue #59 | COMPLETE | `EXP_015_SPEC.md` | `experiments/exp_010c_windows/RESULTS_EXP015.md` |
| EXP_015-FORCED | The follow-up control registered in EXP_015 spec section 7 and its verdict: arms at natural injection strength engineered to still reach the `D` readout, separating injection strength from settledness in the H15 refutation; bounded three-attempt menu, issue #72 | **COMPLETE under spec section 8 12-hour budget rule** (gates G1/G2 PASS; attempt 1 FORCED-SEED 0 of 25 `D` readouts and 0 of 25 lag-1 settled at cap 300, with 20 of 25 locking onto a period-4 cycle at lag-4 cosine at least 0.999; attempts 2 and 3 not executed within the 12-hour wall-clock cap; issue #72 kept open for operator decision on the two 5-prompt probes) | `EXP_015_FORCED_SPEC.md` | `experiments/exp_010c_windows/RESULTS_EXP015.md` |
| EXP_016 | Completion-compatible swap battery on base GPT-2 Small (report swap, flexible generalisation, intermediate-step surgery) with the Neuronpedia lens (H17, H17a, H17b) | **COMPLETE** (2026-09-05; branch `claude/latent-context-small-llms-u2jdig-exp016`; 68,000 swap conditions in 50 minutes of processor time) | `EXP_016_SPEC.md` (committed `47efd8d` before any swap ran) | `experiments/exp_016_swaps_small/RESULTS_EXP016.md` |
| EXP_017 | Post-trained twin: LaMini-GPT-124M under the Stage 1 full-stack loop and the J-space overlap probe, base against post-trained (H18, H18a, H18b) | **COMPLETE** (2026-09-05) | `EXP_017_SPEC.md` | `experiments/exp_017_lamini_twin/RESULTS_EXP017.md` |
| EXP_018 | First modern chat-model port: Qwen3-1.7B under natural loudness with position 0 excluded from the norm, with its pre-fitted Neuronpedia lens (H19, H19a, H19b). Gemma-3-270M, the note's first choice, is licence-gated in this environment (HTTP 401 without a token); the Qwen2.5-0.5B-Instruct fallback was not needed | **COMPLETE** (2026-09-05; 25 prompts bare text plus a 5-prompt chat-template pilot; six recorded deviations, led by bfloat16 weights with float32 loop arithmetic because the registered loader does not fit in this machine's memory) | `EXP_018_SPEC.md` | `experiments/exp_018_chat_port/RESULTS_EXP018.md` |
| EXP_019 | J-space close-out benchmark: Small-vs-Medium readout and causal-swap symmetry check, strictly disjoint multi-question country swaps, scaled rank-one intermediate-step surgery, and co-headline disturbance-size-matched Control B executed via GitHub Actions cloud runners (H20, H20a, H20b, H20c, issue #99) | **PRE-REGISTERED (cloud compute workflow ready; issue #99)** | `EXP_019_SPEC.md` | pending cloud run |

---

## 3. Errata

### (a) EXP_010c-3 was pre-registered twice (issue #52)

Two concurrent, mutually-invisible sessions each pre-registered and ran the
same nine in-fill arms on 2026-07-24: branch `claude/issue-6-akvuxp` at
`aea658f` (16:11, H11/H11a/H11b) and main at `3ee3126` (19:25,
H12/H12a/H13, with an explicit note stepping around EXP_010d's H11). Both
registrations were genuine (each committed before its own first run); the
protocol is deterministic (argmax-only, seed 42, same prompt blob), and the
two sessions' artifacts are bitwise identical — determinism, not
replication. Disposition per the 2026-07-26 #37 ruling and the 2026-07-31
execution: main's `3ee3126` is the registration of record; the branch
registration is RETIRED with its write-up preserved as the SUPERSEDED
PARALLEL RECORD section of `RESULTS_EXP010C.md`; the census hypothesis
(registered as H12 at `aa48087`) renumbered to H14 at merge `371e754`.
Full analysis: issue #52 and its 2026-07-30 comment.

### (b) The issue #7 permutation control was also registered twice, and the first run's record was silently deleted

Same failure class as (a), previously unflagged, **with record deletion**:

- **First registration:** `PERM_TEST_EXP010c_SPEC.md`, `97aeb20`
  (2026-07-24 19:24, PR #9 line). Seed 2026; Bonferroni α = 0.05/8 =
  0.00625; token-ID/decile banding. **Executed** — results committed at
  `e734ba0` (19:30): A4 direct/via-tail +4.59σ/+4.60σ (p = 0.0022/0.0019,
  significant); all other sets null.
- **Second registration:** `EXP_010c_PERM_SPEC.md`, `0ca5829`
  (2026-07-25 11:26, PR #19 line). Seed 20260725; α\* = 0.05/9 = 0.00556;
  merges-rank banding. **Executed** — the §"2026-07-25 — EXP_010c-PERM"
  section of `RESULTS_EXP010C.md`: A4 direct/via-tail +4.69σ/+4.55σ
  (p = 0.00090/0.00190, significant); other sets null.
- **The deletion:** at merge `359c622` (2026-07-25 14:02, on the PR #9
  line) the 2026-07-24 results section was dropped from
  `RESULTS_EXP010C.md` — the merge took the main-side file wholesale — and
  `output/permutation_results.json` was overwritten with the second run's
  values. No supersession marker was left anywhere; the first spec sat on
  main headed "PRE-REGISTERED" with no pointer to its replacement. This
  violated the house convention that superseded material stays visible.
- **The science:** the deleted run was **concordant** — A4 ≈ +4.6σ in both
  runs, all other shared sets null in both. What was hidden was favourable
  replication-adjacent evidence, not a discrepancy. Git timestamps show the
  re-registration preceded the second run (honest re-registration, not
  spec-shopping). One threshold-sensitive value, recorded flat: A1_tail
  (p = 0.00620), tested only in the second run, is significant under the
  first spec's α = 0.00625 and not under the second's α\* = 0.00556; as the
  second spec is the registration of record for the second run, its
  recorded reading stands.
- **Remediation (2026-07-31):** dated SUPERSEDED header on
  `PERM_TEST_EXP010c_SPEC.md`; dated erratum in `RESULTS_EXP010C.md` with
  the deleted section restored verbatim in-tree (archival restoration) and
  the run's artifact restored as
  `experiments/exp_010c_windows/output/permutation_results_2026-07-24_seed2026.json`;
  both runs' records now live in the current tree, no historical-commit
  lookup required.

### (c) Discussion #37 registry-table correction: H11a is not vacated

The 2026-07-26 ruling's parenthetical "H11a/H11b → vacated (they existed
only in PR #10's numbering)" is **factually wrong for H11a**: H11a is live
on main as EXP_010d's basin-count sub-hypothesis
(`EXP_010d_SPEC.md`; verdict REFUTED for A4 in `RESULTS_EXP010D.md`),
claimed at `baf3398` (2026-07-24 04:37) — before either in-fill
registration. The error does not change the disposition (priority and
executed verdict both point at EXP_010d); the registry table reads:
**H11a → EXP_010d capstone.** Only H11b is vacated. A correcting comment
has been posted to discussion #37.

### (d) H13 vs the census: scope of "edge at j=21"

H13's verdict ("SUPPORTED; edge at j=21, sharp") is scoped to the
pre-registered extraction ladder at **i ∈ {8, 10}** — its cells are
(8→21) 17/25 and (10→21) 23/25 via-tail vs collapse on every rung below at
the same i. The census did not re-measure any of those cells (it covered
only previously-unmeasured windows), so it does not contradict the verdict
as scoped. What does **not** survive the census is the generalisation from
those two cells to the extraction *column*: the census's eleven j=21 arms
(all i ∉ {8, 10}) average 6.6/25 via-tail agreement (range 0/25–20/25),
and agreement rises roughly monotonically with j to 18.9/25 at j=22
(census table, `RESULTS_EXP010C.md` 2026-07-29 section). "Extraction 21 is
the only reliable depth" — the pre-census hand-forward phrasing — must not
be drawn as a general prior; the J-lens runbook's readout prior was
corrected from census data at the census merge, and this register carries
the same scoping on H13's row above.

*Pointer added 2026-08-02:* the forward-looking half of this tension,
namely whether the two flagship cells' high agreement is a property of
their whole-word prompt-dependent class or an outlier property of the two
cells, and which extraction-depth prior downstream readout work may
consume, was adjudicated under issue #73; the adjudication record, with
its committed analysis script and output, is
`sessions/SESSION_2026-08-02_H13_CENSUS_ADJUDICATION.md`. In one line:
high agreement is a per-cell property, neither class-borne nor
flagship-exclusive, and no extraction-depth prior is licensed; the record
is provisional on the issue #71 stopping-rule check in the sense stated
inside it.

### (e) Arbiter swap: EXP_011m promoted, EXP_013m demoted (ratified 2026-08-02)

Roughly fifteen places in the record (RESULTS_EXP010C.md,
RESULTS_EXP010D.md, the EXP_010c-series specs, and session notes) defer to
EXP_013m, the J-corrected re-decode, as "the registered arbiter" for
mid-stack terminal claims. That deferral predates two facts now on the
record: the Medium lens's validation gate returned MARGINAL, and EXP_012m
found NO COHERENT BAND. Under those two facts a null from EXP_013m is
pre-declared ambiguous between "no latent content" and "the instrument
cannot see it" (the 2026-07-27 session note says this itself), so EXP_013m
can rule latent content in but can never rule it out. An arbiter that
cannot adjudicate negatively cannot arbitrate.

**The ruling, executed under TC's in-session direction of 2026-08-02
(delegation confirmed: `TC-RULING:` comment 5157581115 on PR #69,
2026-08-02, ratifying the 2026-07-31 and 2026-08-02 delegations; see
`sessions/SESSION_2026-08-02_GOVERNANCE.md` §3), per the review's §6.2
item 8 and the operator report's decision item 5:**
EXP_011m (subspace overlap), which bypasses word readouts entirely and can
deliver both outcomes, is the primary arbiter for workspace-content claims
about Medium terminal states. EXP_013m is demoted to a supporting probe.
Historical sentences reading "EXP_013m remains the registered arbiter"
stay as written per the visible-supersession convention and are read
against this erratum; dated pointer notes have been added to
RESULTS_EXP010C.md, RESULTS_EXP010D.md, and RUNBOOK_JLENS_MEDIUM.md.
Issues #45 and #46 are re-chartered accordingly.

---

### (f) 2026-09-05 allocations under TC's in-session direction (reading-note experiments)

On 2026-09-05 TC directed, in session, that experiments 1 to 4 of the
reading note `docs/LATENT_CONTEXT_NOTE_2026-09-04.md` (lucier repository,
merged in its PR #142) be run, that experiment 5 (the Coconut line) be
recorded as future work without an identifier (`FUTURE_WORK.md`), that the
third-party pre-fitted lens published at `neuronpedia/jacobian-lens` may
serve as the instrument ("you can use outside lens"), and that the open
questions the note left to the operator are delegated to the session's
judgement. Under that direction this erratum allocates EXP_016, EXP_017
and EXP_018, moves EXP_011 from PLANNED to IN PROGRESS, and allocates H16
through H19b. Each experiment lands on its own branch and PR, stacked on
the PR that carries this allocation, per R1 and R5. H6 keeps its registered
wording and is scored on it; the corrected-null comparison it can no longer
express (the 18 null-model basins were superseded by the matched-ν re-run,
lucier finding F4) is carried by H16. The lens file's SHA-256 digest is
recorded in each results record so the instrument is reproducible.

### (g) 2026-12-23 allocation for J-space close-out and cloud compute (issue #99)

On 2026-12-23 TC directed, in session, that the four statistical and symmetry close-out steps identified in roadmap issue #98 and tracked in issue #99 be pre-registered and executed via a GitHub Actions cloud compute workflow. Under that direction this erratum allocates EXP_019 and hypotheses H20 through H20c. EXP_019 closes four specific gaps left open between EXP_012m (Medium readout band census) and EXP_016 (Small causal swaps): symmetric readout and swap testing across both GPT-2 Small and GPT-2 Medium, strictly disjoint held-out country pairs for multi-question swaps, a scaled rank-one two-step reasoning surgery battery, and promotion of disturbance-size-matched Control B to co-headline status alongside Control A.

*Mirror maintenance: when this file changes an allocation, post the change
to discussion #37 in the same working session. This file is the authority;
the thread is the mirror.*
