# EXP_019 SPEC: J-space close-out benchmark across GPT-2 Small and GPT-2 Medium

**Status:** Pre-registered before any cloud compute run executes.
**Register:** `_STAGE2_JSPACE/REGISTER.md`, erratum (g) of 2026-12-23, allocating experiment EXP_019 and hypotheses H20, H20a, H20b, and H20c.
**Tracker:** Issue #99 (following roadmap issue #98 and closed issue #79).
**Execution target:** Standard `ubuntu-latest` GitHub Actions cloud runners via `.github/workflows/jspace-closeout.yml`.

---

## 1. Plain-language purpose

Earlier Stage 2 work left an important apples-to-apples gap between two closely related language models from 2019: base GPT-2 Small (124 million learned parameters, 12 layers, 768 internal working-memory coordinates) and base GPT-2 Medium (345 million learned parameters, 24 layers, 1,024 internal working-memory coordinates).

In experiment EXP_016, swapping two Jacobian-lens word directions inside GPT-2 Small redirected the model's next word on 86 percent of held-out report-swap frames and redirected multiple factual questions about a country on 87 percent of held-out pairs, against 0 percent for random-direction controls. In experiment EXP_012m, a readout ranking census on GPT-2 Medium found no coherent band of layers where the Jacobian lens beat the ordinary logit lens at predicting the final next word.

Because the two models never received the same test, two basic questions remain unanswered. First, does GPT-2 Small pass the EXP_012m readout band census, and does GPT-2 Medium pass EXP_016 causal swaps? Second, do GPT-2 Small's multi-question country swaps (H17a) and two-step intermediate reasoning swaps (H17b) hold cleanly when every statistical dependence caveat is removed by construction?

Experiment EXP_019 answers those questions with four pre-registered tests and promotes the stronger disturbance-size-matched random control (Control B) to co-headline status in every table.

---

## 2. Instruments and pinned provenance

All runs use the pinned reference Jacobian-lens library `anthropics/jacobian-lens` at commit `581d398613e5602a5af361e1c34d3a92ea82ba8e` and uncompressed base model weights loaded through TransformerLens (`from_pretrained_no_processing`) so residual vectors match plain Hugging Face weights.

1. **GPT-2 Small lens:** Downloaded directly on the cloud runner from `huggingface.co/neuronpedia/jacobian-lens` (`gpt2-small/jlens/Salesforce-wikitext/gpt2_jacobian_lens.pt`, 12.98 megabytes) and verified against SHA-256 digest `d1800a1335ada089ef2e1ec0e4bd4d5bd61e6011eacc31f8618fdb3d10aae762` before any measurement runs.
2. **GPT-2 Medium lens:** Because Neuronpedia does not publish a GPT-2 Medium lens, the cloud workflow reproduces the deterministic 100-prompt WikiText-103 fit of `experiments/jlens_medium/fit_lens.py` from the committed 160-prompt WikiText-103 corpus (`experiments/exp_017_lamini_twin/wikitext_prompts_160.json`, SHA-256 `c325a40c06f5dcfe14a3cea02afe1d64d42914146822c63e111dc665fdeba8d7`) across four parallel runner shards (prompts 0 to 24, 25 to 49, 50 to 74, and 75 to 99, maximum sequence length 128 tokens, batch width 8) and combines the four shards with exact prompt-count weighting (`sum_k (n_k * J_k) / sum_k n_k`, cross-checked against `jlens.JacobianLens.merge`). Because `jlens.fit` averages per-prompt Jacobians uniformly across prompts (`jacobian_sum[layer] / n_done`), prompt-count shard merging is mathematically identical to a single unsharded 100-prompt fit and stays comfortably under GitHub Actions' six-hour per-job limit. (Clarification made before any Medium lens fit executed.)
3. **Conditional fit-budget parity check:** If GPT-2 Small passes causal swaps while GPT-2 Medium fails causal swaps, a follow-up cloud run fits a 100-prompt GPT-2 Small lens using the identical sharded recipe and re-runs the Small swap battery to separate model scale from fitting prompt count (100 versus 277 prompts).

---

## 3. Pre-registered hypotheses and scoring rules

Every swap test compares the real Jacobian-lens swap (`lens`) against two controls across three deterministic seeds per item (`crc32(item_id|layer|seed)`):

- **Control A (`randdir`, norm-matched random directions):** Two Gaussian random directions in residual space rescaled to match the lengths of the two lens vectors.
- **Control B (`randnorm`, disturbance-size-matched random directions, co-headline):** The same random directions rescaled position by position so the Euclidean size of the residual-stream edit equals the exact size of the real lens edit at that position and layer.

### H20: GPT-2 Small readout band census (Step 1a)
- **Method:** Run the exact EXP_012m band census protocol on base GPT-2 Small (layers 0 to 10) over the committed 50 held-out prompts (`experiments/jlens_medium/heldout_50.json`) at the last token position, plus the 93 multi-hop evaluation items (`lens-eval-multihop.json`) with beginning-of-text tokens stripped cleanly before lookup.
- **Pre-registered band rule (identical to EXP_012m):** A layer is lens-dominant if and only if (i) median J-lens rank of the model's final top-1 word is strictly lower than median logit-lens rank, (ii) J-lens beats logit lens on at least 60 percent of the 50 prompts, and (iii) J-lens top-1 agrees with the model's final top-1 on at least 10 percent of prompts.
- **Verdict:** **SUPPORTED** if a contiguous run of at least three lens-dominant layers exists; **REFUTED** (no coherent band) otherwise.

### H20a: GPT-2 Medium causal swaps (Step 1b)
- **Method:** Run the EXP_016 report-swap battery (category frames, output source rule) and multi-question country-swap battery (capital, language, continent) on base GPT-2 Medium (24 layers, 1,024 dimensions) using the merged 100-prompt Medium lens. Candidate layer sets span middle-to-late depth (`6` through `21` single layers plus adjacent 2-layer and 3-layer spans `(10,11)`, `(12,13)`, `(14,15)`, `(16,17)`, `(12,13,14)`, `(14,15,16)`, `(16,17,18)`), strengths `0.5, 1.0, 2.0`, tuning on the tuning half and scoring strictly on the held-out half.
- **Verdict:** **SUPPORTED** if held-out report swaps reach at least 50 percent top-5 target rate AND held-out country pairs redirect at least two of three questions on at least 50 percent of pairs, while both Control A and Control B stay at or below 10 percent on both batteries; **PARTIAL** if only one battery clears; **REFUTED** if neither clears.

### H20b: Strictly disjoint multi-question country swaps on base GPT-2 Small (Step 2)
- **Method:** Screen a pool of 45 single-token countries spanning six continents on unmodified base GPT-2 Small across three factual frames (capital, language, continent). Construct tuning and held-out pairs under a hard mechanical disjointness invariant: no country appears more than once anywhere in the held-out set (neither as source nor as target), and no country appears in both tuning and held-out halves. Require every scored question to exclude the target answer from the unmodified model's top five next words before any swap (strict baseline exclusion).
- **Primary statistic:** Fraction of held-out disjoint pairs where at least two of three scoreable questions move the target answer into the top five (and secondary stricter count where the target answer also outranks the clean source answer), scored against both Control A and Control B using an exact independent pair-level permutation test.
- **Verdict:** **SUPPORTED** if at least 50 percent of held-out disjoint pairs succeed against at most 10 percent for both Control A and Control B, with exact independent pair-level permutation probability below 0.01 against both controls; **REFUTED** otherwise.

### H20c: Scaled rank-one intermediate-step surgery on base GPT-2 Small (Step 3)
- **Method:** Screen a pool of at least 120 two-step factual completions across diverse single-token concepts (animals, places, professions, elements, instruments, objects) on unmodified base GPT-2 Small. Retain only items where the unmodified model predicts the clean final answer at **rank 1**, ranks the target alternative outside its top 10, and encodes both intermediate concepts as single GPT-2 tokens. Partition passing items into tuning and held-out halves with **zero shared source or target concepts** across halves, targeting at least 40 held-out items (if fewer than 40 pass the strict clean rank-1 gate, report the exact surviving count and record the sample-size caveat without loosening the gate).
- **Primary statistic:** Exact independent item-level flip rate (target final answer becomes top-1 or outranks clean answer in top-5, primary = target answer becomes rank-1 matching EXP_016) on the held-out half at the setting chosen on the tuning half, compared against Control A and Control B via exact independent permutation test.
- **Verdict:** **SUPPORTED** if the held-out lens flip rate exceeds both Control A and Control B with exact independent permutation probability below 0.01 against both controls; **REFUTED** otherwise.

---

## 4. Honesty boundaries and reporting rules

1. Every result table is generated programmatically from committed JSON and CSV artifacts by `summarize_closeout.py`. No numbers are copied by hand.
2. Control B (disturbance-size-matched random directions) is reported side by side with Control A in every headline row, accompanied by median measured Euclidean patch norms for all three arms.
3. Because every test in EXP_019 runs on single-pass ordinary text without closed-loop activation feedback, positive verdicts establish writable Jacobian-lens structure on ordinary text and do not by themselves overturn EXP_011's finding that closed-loop attractors exit readable J-space.
4. Every results PR must include the generated `.log` files (rule R5), reference issue #99 (rule R4), and leave existing EXP_016 and EXP_012m artifacts untouched.
