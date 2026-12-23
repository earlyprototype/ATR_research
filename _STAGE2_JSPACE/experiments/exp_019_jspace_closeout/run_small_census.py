"""Step 1a (H20): Run the exact EXP_012m readout band census on base GPT-2 Small.

Uses the verified Neuronpedia gpt2-small Jacobian lens (SHA-256 checked) over
the identical 50 held-out prompts from experiments/jlens_medium/heldout_50.json
and the 93 multi-hop evaluation items from anthropics/jacobian-lens (stripping
the prepended BOS token cleanly before lookup).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from statistics import median

import transformers
import jlens

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
STAGE2 = os.path.abspath(os.path.join(EXP_DIR, "..", ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from common import (
    JLENS_COMMIT,
    SMALL_MODEL_REVISION,
    ensure_neuronpedia_small_lens,
    rank_of,
)

HELDOUT_JSON = os.path.join(STAGE2, "experiments", "jlens_medium", "heldout_50.json")
MULTIHOP_JSON = os.path.join(
    STAGE2, "instrument", "jacobian-lens", "data", "evaluations", "lens-eval-multihop.json"
)
TOPK = 5


def word_like(s: str) -> bool:
    t = s.strip()
    return len(t) >= 3 and t.isalpha()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens-path", default=os.path.join(STAGE2, "artifacts", "jlens_gpt2_small_neuronpedia.pt"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--multihop-json", default=MULTIHOP_JSON)
    ap.add_argument("--smoke", action="store_true", help="Run 2-prompt cloud preflight check only")
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    lens_sha = ensure_neuronpedia_small_lens(args.lens_path)
    lens = jlens.JacobianLens.load(args.lens_path)

    tok = transformers.AutoTokenizer.from_pretrained("gpt2", revision=SMALL_MODEL_REVISION)
    hf = transformers.AutoModelForCausalLM.from_pretrained("gpt2", revision=SMALL_MODEL_REVISION)
    model = jlens.from_hf(hf, tok)
    assert model.n_layers == 12 and model.d_model == 768

    layers = list(lens.source_layers)
    heldout = json.load(open(HELDOUT_JSON, encoding="utf-8"))
    if args.smoke:
        heldout = heldout[:2]

    per_prompt = []
    for rec in heldout:
        jl, model_logits, _ = lens.apply(model, rec["prompt"], layers=layers, positions=[-1])
        ll, _, _ = lens.apply(model, rec["prompt"], layers=layers, positions=[-1], use_jacobian=False)
        final_top1 = int(model_logits[0].argmax())
        row = {"id": rec["id"], "final_top1": tok.decode([final_top1]), "layers": {}}
        for l in layers:
            jlog, llog = jl[l][0], ll[l][0]
            row["layers"][str(l)] = {
                "j_top5": [tok.decode([t]) for t in jlog.topk(TOPK).indices.tolist()],
                "l_top5": [tok.decode([t]) for t in llog.topk(TOPK).indices.tolist()],
                "j_rank_final": rank_of(jlog, final_top1),
                "l_rank_final": rank_of(llog, final_top1),
                "j_top1_eq_final": bool(int(jlog.argmax()) == final_top1),
                "l_top1_eq_final": bool(int(llog.argmax()) == final_top1),
            }
        per_prompt.append(row)
        print(f"[small-census] censused {rec['id']}", flush=True)

    agg = {}
    n = len(per_prompt)
    for l in layers:
        k = str(l)
        j_ranks = sorted(r["layers"][k]["j_rank_final"] for r in per_prompt)
        l_ranks = sorted(r["layers"][k]["l_rank_final"] for r in per_prompt)
        agg[k] = {
            "j_agree_final": sum(r["layers"][k]["j_top1_eq_final"] for r in per_prompt) / n,
            "l_agree_final": sum(r["layers"][k]["l_top1_eq_final"] for r in per_prompt) / n,
            "j_median_rank_final": median(j_ranks),
            "l_median_rank_final": median(l_ranks),
            "j_better_frac": sum(
                r["layers"][k]["j_rank_final"] < r["layers"][k]["l_rank_final"] for r in per_prompt
            ) / n,
            "j_wordlike_top1": sum(word_like(r["layers"][k]["j_top5"][0]) for r in per_prompt) / n,
            "l_wordlike_top1": sum(word_like(r["layers"][k]["l_top5"][0]) for r in per_prompt) / n,
        }

    dominant = [
        l
        for l in layers
        if agg[str(l)]["j_median_rank_final"] < agg[str(l)]["l_median_rank_final"]
        and agg[str(l)]["j_better_frac"] >= 0.6
        and agg[str(l)]["j_agree_final"] >= 0.10
    ]
    runs, cur = [], []
    for l in layers:
        if l in dominant:
            if cur and l == cur[-1] + 1:
                cur.append(l)
            else:
                if cur:
                    runs.append(cur)
                cur = [l]
    if cur:
        runs.append(cur)
    long_runs = [r for r in runs if len(r) >= 3]
    band = max(long_runs, key=len) if long_runs else None

    if os.path.exists(args.multihop_json):
        items = json.load(open(args.multihop_json, encoding="utf-8"))["items"]
        if args.smoke:
            items = items[:2]
        mh = {str(l): {"hits10": 0, "hits1": 0, "n": 0} for l in layers}
        mh_l = {str(l): {"hits10": 0, "n": 0} for l in layers}
        for item in items:
            jl, _, _ = lens.apply(model, item["prompt"], layers=layers, positions=[-1])
            ll, _, _ = lens.apply(model, item["prompt"], layers=layers, positions=[-1], use_jacobian=False)
            for inter in item["intermediates"]:
                ids = tok.encode(" " + inter)
                if ids and ids[0] == tok.bos_token_id:
                    ids = ids[1:]
                if not ids:
                    continue
                tid = ids[0]
                for l in layers:
                    rj = rank_of(jl[l][0], tid)
                    rl = rank_of(ll[l][0], tid)
                    mh[str(l)]["n"] += 1
                    mh[str(l)]["hits10"] += int(rj <= 10)
                    mh[str(l)]["hits1"] += int(rj == 1)
                    mh_l[str(l)]["n"] += 1
                    mh_l[str(l)]["hits10"] += int(rl <= 10)
        for l in layers:
            k = str(l)
            denom = max(1, mh[k]["n"])
            agg[k]["mh_j_hit10"] = mh[k]["hits10"] / denom
            agg[k]["mh_j_hit1"] = mh[k]["hits1"] / denom
            agg[k]["mh_l_hit10"] = mh_l[k]["hits10"] / denom

    out = {
        "model": "gpt2",
        "model_revision": SMALL_MODEL_REVISION,
        "lens_sha256": lens_sha,
        "jlens_commit": JLENS_COMMIT,
        "smoke": bool(args.smoke),
        "dominant_layers": dominant,
        "runs": runs,
        "band": [band[0], band[-1]] if band else None,
        "verdict_h20": "SUPPORTED" if band else "REFUTED",
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "per_layer": agg,
        "per_prompt": per_prompt,
    }
    json.dump(out, open(os.path.join(args.out_dir, "small_census_results.json"), "w", encoding="utf-8"), indent=1)

    lines = [
        "# EXP_019 H20: GPT-2 Small Readout Band Census (EXP_012m Protocol)",
        "",
        "| L | J agree | LL agree | J med-rank | LL med-rank | J-better | J word | LL word | mh J@10 | mh LL@10 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for l in layers:
        a = agg[str(l)]
        lines.append(
            f"| {l} | {a['j_agree_final']:.2f} | {a['l_agree_final']:.2f} "
            f"| {a['j_median_rank_final']:.0f} | {a['l_median_rank_final']:.0f} "
            f"| {a['j_better_frac']:.2f} | {a['j_wordlike_top1']:.2f} "
            f"| {a['l_wordlike_top1']:.2f} | {a.get('mh_j_hit10', 0.0):.2f} "
            f"| {a.get('mh_l_hit10', 0.0):.2f} |"
        )
    lines += [
        "",
        f"Lens-dominant layers: {dominant}",
        f"Contiguous runs: {runs}",
        f"**Band: {f'[{band[0]}, {band[-1]}]' if band else 'NO COHERENT BAND'}**",
    ]
    open(os.path.join(args.out_dir, "small_census_table.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"[small-census] done in {out['wall_seconds']}s, band={out['band']}, verdict={out['verdict_h20']}", flush=True)


if __name__ == "__main__":
    main()
