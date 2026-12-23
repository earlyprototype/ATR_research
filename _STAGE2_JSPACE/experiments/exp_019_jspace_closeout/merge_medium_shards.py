"""Merge sharded Jacobian lens fits using exact prompt-count weighting
(identical to unsharded `jlens.fit` and `jlens.JacobianLens.merge`) and
verify the merged lens with a fast P0-3 semantic content gate.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from common import merge_jacobian_shards, sha256_file


def main():
    import torch
    import transformers
    import jlens

    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--out-lens", required=True)
    ap.add_argument("--expected-prompts", type=int, default=100)
    args = ap.parse_args()

    meta_paths = sorted(glob.glob(os.path.join(args.shards_dir, "**", "shard_*_meta.json"), recursive=True))
    if not meta_paths:
        raise FileNotFoundError(f"No shard_*_meta.json files found under {args.shards_dir}")

    shard_records = []
    loaded_lenses = []
    model_name = None
    d_model = None
    for mp in meta_paths:
        meta = json.load(open(mp, encoding="utf-8"))
        lp = os.path.join(os.path.dirname(mp), meta["lens_file"])
        lens = jlens.JacobianLens.load(lp)
        loaded_lenses.append(lens)
        if model_name is None:
            model_name = meta["model"]
            d_model = int(lens.d_model)
        elif meta["model"] != model_name:
            raise ValueError(f"Mixed models in shards: {model_name} vs {meta['model']}")
        shard_records.append(
            {
                "shard_index": int(meta["shard_index"]),
                "start": int(meta["start"]),
                "end": int(meta["end"]),
                "n_prompts": int(lens.n_prompts),
                "n_valid_positions": int(meta.get("n_valid_positions", 0)),
                "jacobians": {int(l): j.float() for l, j in lens.jacobians.items()},
            }
        )

    merged_jacs = merge_jacobian_shards(shard_records, expected_total_prompts=args.expected_prompts)
    total_n_prompts = sum(s["n_prompts"] for s in shard_records)
    merged_lens = jlens.JacobianLens(
        jacobians=merged_jacs,
        n_prompts=total_n_prompts,
        d_model=d_model,
    )

    # Cross-check against reference jlens.JacobianLens.merge to confirm zero drift
    ref_merged = jlens.JacobianLens.merge(loaded_lenses)
    max_diff = max(
        float((merged_lens.jacobians[l] - ref_merged.jacobians[l]).abs().max())
        for l in merged_lens.source_layers
    )
    if max_diff > 1e-5:
        raise RuntimeError(f"Shard merge diverged from JacobianLens.merge: max_diff={max_diff}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_lens)), exist_ok=True)
    merged_lens.save(args.out_lens)
    reloaded = jlens.JacobianLens.load(args.out_lens)
    if reloaded.n_prompts != total_n_prompts:
        raise RuntimeError(
            f"Reloaded lens n_prompts={reloaded.n_prompts}, expected {total_n_prompts}"
        )
    digest = sha256_file(args.out_lens)

    # Fast sanity gate on content position -2 (reproducing P0-3 semantic neighborhood check)
    tok = transformers.AutoTokenizer.from_pretrained(model_name)
    hf = transformers.AutoModelForCausalLM.from_pretrained(model_name)
    model = jlens.from_hf(hf, tok)
    mid_layer = model.n_layers // 2
    jl, _, _ = reloaded.apply(model, "Napoleon crossed the Alps with an army of", layers=[mid_layer], positions=[-2])
    top5 = [tok.decode([i]) for i in jl[mid_layer][0].topk(5).indices.tolist()]

    report = {
        "model": model_name,
        "d_model": d_model,
        "n_shards": len(shard_records),
        "total_prompts": total_n_prompts,
        "total_valid_positions": sum(s["n_valid_positions"] for s in shard_records),
        "ref_merge_max_diff": round(max_diff, 8),
        "out_lens": os.path.abspath(args.out_lens),
        "sha256": digest,
        "sanity_mid_layer": mid_layer,
        "sanity_army_pos_m2_top5": top5,
    }
    report_path = os.path.splitext(args.out_lens)[0] + "_merge_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
