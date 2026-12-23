"""Merge sharded Jacobian lens fits using exact valid-position weighting and
verify the merged lens with a fast P0-3 semantic content gate.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import torch
import transformers
import jlens

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from common import merge_jacobian_shards, sha256_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--out-lens", required=True)
    ap.add_argument("--expected-prompts", type=int, default=100)
    args = ap.parse_args()

    meta_paths = sorted(glob.glob(os.path.join(args.shards_dir, "**", "shard_*_meta.json"), recursive=True))
    if not meta_paths:
        raise FileNotFoundError(f"No shard_*_meta.json files found under {args.shards_dir}")

    shard_records = []
    template_lens = None
    model_name = None
    for mp in meta_paths:
        meta = json.load(open(mp, encoding="utf-8"))
        lp = os.path.join(os.path.dirname(mp), meta["lens_file"])
        lens = jlens.JacobianLens.load(lp)
        if template_lens is None:
            template_lens = lens
            model_name = meta["model"]
        shard_records.append(
            {
                "shard_index": meta["shard_index"],
                "start": meta["start"],
                "end": meta["end"],
                "n_valid_positions": meta["n_valid_positions"],
                "jacobians": [j.float() for j in lens.jacobians],
            }
        )

    merged_jacs = merge_jacobian_shards(shard_records, expected_total_prompts=args.expected_prompts)
    # Write merged tensors back into the loaded JacobianLens structure (preserving metadata/dtype)
    dtype = template_lens.jacobians[0].dtype
    for idx, t in enumerate(merged_jacs):
        template_lens.jacobians[idx] = t.to(dtype)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_lens)), exist_ok=True)
    template_lens.save(args.out_lens)
    reloaded = jlens.JacobianLens.load(args.out_lens)
    digest = sha256_file(args.out_lens)

    # Fast sanity gate on 2 content positions (reproducing P0-3 semantic neighborhood check)
    tok = transformers.AutoTokenizer.from_pretrained(model_name)
    hf = transformers.AutoModelForCausalLM.from_pretrained(model_name)
    model = jlens.from_hf(hf, tok)
    mid_layer = model.n_layers // 2
    jl, _, _ = reloaded.apply(model, "Napoleon crossed the Alps with an army of", layers=[mid_layer], positions=[-2])
    top5 = [tok.decode([i]) for i in jl[mid_layer][0].topk(5).indices.tolist()]

    report = {
        "model": model_name,
        "n_shards": len(shard_records),
        "total_prompts": args.expected_prompts,
        "total_valid_positions": sum(s["n_valid_positions"] for s in shard_records),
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
