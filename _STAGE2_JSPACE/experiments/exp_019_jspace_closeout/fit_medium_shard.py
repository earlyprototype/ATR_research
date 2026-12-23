"""Step 1b (cloud sharded fit): Fit one shard of the deterministic 100-prompt
WikiText-103 Jacobian lens for GPT-2 Medium (or Small parity run).

Splitting 100 prompts across 4 parallel GitHub Actions runners (25 prompts each)
completes in roughly 1.5 to 2 hours wall clock, well under the 6-hour per-job cap,
and records exact valid-position weights so `merge_medium_shards.py` reconstructs
the exact full-corpus mean Jacobian.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import torch
import transformers
import jlens

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from common import JLENS_COMMIT, count_valid_positions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium", choices=["gpt2", "gpt2-medium"])
    ap.add_argument("--total-prompts", type=int, default=100)
    ap.add_argument("--shard-index", type=int, required=True)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--dim-batch", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=128)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f"shard-index {args.shard_index} out of range [0, {args.num_shards})")

    os.makedirs(args.out_dir, exist_ok=True)
    jlens.configure_logging(level=logging.INFO)

    from jlens.examples import load_wikitext_prompts

    all_prompts = load_wikitext_prompts(n=max(160, args.total_prompts), min_chars=600)[: args.total_prompts]
    per_shard = args.total_prompts // args.num_shards
    rem = args.total_prompts % args.num_shards
    start = args.shard_index * per_shard + min(args.shard_index, rem)
    end = start + per_shard + (1 if args.shard_index < rem else 0)
    shard_prompts = all_prompts[start:end]

    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    hf = transformers.AutoModelForCausalLM.from_pretrained(args.model)
    model = jlens.from_hf(hf, tok)
    n_valid = count_valid_positions(tok, shard_prompts, max_seq_len=args.max_seq_len, skip_first=16)

    t0 = time.perf_counter()
    ckpt = os.path.join(args.out_dir, f"shard_{args.shard_index}.ckpt.pt")
    lens = jlens.fit(
        model,
        shard_prompts,
        dim_batch=args.dim_batch,
        max_seq_len=args.max_seq_len,
        checkpoint_path=ckpt,
        checkpoint_every=5,
    )
    wall = time.perf_counter() - t0

    lens_file = os.path.join(args.out_dir, f"shard_{args.shard_index}.pt")
    lens.save(lens_file)
    meta = {
        "model": args.model,
        "jlens_commit": JLENS_COMMIT,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "total_prompts": args.total_prompts,
        "start": start,
        "end": end,
        "n_prompts": len(shard_prompts),
        "n_valid_positions": n_valid,
        "max_seq_len": args.max_seq_len,
        "dim_batch": args.dim_batch,
        "wall_seconds": round(wall, 1),
        "lens_file": os.path.basename(lens_file),
    }
    meta_file = os.path.join(args.out_dir, f"shard_{args.shard_index}_meta.json")
    with open(meta_file, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(
        f"[fit-shard] shard {args.shard_index}/{args.num_shards} [{start},{end}) "
        f"valid_pos={n_valid} wall={wall/60:.1f}m -> {lens_file}",
        flush=True,
    )


if __name__ == "__main__":
    main()
