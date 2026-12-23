"""Unified EXP_019 causal swap runner for base GPT-2 Small (H20b, H20c) and
base GPT-2 Medium (H20a report + disjoint country swaps).

Always evaluates BOTH Control A (`randdir`, norm-matched random directions)
AND co-headline Control B (`randnorm`, disturbance-size-matched random
directions) across 3 deterministic seeds per item, writing atomic CSV records
and provenance JSON.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import torch

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from common import (
    JLENS_COMMIT,
    SwapPlan,
    control_seed,
    lens_vectors,
    load_jlens,
    load_tl_model,
    positions,
    random_pair,
    rank_of,
    run_plan,
    sha256_file,
)

ALPHAS = [0.5, 1.0, 2.0]
SEEDS = [0, 1, 2]
CHUNK = 32


def layer_config(model_name: str, battery: str):
    if model_name == "gpt2":
        layers = list(range(3, 11))
        if battery == "country_disjoint":
            sets = [(l,) for l in layers] + [(6, 7, 8), (7, 8, 9)]
            modes = ["all"]
        elif battery == "twohop_rank1":
            sets = [(l,) for l in layers] + [(5, 6), (6, 7), (7, 8), (8, 9), (6, 7, 8), (7, 8, 9)]
            modes = ["all_no_bos", "from_mention", "answer_only"]
        else:
            sets = [(l,) for l in layers] + [(5, 6), (6, 7), (7, 8), (8, 9), (6, 7, 8), (7, 8, 9)]
            modes = ["all", "last"]
        return layers, sets, modes

    # gpt2-medium (24 layers, lens source layers 0..22)
    layers = list(range(6, 22))
    multi = [(10, 11), (12, 13), (14, 15), (16, 17), (12, 13, 14), (14, 15, 16), (16, 17, 18)]
    if battery == "country_disjoint":
        sets = [(l,) for l in layers] + [(12, 13, 14), (14, 15, 16), (16, 17, 18)]
        modes = ["all"]
    else:
        sets = [(l,) for l in layers] + multi
        modes = ["all", "last"]
    return layers, sets, modes


def arms():
    out = [("lens", -1)]
    out += [("randdir", s) for s in SEEDS]
    out += [("randnorm", s) for s in SEEDS]
    return out


def expand_units(battery: str, items: list) -> list:
    units = []
    for it in items:
        if battery == "country_disjoint":
            for f in it["funcs"]:
                if f["scoreable"]:
                    units.append(
                        dict(
                            it,
                            prompt=f["prompt"],
                            func=f["func"],
                            good_tok=f["target_answer_tok"],
                            bad_tok=f["clean_answer_tok"],
                        )
                    )
        elif battery == "twohop_rank1":
            units.append(
                dict(
                    it,
                    func="",
                    good_tok=it["target_answer_tok"],
                    bad_tok=it["clean_answer_tok"],
                )
            )
        else:
            units.append(
                dict(
                    it,
                    prompt=it["frame"],
                    func="",
                    good_tok=it["target_tok"],
                    bad_tok=it["source_tok"],
                )
            )
    return units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gpt2", "gpt2-medium"])
    ap.add_argument("--lens-path", required=True)
    ap.add_argument("--battery", required=True, choices=["report", "country_disjoint", "twohop_rank1"])
    ap.add_argument("--battery-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-units", type=int, default=0, help="Optional cap for smoke testing")
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    model, param_sha = load_tl_model(args.model)
    lens = load_jlens(args.lens_path)
    lens_sha = sha256_file(args.lens_path)
    d_model = int(model.cfg.d_model)

    # Readout sanity gate
    tk = model.to_tokens("The capital of France is the city of")
    with torch.no_grad():
        full = model(tk)[0, -1].float()
        r = model(tk, return_type=None, stop_at_layer=model.cfg.n_layers)
        cheap = model.unembed(model.ln_final(r[:, -1:, :]))[0, 0].float()
    assert (full - cheap).abs().max().item() < 1e-3, "readout path mismatch"

    items = json.load(open(args.battery_json, encoding="utf-8"))
    units = expand_units(args.battery, items)
    if not units:
        raise RuntimeError(f"Battery {args.battery} in {args.battery_json} has zero scoreable units")
    if args.max_units > 0:
        units = units[: args.max_units]
    layers, sets, modes = layer_config(args.model, args.battery)

    tag = args.model.replace("-", "_")
    final_csv = os.path.join(args.out_dir, f"records_{args.battery}_{tag}.csv")
    partial_csv = final_csv + ".partial"
    conds_per_unit = len(sets) * len(ALPHAS) * len(modes) * len(arms())
    n_done = 0

    with open(partial_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "item_id", "func", "split", "layers", "alpha", "posmode",
            "arm", "seed", "good_rank", "bad_rank", "argmax_tok",
            "in_top5", "is_top1", "beats_bad", "patch_norm", "top5_ids",
        ])
        for ui, u in enumerate(units):
            toks = model.to_tokens(u["prompt"])
            T = int(toks.shape[1])
            mention = int(u.get("first_mention_pos", 1))
            V_lens, V_rand = {}, {}
            for l in layers:
                W = lens_vectors(lens, model, l, [u["source_tok"], u["target_tok"]])
                V_lens[l] = W
                for sd in SEEDS:
                    V_rand[(l, sd)] = random_pair(W[:, 0], W[:, 1], control_seed(u["item_id"], l, sd))

            conds = [(ls, a, m, arm, sd) for ls in sets for a in ALPHAS for m in modes for arm, sd in arms()]
            for c0 in range(0, len(conds), CHUNK):
                chunk = conds[c0 : c0 + CHUNK]
                plan = SwapPlan(T, layers, d_model=d_model)
                for ls, a, m, arm, sd in chunk:
                    pos = positions(m, T, mention)
                    Vl = {l: V_lens[l] for l in ls}
                    Vu = Vl if arm == "lens" else {l: V_rand[(l, sd)] for l in ls}
                    plan.add(Vu, Vl, a, pos, arm == "randnorm")
                plan.build()
                lp = run_plan(model, toks, plan)
                top5 = torch.topk(lp, 5, dim=-1).indices
                am = lp.argmax(dim=-1)
                for bi, (ls, a, m, arm, sd) in enumerate(chunk):
                    g, b = u["good_tok"], u["bad_tok"]
                    gr = rank_of(lp[bi], g)
                    br = rank_of(lp[bi], b)
                    w.writerow([
                        u["item_id"], u.get("func", ""), u["split"],
                        "-".join(map(str, ls)), a, m, arm, sd, gr, br,
                        int(am[bi]), int(g in top5[bi]), int(am[bi] == g),
                        int(gr < br), round(float(plan.change_sq[bi].sqrt()), 4),
                        " ".join(str(int(t)) for t in top5[bi]),
                    ])
                n_done += len(chunk)

            if ui % 5 == 0 or ui == len(units) - 1:
                el = time.perf_counter() - t0
                print(
                    f"[{args.model}:{args.battery}] unit {ui+1}/{len(units)} "
                    f"conds={n_done}/{len(units)*conds_per_unit} elapsed={el/60:.1f}m",
                    flush=True,
                )

    expected = len(units) * conds_per_unit
    if n_done != expected:
        raise RuntimeError(f"Expected {expected} rows, wrote {n_done}")
    os.replace(partial_csv, final_csv)

    prov = dict(
        model=args.model,
        d_model=d_model,
        model_param_sha256=param_sha,
        lens_sha256=lens_sha,
        jlens_commit=JLENS_COMMIT,
        battery=args.battery,
        n_units=len(units),
        n_conditions=n_done,
        alphas=ALPHAS,
        seeds=SEEDS,
        wall_seconds=round(time.perf_counter() - t0, 1),
    )
    with open(os.path.join(args.out_dir, f"provenance_{args.battery}_{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(prov, fh, indent=2)
    print(f"[{args.model}:{args.battery}] DONE {n_done} rows in {prov['wall_seconds']/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
