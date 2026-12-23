"""Exact independent permutation statistics and co-headline Control B summary
generator for EXP_019.

Every summary table reports Control A (norm-matched random directions) AND
Control B (disturbance-size-matched random directions) side by side alongside
measured Euclidean patch norms, generated programmatically from JSON/CSV runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from statistics import median
from typing import Dict, List, Sequence, Tuple


def exact_within_item_permutation_p(
    lens_outcomes: Sequence[int],
    ctrl_outcomes: Sequence[Sequence[int]],
) -> float:
    """Exact one-sided permutation p-value P(S_null >= S_obs) across independent items.

    Within each independent item i, the lens draw and K control draws are
    exchangeable under the null hypothesis. If item i has m_i successes across
    (1 + K) total draws, assigning one draw uniformly at random to the lens
    yields Bernoulli(p_i = m_i / (1 + K)). Exact convolution computes the tail
    probability without Monte Carlo error.
    """
    if len(lens_outcomes) != len(ctrl_outcomes):
        raise ValueError("lens_outcomes and ctrl_outcomes must have equal length")
    n = len(lens_outcomes)
    if n == 0:
        return 1.0
    obs = sum(int(bool(x)) for x in lens_outcomes)
    if obs == 0:
        return 1.0

    # dp[s] = probability of obtaining exactly s lens successes under the null
    dp = [1.0]
    for y_l, y_cs in zip(lens_outcomes, ctrl_outcomes):
        total_draws = 1 + len(y_cs)
        m_i = int(bool(y_l)) + sum(int(bool(c)) for c in y_cs)
        p_i = m_i / float(total_draws)
        nxt = [0.0] * (len(dp) + 1)
        for s, prob in enumerate(dp):
            nxt[s] += prob * (1.0 - p_i)
            nxt[s + 1] += prob * p_i
        dp = nxt

    return float(sum(dp[obs:]))


def score_records_csv(
    csv_path: str,
    mode: str,
) -> dict:
    """Select best setting strictly on tuning half and score held-out half.

    mode:
      - 'report': unit-level in_top5 (H17 / H20a report)
      - 'country': pair-level >=2 scoreable functions in_top5 (H20a country / H20b)
      - 'twohop': item-level is_top1 (H20c)
    """
    rows = []
    with open(csv_path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    if not rows:
        return {"error": f"No rows in {csv_path}"}

    # Group by setting = (layers, alpha, posmode)
    by_setting: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
    for r in rows:
        by_setting[(r["layers"], r["alpha"], r["posmode"])].append(r)

    def eval_split(s_rows: List[dict], split: str):
        sub = [r for r in s_rows if r["split"] == split]
        if mode == "country":
            # Aggregate per (item_id, arm, seed) -> >= 2 functions with in_top5 == 1
            by_pair_arm: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
            for r in sub:
                by_pair_arm[(r["item_id"], r["arm"], r["seed"])].append(r)
            item_ids = sorted({r["item_id"] for r in sub})
            lens_y, ca_y, cb_y = [], [], []
            lens_norms, ca_norms, cb_norms = [], [], []
            for iid in item_ids:
                l_rows = by_pair_arm.get((iid, "lens", "-1"), [])
                lens_y.append(int(sum(int(x["in_top5"]) for x in l_rows) >= 2))
                lens_norms.extend(float(x["patch_norm"]) for x in l_rows)

                seeds_a = sorted({r["seed"] for r in sub if r["item_id"] == iid and r["arm"] == "randdir"})
                seeds_b = sorted({r["seed"] for r in sub if r["item_id"] == iid and r["arm"] == "randnorm"})
                ca_row = []
                for sd in seeds_a:
                    c_rows = by_pair_arm[(iid, "randdir", sd)]
                    ca_row.append(int(sum(int(x["in_top5"]) for x in c_rows) >= 2))
                    ca_norms.extend(float(x["patch_norm"]) for x in c_rows)
                cb_row = []
                for sd in seeds_b:
                    c_rows = by_pair_arm[(iid, "randnorm", sd)]
                    cb_row.append(int(sum(int(x["in_top5"]) for x in c_rows) >= 2))
                    cb_norms.extend(float(x["patch_norm"]) for x in c_rows)
                ca_y.append(ca_row)
                cb_y.append(cb_row)
        else:
            metric = "in_top5" if mode == "report" else "is_top1"
            item_ids = sorted({r["item_id"] for r in sub})
            by_key = {(r["item_id"], r["arm"], r["seed"]): r for r in sub}
            lens_y, ca_y, cb_y = [], [], []
            lens_norms, ca_norms, cb_norms = [], [], []
            for iid in item_ids:
                lr = by_key[(iid, "lens", "-1")]
                lens_y.append(int(lr[metric]))
                lens_norms.append(float(lr["patch_norm"]))
                seeds_a = sorted({r["seed"] for r in sub if r["item_id"] == iid and r["arm"] == "randdir"})
                seeds_b = sorted({r["seed"] for r in sub if r["item_id"] == iid and r["arm"] == "randnorm"})
                ca_y.append([int(by_key[(iid, "randdir", sd)][metric]) for sd in seeds_a])
                cb_y.append([int(by_key[(iid, "randnorm", sd)][metric]) for sd in seeds_b])
                ca_norms.extend(float(by_key[(iid, "randdir", sd)]["patch_norm"]) for sd in seeds_a)
                cb_norms.extend(float(by_key[(iid, "randnorm", sd)]["patch_norm"]) for sd in seeds_b)

        n_l = len(lens_y)
        n_ca = sum(len(x) for x in ca_y)
        n_cb = sum(len(x) for x in cb_y)
        s_l = sum(lens_y)
        s_ca = sum(sum(x) for x in ca_y)
        s_cb = sum(sum(x) for x in cb_y)
        return dict(
            n_items=n_l,
            lens_rate=s_l / n_l if n_l else 0.0,
            lens_n=f"{s_l}/{n_l}",
            ctrl_a_rate=s_ca / n_ca if n_ca else 0.0,
            ctrl_a_n=f"{s_ca}/{n_ca}",
            ctrl_b_rate=s_cb / n_cb if n_cb else 0.0,
            ctrl_b_n=f"{s_cb}/{n_cb}",
            p_vs_a=exact_within_item_permutation_p(lens_y, ca_y),
            p_vs_b=exact_within_item_permutation_p(lens_y, cb_y),
            lens_norm=round(median(lens_norms), 2) if lens_norms else 0.0,
            ctrl_a_norm=round(median(ca_norms), 2) if ca_norms else 0.0,
            ctrl_b_norm=round(median(cb_norms), 2) if cb_norms else 0.0,
        )

    # Choose best setting on tuning half (highest lens_rate - max(ctrl_a, ctrl_b))
    best_setting = None
    best_key = (-999.0, -999.0)
    for setting, s_rows in sorted(by_setting.items()):
        tu = eval_split(s_rows, "tuning")
        margin = tu["lens_rate"] - max(tu["ctrl_a_rate"], tu["ctrl_b_rate"])
        key = (margin, tu["lens_rate"])
        if key > best_key:
            best_key = key
            best_setting = setting

    assert best_setting is not None
    ho = eval_split(by_setting[best_setting], "heldout")
    ho["selected_setting"] = {
        "layers": best_setting[0],
        "alpha": float(best_setting[1]),
        "posmode": best_setting[2],
    }
    return ho


def render_markdown_summary(payload: dict) -> str:
    """Render clean plain-English Markdown tables with co-headline Control B."""
    lines = [
        "# EXP_019 J-Space Close-Out Summary",
        "",
        "Generated programmatically from committed run artifacts. Every swap table "
        "reports Control A (norm-matched random directions) and Control B "
        "(disturbance-size-matched random directions) side by side with median "
        "measured residual-stream patch norms.",
        "",
    ]

    if "small_census" in payload and payload["small_census"]:
        sc = payload["small_census"]
        lines += [
            "## H20: GPT-2 Small Readout Band Census (EXP_012m Protocol)",
            "",
            f"- Prompts evaluated: {sc.get('n_prompts', 50)} held-out prompts at final position.",
            f"- Lens-dominant layers: {sc.get('dominant_layers', [])}.",
            f"- Contiguous band (length at least 3): {sc.get('band') or 'NO COHERENT BAND'}.",
            f"- **Verdict (H20): {sc.get('verdict', 'PENDING')}**.",
            "",
        ]

    def append_swap_table(title: str, rows: List[Tuple[str, dict]], verdict: str):
        lines.extend([
            f"## {title}",
            "",
            "| Battery | Lens (held-out) | Control A (norm-matched) | Control B (size-matched) | Exact p vs A | Exact p vs B | Median norm (Lens / A / B) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for label, d in rows:
            lines.append(
                f"| {label} | {d['lens_rate']*100:.1f}% ({d['lens_n']}) "
                f"| {d['ctrl_a_rate']*100:.1f}% ({d['ctrl_a_n']}) "
                f"| {d['ctrl_b_rate']*100:.1f}% ({d['ctrl_b_n']}) "
                f"| {d['p_vs_a']:.4g} | {d['p_vs_b']:.4g} "
                f"| {d['lens_norm']:.1f} / {d['ctrl_a_norm']:.1f} / {d['ctrl_b_norm']:.1f} |"
            )
        lines.extend(["", f"**Verdict: {verdict}**.", ""])

    if "medium_swaps" in payload and payload["medium_swaps"]:
        ms = payload["medium_swaps"]
        swap_rows = []
        if "h17" in ms:
            swap_rows.append(("Report swap (Medium)", ms["h17"]))
        if "h17a" in ms:
            swap_rows.append(("Country swap (Medium)", ms["h17a"]))
        if swap_rows:
            append_swap_table("H20a: GPT-2 Medium Causal Swaps", swap_rows, ms.get("verdict", "PENDING"))

    if "small_upgraded" in payload and payload["small_upgraded"]:
        su = payload["small_upgraded"]
        if "h20b" in su:
            append_swap_table(
                "H20b: Strictly Disjoint Multi-Question Country Swaps (GPT-2 Small)",
                [("Disjoint country pairs", su["h20b"])],
                su.get("verdict_h20b", "PENDING"),
            )
        if "h20c" in su:
            append_swap_table(
                "H20c: Scaled Rank-1 Two-Step Surgery (GPT-2 Small)",
                [("Disjoint rank-1 two-hop", su["h20c"])],
                su.get("verdict_h20c", "PENDING"),
            )

    return "\n".join(lines).strip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    payload: dict = {}
    sc_path = os.path.join(args.in_dir, "small_census_results.json")
    if os.path.exists(sc_path):
        raw = json.load(open(sc_path, encoding="utf-8"))
        payload["small_census"] = {
            "n_prompts": len(raw.get("per_prompt", [])),
            "dominant_layers": raw.get("dominant_layers", []),
            "band": raw.get("band"),
            "verdict": "SUPPORTED" if raw.get("band") else "REFUTED",
        }

    med_rep = os.path.join(args.in_dir, "records_report_gpt2_medium.csv")
    med_cnt = os.path.join(args.in_dir, "records_country_disjoint_gpt2_medium.csv")
    if os.path.exists(med_rep) or os.path.exists(med_cnt):
        ms: dict = {}
        ok_r = False
        ok_c = False
        if os.path.exists(med_rep):
            ms["h17"] = score_records_csv(med_rep, "report")
            ok_r = (
                ms["h17"]["lens_rate"] >= 0.50
                and ms["h17"]["ctrl_a_rate"] <= 0.10
                and ms["h17"]["ctrl_b_rate"] <= 0.10
            )
        if os.path.exists(med_cnt):
            ms["h17a"] = score_records_csv(med_cnt, "country")
            ok_c = (
                ms["h17a"]["lens_rate"] >= 0.50
                and ms["h17a"]["ctrl_a_rate"] <= 0.10
                and ms["h17a"]["ctrl_b_rate"] <= 0.10
            )
        ms["verdict"] = "SUPPORTED" if (ok_r and ok_c) else ("PARTIAL" if (ok_r or ok_c) else "REFUTED")
        payload["medium_swaps"] = ms

    sm_cnt = os.path.join(args.in_dir, "records_country_disjoint_gpt2.csv")
    sm_two = os.path.join(args.in_dir, "records_twohop_rank1_gpt2.csv")
    if os.path.exists(sm_cnt) or os.path.exists(sm_two):
        su: dict = {}
        if os.path.exists(sm_cnt):
            r = score_records_csv(sm_cnt, "country")
            su["h20b"] = r
            su["verdict_h20b"] = (
                "SUPPORTED"
                if (
                    r["lens_rate"] >= 0.50
                    and r["ctrl_a_rate"] <= 0.10
                    and r["ctrl_b_rate"] <= 0.10
                    and r["p_vs_a"] < 0.01
                    and r["p_vs_b"] < 0.01
                )
                else "REFUTED"
            )
        if os.path.exists(sm_two):
            r = score_records_csv(sm_two, "twohop")
            su["h20c"] = r
            su["verdict_h20c"] = (
                "SUPPORTED"
                if (
                    r["lens_rate"] > max(r["ctrl_a_rate"], r["ctrl_b_rate"])
                    and r["p_vs_a"] < 0.01
                    and r["p_vs_b"] < 0.01
                )
                else "REFUTED"
            )
        payload["small_upgraded"] = su

    md = render_markdown_summary(payload)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as fh:
        fh.write(md)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(md)


if __name__ == "__main__":
    main()
