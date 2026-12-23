"""Deterministic unit tests for EXP_019 J-space close-out machinery.

Runs completely offline with tiny synthetic tensors (zero model downloads) so
every core mathematical, sharding, disjointness, and statistical invariant is
locked down before cloud compute executes.
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

EXP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)


class TestSwapEngine(unittest.TestCase):
    def test_swap_general_d_model_small_and_medium(self):
        from common import SwapPlan, pinv2, random_pair

        for d_model in (768, 1024):
            g = torch.Generator().manual_seed(1234 + d_model)
            v_s = torch.randn(d_model, generator=g)
            v_t = torch.randn(d_model, generator=g)
            V_lens = torch.stack([v_s, v_t], dim=1)
            V_rand = random_pair(v_s, v_t, seed=99)

            self.assertEqual(tuple(V_rand.shape), (d_model, 2))
            self.assertAlmostEqual(float(V_rand[:, 0].norm()), float(v_s.norm()), places=4)
            self.assertAlmostEqual(float(V_rand[:, 1].norm()), float(v_t.norm()), places=4)

            plan = SwapPlan(n_tokens=5, layers=[2], d_model=d_model)
            plan.add({2: V_lens}, {2: V_lens}, alpha=1.0, positions=[1, 4], rescale=False)
            plan.add({2: V_rand}, {2: V_lens}, alpha=1.0, positions=[1, 4], rescale=False)
            plan.add({2: V_rand}, {2: V_lens}, alpha=1.0, positions=[1, 4], rescale=True)
            plan.build()

            h = torch.randn(1, 5, d_model, generator=g).repeat(3, 1, 1)
            hook_fn = plan.hooks()[0][1]
            out = hook_fn(h, None)

            # Unpatched positions must be bit-identical
            self.assertTrue(torch.allclose(out[:, 0, :], h[:, 0, :], atol=1e-6))
            self.assertTrue(torch.allclose(out[:, 2, :], h[:, 2, :], atol=1e-6))

            # Lens swap exchanges coordinates c[0] <-> c[1] at patched positions
            P = pinv2(V_lens.unsqueeze(0))[0]
            c_before = P @ h[0, 1]
            c_after = P @ out[0, 1]
            self.assertAlmostEqual(float(c_after[0]), float(c_before[1]), places=3)
            self.assertAlmostEqual(float(c_after[1]), float(c_before[0]), places=3)

            # Control B (randnorm) must match lens disturbance norm to high precision
            lens_norm = float(plan.change_sq[0].sqrt())
            ctrl_b_norm = float(plan.change_sq[2].sqrt())
            self.assertGreater(lens_norm, 0.0)
            self.assertAlmostEqual(ctrl_b_norm, lens_norm, delta=1e-3 * lens_norm)


class TestShardMerge(unittest.TestCase):
    def test_weighted_merge_exact_and_rejects_gaps(self):
        from common import merge_jacobian_shards

        g = torch.Generator().manual_seed(7)
        # Simulate 4 shards with unequal valid-position weights
        shards = []
        weights = [1100, 1085, 1110, 1092]
        true_sum = [torch.zeros(16, 16) for _ in range(3)]
        total_w = sum(weights)
        for k, w in enumerate(weights):
            jacs = [torch.randn(16, 16, generator=g) for _ in range(3)]
            for l in range(3):
                true_sum[l] += jacs[l] * w
            shards.append({
                "shard_index": k,
                "start": k * 25,
                "end": (k + 1) * 25,
                "n_valid_positions": w,
                "jacobians": jacs,
            })

        merged = merge_jacobian_shards(shards, expected_total_prompts=100)
        self.assertEqual(len(merged), 3)
        for l in range(3):
            expected = true_sum[l] / total_w
            self.assertTrue(torch.allclose(merged[l], expected, atol=1e-6))

        # Gap detection
        bad = [s for s in shards if s["shard_index"] != 2]
        with self.assertRaises(ValueError):
            merge_jacobian_shards(bad, expected_total_prompts=100)

        # Overlap detection
        overlap = list(shards)
        overlap[1] = dict(overlap[1], start=20)
        with self.assertRaises(ValueError):
            merge_jacobian_shards(overlap, expected_total_prompts=100)


class TestDisjointBatteries(unittest.TestCase):
    def test_disjoint_country_pairs_strict_invariants(self):
        from build_upgraded_batteries import COUNTRY_CATALOG, build_disjoint_country_pairs

        # Create synthetic clean pilot passing all catalog countries with distinct answers
        fake_clean = {}
        for c, ans in COUNTRY_CATALOG.items():
            fake_clean[c] = {
                "country_tok": abs(hash(c)) % 40000 + 100,
                "funcs": {
                    f: {
                        "clean_rank": 1,
                        "clean_top5": [ans[f], " other1", " other2", " other3", " other4"],
                        "clean_answer_tok": abs(hash(ans[f])) % 40000 + 100,
                    }
                    for f in ("capital", "language", "continent")
                },
            }

        pairs = build_disjoint_country_pairs(fake_clean, min_scoreable=2, max_clean_rank=3)
        self.assertGreaterEqual(len(pairs), 16)

        tuning = [p for p in pairs if p["split"] == "tuning"]
        heldout = [p for p in pairs if p["split"] == "heldout"]
        self.assertGreaterEqual(len(heldout), 8)

        # Hard invariant 1: no country repeated anywhere in heldout
        ho_countries = []
        for p in heldout:
            ho_countries.extend([p["source"], p["target"]])
        self.assertEqual(len(ho_countries), len(set(ho_countries)))

        # Hard invariant 2: zero overlap between tuning and heldout countries
        tu_countries = set()
        for p in tuning:
            tu_countries.update([p["source"], p["target"]])
        self.assertTrue(tu_countries.isdisjoint(set(ho_countries)))

        # Hard invariant 3: every scoreable func excludes target from clean top 5
        for p in pairs:
            scoreable = [f for f in p["funcs"] if f["scoreable"]]
            self.assertGreaterEqual(len(scoreable), 2)
            for f in scoreable:
                self.assertNotIn(f["target_answer"], f["clean_top5"])

    def test_twohop_rank1_and_concept_disjoint_split(self):
        from build_upgraded_batteries import TWO_HOP_CANDIDATES, partition_disjoint_twohop

        self.assertGreaterEqual(len(TWO_HOP_CANDIDATES), 100)

        # Simulate clean pilot where 90 items pass strict rank-1 and 10 fail (rank 2)
        piloted = []
        for idx, cand in enumerate(TWO_HOP_CANDIDATES):
            piloted.append(dict(
                cand,
                source_tok=1000 + idx * 2,
                target_tok=1001 + idx * 2,
                clean_answer_tok=5000 + idx * 2,
                target_answer_tok=5001 + idx * 2,
                first_mention_pos=3,
                clean_answer_rank=1 if idx < 95 else 2,
                clean_alt_rank=250 if idx != 3 else 5,
            ))

        selected = partition_disjoint_twohop(piloted, require_rank1=True, min_alt_rank=11)
        # Rank-2 items and clean_alt_rank <= 10 items must be rejected
        for it in selected:
            self.assertEqual(it["clean_answer_rank"], 1)
            self.assertGreater(it["clean_alt_rank"], 10)

        tu = [x for x in selected if x["split"] == "tuning"]
        ho = [x for x in selected if x["split"] == "heldout"]
        self.assertGreaterEqual(len(ho), 40)

        tu_concepts = {c.strip().lower() for x in tu for c in (x["source"], x["target"])}
        ho_concepts = {c.strip().lower() for x in ho for c in (x["source"], x["target"])}
        self.assertTrue(tu_concepts.isdisjoint(ho_concepts))


class TestStatisticsAndSummary(unittest.TestCase):
    def test_exact_independent_permutation_pvalue(self):
        from summarize_closeout import exact_within_item_permutation_p

        # 10 independent items: lens succeeds on all 10, 3 control draws all fail
        # Under exchangeability of 4 draws per item (1 lens + 3 control), P(10/10) = (1/4)^10
        p = exact_within_item_permutation_p(
            lens_outcomes=[1] * 10,
            ctrl_outcomes=[[0, 0, 0] for _ in range(10)],
        )
        self.assertAlmostEqual(p, 0.25 ** 10, places=9)

        # All zeros -> p = 1.0
        p_null = exact_within_item_permutation_p(
            lens_outcomes=[0] * 8,
            ctrl_outcomes=[[0, 0, 0] for _ in range(8)],
        )
        self.assertAlmostEqual(p_null, 1.0, places=9)

    def test_summary_markdown_includes_control_b_coheadline(self):
        from summarize_closeout import render_markdown_summary

        md = render_markdown_summary({
            "small_census": {
                "band": None,
                "dominant_layers": [],
                "verdict": "REFUTED",
                "n_prompts": 50,
            },
            "medium_swaps": {
                "h17": {
                    "lens_rate": 0.65, "lens_n": "13/20",
                    "ctrl_a_rate": 0.0, "ctrl_a_n": "0/40",
                    "ctrl_b_rate": 0.025, "ctrl_b_n": "1/40",
                    "p_vs_a": 0.0001, "p_vs_b": 0.0002,
                    "lens_norm": 42.1, "ctrl_a_norm": 9.8, "ctrl_b_norm": 42.1,
                },
                "h17a": {
                    "lens_rate": 0.60, "lens_n": "6/10",
                    "ctrl_a_rate": 0.0, "ctrl_a_n": "0/20",
                    "ctrl_b_rate": 0.0, "ctrl_b_n": "0/20",
                    "p_vs_a": 0.001, "p_vs_b": 0.001,
                    "lens_norm": 39.4, "ctrl_a_norm": 8.2, "ctrl_b_norm": 39.4,
                },
                "verdict": "SUPPORTED",
            },
        })
        self.assertIn("Control A", md)
        self.assertIn("Control B", md)
        self.assertIn("42.1", md)
        self.assertNotIn("\u2014", md)


if __name__ == "__main__":
    unittest.main()
