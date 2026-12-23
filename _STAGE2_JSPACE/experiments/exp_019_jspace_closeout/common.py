"""Shared core machinery for EXP_019: J-space close-out benchmark.

Supports arbitrary residual-stream widths (768 for GPT-2 Small, 1,024 for
GPT-2 Medium) without duplicating intervention math, provides exact
valid-position-weighted shard merging for cloud-fitted Jacobian lenses, and
verifies the Neuronpedia GPT-2 Small lens by SHA-256 digest before use.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
import zlib
from typing import Dict, List, Sequence, Tuple

import torch

JLENS_COMMIT = "581d398613e5602a5af361e1c34d3a92ea82ba8e"
SMALL_LENS_URL = (
    "https://huggingface.co/neuronpedia/jacobian-lens/resolve/main/"
    "gpt2-small/jlens/Salesforce-wikitext/gpt2_jacobian_lens.pt"
)
SMALL_LENS_SHA256 = (
    "d1800a1335ada089ef2e1ec0e4bd4d5bd61e6011eacc31f8618fdb3d10aae762"
)
SMALL_MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SMALL_MODEL_PARAM_SHA256 = (
    "0684f138b3472aa8c2dca86ac3fddfb29c08473d13b70052dfa87a9b7d88cfe1"
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parameter_digest(model) -> str:
    """Deterministic SHA-256 over ordered model parameter names and bytes."""
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def ensure_neuronpedia_small_lens(dest_path: str) -> str:
    """Download the Neuronpedia gpt2-small lens if missing and verify SHA-256."""
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    if not os.path.exists(dest_path):
        tmp = dest_path + ".download"
        urllib.request.urlretrieve(SMALL_LENS_URL, tmp)
        os.replace(tmp, dest_path)
    digest = sha256_file(dest_path)
    if digest != SMALL_LENS_SHA256:
        raise RuntimeError(
            f"Neuronpedia small lens at {dest_path} has SHA-256 {digest}, "
            f"expected {SMALL_LENS_SHA256}"
        )
    return digest


def load_tl_model(model_name: str, revision: str | None = None, verify_small_digest: bool = True):
    """Load base GPT-2 Small or Medium via TransformerLens without weight folding."""
    from transformer_lens import HookedTransformer

    kwargs = {"device": "cpu"}
    if revision:
        kwargs["revision"] = revision
    elif model_name == "gpt2":
        kwargs["revision"] = SMALL_MODEL_REVISION
    model = HookedTransformer.from_pretrained_no_processing(model_name, **kwargs)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    digest = parameter_digest(model)
    if model_name == "gpt2" and verify_small_digest and digest != SMALL_MODEL_PARAM_SHA256:
        if os.environ.get("EXP019_SKIP_MODEL_DIGEST", "0").strip().lower() in ("", "0", "false", "no"):
            raise RuntimeError(
                f"gpt2 parameter SHA-256 mismatch: got {digest}, expected {SMALL_MODEL_PARAM_SHA256}"
            )
    return model, digest


def load_jlens(path: str):
    from jlens.lens import JacobianLens

    return JacobianLens.load(path)


def control_seed(item_id: str, layer: int, seed: int) -> int:
    """Stable per-(item, layer, seed) integer seed shared across pair functions."""
    return zlib.crc32(f"{item_id}|{layer}|{seed}".encode("utf-8"))


def positions(mode: str, n_tokens: int, mention: int = 1) -> List[int]:
    if mode == "all":
        return list(range(n_tokens))
    if mode == "all_no_bos":
        return list(range(1, n_tokens))
    if mode in ("last", "answer_only"):
        return [n_tokens - 1]
    if mode == "from_mention":
        start = max(1, min(int(mention), n_tokens - 1))
        return list(range(start, n_tokens))
    raise ValueError(f"Unknown position mode: {mode}")


def lens_vectors(lens, model, layer: int, token_ids: Sequence[int]) -> torch.Tensor:
    """Return [d_model, len(token_ids)] Jacobian lens directions at `layer`."""
    J = lens.jacobians[layer].float()
    W = model.W_U[:, list(token_ids)].float()
    return J.T @ W


def single_token_id(model, text: str) -> int | None:
    ids = model.to_tokens(text, prepend_bos=False)[0]
    return int(ids[0]) if ids.shape[0] == 1 else None


def first_token_id(model, text: str) -> int:
    return int(model.to_tokens(text, prepend_bos=False)[0, 0])


def rank_of(logprobs: torch.Tensor, token_id: int) -> int:
    return int((logprobs > logprobs[token_id]).sum().item()) + 1


def pinv2(V: torch.Tensor) -> torch.Tensor:
    """Batch pseudo-inverse for [B, d_model, 2] matrices -> [B, 2, d_model]."""
    G = V.transpose(1, 2) @ V
    eye = torch.eye(2, dtype=V.dtype, device=V.device).expand_as(G)
    scale = G.diagonal(dim1=1, dim2=2).abs().amax(dim=1)[:, None, None]
    G = G + 1e-6 * eye * scale.clamp_min(1e-12)
    return torch.linalg.solve(G, V.transpose(1, 2))


def random_pair(v_s: torch.Tensor, v_t: torch.Tensor, seed: int) -> torch.Tensor:
    """Two random d_model directions matching the L2 norms of v_s and v_t."""
    d_model = int(v_s.shape[0])
    g = torch.Generator().manual_seed(int(seed) % (2**31))
    r = torch.randn(d_model, 2, generator=g, dtype=torch.float32)
    r = r / r.norm(dim=0, keepdim=True).clamp_min(1e-12)
    return r * torch.stack([v_s.float().norm(), v_t.float().norm()])


class SwapPlan:
    """Batched residual-stream coordinate swap plan for arbitrary d_model."""

    def __init__(self, n_tokens: int, layers: Sequence[int], d_model: int):
        self.T = int(n_tokens)
        self.layers = list(layers)
        self.d_model = int(d_model)
        self.rows: List[dict] = []

    def add(
        self,
        per_layer_V_used: Dict[int, torch.Tensor],
        per_layer_V_lens: Dict[int, torch.Tensor],
        alpha: float,
        positions: Sequence[int],
        rescale: bool,
    ) -> int:
        mask = torch.zeros(self.T)
        mask[list(positions)] = 1.0
        self.rows.append(
            dict(
                Vu=per_layer_V_used,
                Vl=per_layer_V_lens,
                alpha=float(alpha),
                mask=mask,
                rescale=bool(rescale),
            )
        )
        return len(self.rows) - 1

    def build(self) -> "SwapPlan":
        B = len(self.rows)
        self.B = B
        self.alpha = torch.tensor([r["alpha"] for r in self.rows], dtype=torch.float32)
        self.mask = torch.stack([r["mask"] for r in self.rows])
        self.rescale = torch.tensor([r["rescale"] for r in self.rows], dtype=torch.bool)
        self.Vu, self.Vl, self.Pu, self.Pl, self.act = {}, {}, {}, {}, {}
        self.change_sq = torch.zeros(B, dtype=torch.float32)
        self.change_sq_layer = {l: torch.zeros(B, dtype=torch.float32) for l in self.layers}
        zero = torch.zeros(self.d_model, 2, dtype=torch.float32)
        for l in self.layers:
            Vu = torch.stack([r["Vu"].get(l, zero).float() for r in self.rows])
            Vl = torch.stack([r["Vl"].get(l, zero).float() for r in self.rows])
            act = torch.tensor([1.0 if l in r["Vu"] else 0.0 for r in self.rows], dtype=torch.float32)
            ph = torch.eye(self.d_model, 2, dtype=torch.float32).expand_as(Vu)
            keep = (act > 0)[:, None, None]
            self.Vu[l] = Vu = torch.where(keep, Vu, ph)
            self.Vl[l] = Vl = torch.where(keep, Vl, ph)
            self.act[l] = act
            self.Pu[l] = pinv2(Vu)
            self.Pl[l] = pinv2(Vl)
        return self

    def hooks(self):
        return [(f"blocks.{l}.hook_resid_post", self._make(l)) for l in self.layers]

    def _make(self, l: int):
        Vu, Vl, Pu, Pl = self.Vu[l], self.Vl[l], self.Pu[l], self.Pl[l]
        act, alpha, mask, resc = self.act[l], self.alpha, self.mask, self.rescale
        any_resc = bool(resc.any())

        def hook(resid, hook):
            h = resid.float()
            c = torch.einsum("bij,btj->bti", Pu, h)
            patch = torch.einsum("bdi,bti->btd", Vu, c.flip(-1) - c)
            if any_resc:
                cl = torch.einsum("bij,btj->bti", Pl, h)
                pl = torch.einsum("bdi,bti->btd", Vl, cl.flip(-1) - cl)
                nu = patch.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                sc = torch.where(
                    resc[:, None, None],
                    pl.norm(dim=-1, keepdim=True) / nu,
                    torch.ones_like(nu),
                )
                patch = patch * sc
            delta = patch * (alpha * act)[:, None, None] * mask[:, :, None]
            sq = (delta * delta).sum(dim=(1, 2))
            self.change_sq += sq
            self.change_sq_layer[l] += sq
            return resid + delta.to(resid.dtype)

        return hook


@torch.no_grad()
def run_plan(model, toks: torch.Tensor, plan: SwapPlan) -> torch.Tensor:
    """Execute one batched forward pass and return [B, vocab] log-probabilities."""
    plan.change_sq.zero_()
    for v in plan.change_sq_layer.values():
        v.zero_()
    tk = toks.repeat(plan.B, 1)
    resid = model.run_with_hooks(
        tk,
        return_type=None,
        stop_at_layer=model.cfg.n_layers,
        fwd_hooks=plan.hooks(),
    )
    logits = model.unembed(model.ln_final(resid[:, -1:, :]))[:, 0, :].float()
    return torch.log_softmax(logits, dim=-1)


def count_valid_positions(tokenizer, prompts: Sequence[str], max_seq_len: int = 128, skip_first: int = 16) -> int:
    """Exact count of valid source positions matching jlens.fitting.fit."""
    total = 0
    for p in prompts:
        ids = tokenizer.encode(p, truncation=True, max_length=max_seq_len)
        # jlens skips positions 0..skip_first-1 (attention sinks) and final position
        valid = max(0, len(ids) - skip_first - 1)
        total += valid
    return total


def merge_jacobian_shards(
    shards: Sequence[dict], expected_total_prompts: int
) -> Dict[int, torch.Tensor]:
    """Combine sharded Jacobian fits via exact prompt-count weighting.

    Matches `jlens.fit` (`jacobian_sum[layer] / n_done`) and
    `jlens.lens.JacobianLens.merge` identically, while validating contiguous
    non-overlapping coverage of `[0, expected_total_prompts)` so partial or
    duplicated shards fail loudly instead of silently distorting J.
    """
    if not shards:
        raise ValueError("No shards supplied to merge_jacobian_shards")
    ordered = sorted(shards, key=lambda s: int(s["start"]))
    cursor = 0
    for s in ordered:
        st, en = int(s["start"]), int(s["end"])
        if st != cursor:
            raise ValueError(
                f"Shard coverage gap or overlap: expected start {cursor}, got [{st}, {en})"
            )
        if en <= st:
            raise ValueError(f"Empty shard range [{st}, {en})")
        n_p = int(s["n_prompts"])
        if n_p <= 0:
            raise ValueError(f"Shard [{st}, {en}) has non-positive n_prompts={n_p}")
        cursor = en
    if cursor != int(expected_total_prompts):
        raise ValueError(
            f"Incomplete shard coverage: ended at {cursor}, expected {expected_total_prompts}"
        )

    first_jacs = ordered[0]["jacobians"]
    if not isinstance(first_jacs, dict):
        raise TypeError(
            f"Expected shard jacobians as dict[int, Tensor], got {type(first_jacs).__name__}"
        )
    layer_keys = sorted(int(k) for k in first_jacs.keys())
    for s in ordered[1:]:
        keys = sorted(int(k) for k in s["jacobians"].keys())
        if keys != layer_keys:
            raise ValueError(
                f"Shard {s.get('shard_index')} layers {keys} != expected {layer_keys}"
            )

    total_w = sum(int(s["n_prompts"]) for s in ordered)
    merged: Dict[int, torch.Tensor] = {}
    for l in layer_keys:
        acc = None
        for s in ordered:
            w = float(s["n_prompts"])
            t = s["jacobians"][l].float()
            acc = t * w if acc is None else acc + t * w
        merged[l] = acc / float(total_w)
    return merged
