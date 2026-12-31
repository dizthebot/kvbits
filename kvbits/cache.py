"""Drop-in Hugging Face `Cache` and attention backend for kvbits.

Usage:
    import kvbits
    from transformers import AutoModelForCausalLM

    codec = kvbits.Codec.from_pretrained("lucianbicsi/kvbits-qwen3-4b", device="cuda")
    kvbits.register_attention()
    model = AutoModelForCausalLM.from_pretrained(..., dtype=torch.bfloat16, attn_implementation="kvbits").cuda()
    cache = kvbits.KVBitsCache(codec, max_len=32768)
    out = model.generate(input_ids, max_new_tokens=128, past_key_values=cache)
"""

from __future__ import annotations

import dataclasses
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from kvbits import codes as cd
from kvbits.decode_kernel import LOG2E, Decoder, Layer, layers as build_layers, pack
from kvbits.prefill_kernels import (
    HAS_TRITON, finalize_kv_rope, merge_lse_triton, prep_encode_x, quantize_pack_triton, unpack_sector_fp16,
)


def _merge_lse(
    o_acc: torch.Tensor, lse_acc: torch.Tensor, o_new: torch.Tensor, lse_new: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 online-softmax merge for natural-log LSE ([B, H_q, Q]) and outputs ([B, H_q, Q, d])."""
    l1, l2 = lse_acc.float(), lse_new.float()
    m = torch.maximum(l1, l2)
    safe_m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    w1 = torch.where(torch.isfinite(l1), torch.exp(l1 - safe_m), torch.zeros_like(l1))
    w2 = torch.where(torch.isfinite(l2), torch.exp(l2 - safe_m), torch.zeros_like(l2))
    denom = w1 + w2
    safe_d = denom.clamp_min(1e-38)
    inv_d = torch.where(denom > 0.0, 1.0 / safe_d, torch.zeros_like(denom))
    lse_tot = torch.where(denom > 0.0, safe_m + torch.log(safe_d), torch.full_like(m, float("-inf")))
    a1 = (w1 * inv_d).unsqueeze(-1)
    a2 = (w2 * inv_d).unsqueeze(-1)
    p1 = torch.where(w1.unsqueeze(-1) > 0.0, o_acc.float() * a1, torch.zeros_like(o_acc, dtype=torch.float32))
    p2 = torch.where(w2.unsqueeze(-1) > 0.0, o_new.float() * a2, torch.zeros_like(o_new, dtype=torch.float32))
    return p1 + p2, lse_tot


def _sdpa_with_lse_math(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    is_causal: bool, scale: float, attn_mask: torch.Tensor | None = None, q_chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact grouped fp32 SDPA returning (output [B, H_q, Q, d], natural-log LSE [B, H_q, Q])."""
    B, H_q, Q, d = q.shape
    H_kv, S = k.shape[1], k.shape[2]
    g = H_q // H_kv
    if S == 0:
        return (
            torch.zeros(B, H_q, Q, d, device=q.device, dtype=torch.float32),
            torch.full((B, H_q, Q), float("-inf"), device=q.device, dtype=torch.float32),
        )
    kf = k.float().transpose(-2, -1).unsqueeze(2)  # [B, H_kv, 1, d, S]
    vf = v.float().unsqueeze(2)                    # [B, H_kv, 1, S, d]
    o_parts: list[torch.Tensor] = []
    lse_parts: list[torch.Tensor] = []
    for q0 in range(0, Q, q_chunk):
        q1 = min(Q, q0 + q_chunk)
        qc = q1 - q0
        qg = q[:, :, q0:q1].float().view(B, H_kv, g, qc, d) * scale
        sc = torch.matmul(qg, kf).view(B, H_q, qc, S)
        if is_causal:
            qi = torch.arange(q0, q1, device=q.device)[:, None]
            ki = torch.arange(S, device=q.device)[None, :]
            sc = sc.masked_fill(ki > qi, float("-inf"))
        if attn_mask is not None:
            m_c = attn_mask[..., q0:q1, :S]
            if m_c.dtype == torch.bool:
                sc = sc.masked_fill(~m_c, float("-inf"))
            else:
                sc = sc + m_c.float()
        m = sc.max(dim=-1, keepdim=True).values
        valid = torch.isfinite(m)
        safe_m = torch.where(valid, m, torch.zeros_like(m))
        p = torch.where(valid, torch.exp(sc - safe_m), torch.zeros_like(sc))
        s_p = p.sum(dim=-1, keepdim=True)
        has = s_p > 0.0
        safe_sp = s_p.clamp_min(1e-38)
        lse_c = torch.where(has, safe_m + torch.log(safe_sp), torch.full_like(m, float("-inf"))).squeeze(-1)
        p_norm = torch.where(has, p / safe_sp, torch.zeros_like(p))
        o_c = torch.matmul(p_norm.view(B, H_kv, g, qc, S), vf).view(B, H_q, qc, d)
        if Q <= q_chunk:
            return o_c, lse_c
        o_parts.append(o_c)
        lse_parts.append(lse_c)
    return torch.cat(o_parts, dim=2), torch.cat(lse_parts, dim=2)


def _sdpa_with_lse(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    is_causal: bool, scale: float, attn_mask: torch.Tensor | None = None, q_chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FlashAttention-backed SDPA with natural-log LSE on CUDA; exact grouped fp32 fallback otherwise."""
    Q, S, d = q.shape[2], k.shape[2], q.shape[3]
    if S == 0 or Q == 0:
        return _sdpa_with_lse_math(q, k, v, is_causal=is_causal, scale=scale, attn_mask=attn_mask, q_chunk=q_chunk)
    can_fa = (
        q.is_cuda
        and attn_mask is None
        and not q.requires_grad
        and q.dtype in (torch.float16, torch.bfloat16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and q.shape[1] % k.shape[1] == 0
        and d <= 256
        and d % 8 == 0
        and (not is_causal or Q == S)
    )
    if can_fa:
        res = torch.ops.aten._scaled_dot_product_flash_attention(
            q.contiguous(), k.contiguous(), v.contiguous(),
            dropout_p=0.0, is_causal=is_causal, return_debug_mask=False, scale=scale,
        )
        return res[0], res[1][..., :Q].float()
    return _sdpa_with_lse_math(q, k, v, is_causal=is_causal, scale=scale, attn_mask=attn_mask, q_chunk=q_chunk)


def band_slices(L: int, r: int, r_layer: int, g: int = 0, cyclic: bool = False) -> list[tuple[int, int, int]]:
    if r_layer >= r:
        return [(r, r, 0)] * L
    b = r_layer - g
    local_len = r - g
    span = local_len - b
    assert g >= 0 and b >= 0 and g % 64 == 0 and b % 64 == 0 and span >= 0
    if cyclic:
        return [(g, g + (round(l * local_len / max(1, L) / 64) * 64) % local_len, b) for l in range(L)]
    return [(g, g + round(l * span / max(1, L - 1) / 64) * 64, b) for l in range(L)]


def band_indices(slices: list[tuple[int, int, int]], device: torch.device, r: int = 0) -> list[torch.Tensor]:
    out = []
    for g, s, b in slices:
        parts = []
        if g:
            parts.append(torch.arange(0, g, device=device, dtype=torch.long))
        if b:
            if r > 0 and s + b > r:
                local_len = r - g
                parts.append(g + (torch.arange(s - g, s - g + b, device=device, dtype=torch.long) % local_len))
            else:
                parts.append(torch.arange(s, s + b, device=device, dtype=torch.long))
        out.append(torch.cat(parts))
    return out


@dataclass
class Codec:
    """Self-contained, folded runtime codec for zero-materialization int4 KV cache inference.

    All whitening matrices (L, Li) and per-block scales (w) are pre-folded into fp16 per-layer
    encoder matrices E_f [2 H_kv d, r_layer] and decoder Layer objects (WK, WV), plus one global
    encoder bias vector e_bias [r].
    """

    layers: list[Layer]
    E_f: list[torch.Tensor]       # [2 H_kv d, r_layer] fp16 (L * w folded in)
    sE: list[float]               # per-layer fp32 scale for E_f
    e_bias: torch.Tensor          # [r] fp32 = -sum_l scatter(c_l @ E_l)
    r: int
    r_layer: int
    g: int
    levels: int
    theta: float
    H_kv: int
    H_q: int
    d: int
    sinks: int = 4
    window: int = 128
    block: int = 16
    slices: list[tuple[int, int, int]] = dataclasses.field(default_factory=list)
    idx: list[torch.Tensor] = dataclasses.field(default_factory=list)
    inv_freq: torch.Tensor | None = None
    cyclic: bool = False

    def __post_init__(self) -> None:
        if not self.slices:
            self.slices = band_slices(len(self.layers), self.r, self.r_layer, self.g, cyclic=self.cyclic)
        if not self.idx:
            self.idx = band_indices(self.slices, self.e_bias.device, r=self.r)

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def device(self) -> torch.device:
        return self.e_bias.device

    @classmethod
    def from_heal(cls, shared_path: str | None, heal_path: str, H_q: int, device: torch.device | str = "cuda",
                  sinks: int = 4, window: int = 128, block: int = 16) -> "Codec":
        """Build a folded Codec directly from a shared.py/frame.pt base checkpoint + heal.py pair checkpoint."""
        import os
        from kvbits.shared import Shared

        dev = torch.device(device)
        if shared_path is None:
            shared_path = os.path.join(os.path.dirname(heal_path), "frame.pt")
        raw = torch.load(shared_path, map_location="cpu", weights_only=False)
        sh = Shared(**{f.name: raw[f.name] for f in dataclasses.fields(Shared) if f.name in raw})
        f = torch.load(heal_path, map_location="cpu", weights_only=False)
        D_list = [x.float() for x in f["D"]]
        E_raw = [x.float() for x in f["E"]]
        L_n = len(sh.L)
        r_layer = D_list[0].shape[0]
        r = int(f.get("r", r_layer))
        g = int(f.get("g", r)) if r_layer < r else r
        cyclic = bool(f.get("cyclic", False))
        slices = band_slices(L_n, r, r_layer, g, cyclic=cyclic)
        idxs = band_indices(slices, torch.device("cpu"), r=r)
        dec_layers = [
            Layer(**{fld.name: (getattr(ly, fld.name).to(dev) if isinstance(getattr(ly, fld.name), torch.Tensor) else getattr(ly, fld.name))
                     for fld in dataclasses.fields(Layer)})
            for ly in build_layers(sh, D_list, slices)
        ]
        # Fold L_K * w_K and L_V * w_V into E_raw, and fold -c_l @ E_l into one global e_bias [r]
        H, d = sh.H, sh.d
        D_blk = H * d
        E_f: list[torch.Tensor] = []
        sE: list[float] = []
        e_bias = torch.zeros(r, dtype=torch.float32)
        for l in range(L_n):
            El = E_raw[l]  # [2 H d, r_layer]
            cols = sh.cols(l)
            e_bias.index_add_(0, idxs[l], -(sh.c[cols].float() @ El))
            LK, LV = sh.L[l][0].float(), sh.L[l][1].float()  # [H, d, e]
            wK, wV = float(sh.w[2 * l]), float(sh.w[2 * l + 1])
            EK = torch.einsum("hde,her->hdr", LK, El[:D_blk].view(H, d, r_layer)).reshape(D_blk, r_layer) * wK
            EV = torch.einsum("hde,her->hdr", LV, El[D_blk:].view(H, d, r_layer)).reshape(D_blk, r_layer) * wV
            Ef = torch.cat([EK, EV], 0)
            sc = float(Ef.abs().max().clamp_min(1e-8))
            E_f.append((Ef / sc).half().contiguous().to(dev))
            sE.append(sc)
        return cls(
            layers=dec_layers, E_f=E_f, sE=sE, e_bias=e_bias.to(dev),
            r=r, r_layer=r_layer, g=g, levels=int(f.get("levels", sh.levels)), theta=float(sh.theta),
            H_kv=H, H_q=H_q, d=d, sinks=sinks, window=window, block=block,
            slices=slices, idx=[ix.to(dev) for ix in idxs],
            inv_freq=None if sh.inv_freq is None else sh.inv_freq.float().to(dev),
            cyclic=cyclic,
        )

    def save(self, path: str) -> None:
        torch.save({
            "layers": [{f.name: (getattr(ly, f.name).cpu() if isinstance(getattr(ly, f.name), torch.Tensor) else getattr(ly, f.name))
                        for f in dataclasses.fields(Layer)} for ly in self.layers],
            "E_f": [x.cpu() for x in self.E_f],
            "sE": self.sE,
            "e_bias": self.e_bias.cpu(),
            "r": self.r, "r_layer": self.r_layer, "g": self.g, "levels": self.levels,
            "theta": self.theta, "H_kv": self.H_kv, "H_q": self.H_q, "d": self.d,
            "sinks": self.sinks, "window": self.window, "block": self.block, "slices": self.slices,
            "inv_freq": None if self.inv_freq is None else self.inv_freq.cpu(),
            "cyclic": self.cyclic,
        }, path)

    @classmethod
    def load(cls, path: str, device: torch.device | str = "cuda") -> "Codec":
        import os

        if not os.path.exists(path) and "/" in path and not path.endswith(".pt"):
            return cls.from_pretrained(path, device=device)
        dev = torch.device(device)
        d = torch.load(path, map_location="cpu", weights_only=False)
        lys = [Layer(**{k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in row.items()}) for row in d["layers"]]
        inv = d.get("inv_freq", None)
        return cls(
            layers=lys, E_f=[x.to(dev) for x in d["E_f"]], sE=d["sE"], e_bias=d["e_bias"].to(dev),
            r=d["r"], r_layer=d["r_layer"], g=d["g"], levels=d["levels"], theta=d["theta"],
            H_kv=d["H_kv"], H_q=d["H_q"], d=d["d"], sinks=d["sinks"], window=d["window"],
            block=d["block"], slices=d["slices"], inv_freq=None if inv is None else inv.to(dev),
            cyclic=bool(d.get("cyclic", False)),
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_path: str,
        device: torch.device | str = "cuda",
        *,
        filename: str | None = None,
        revision: str | None = None,
        cache_dir: str | None = None,
        token: str | bool | None = None,
    ) -> "Codec":
        """Load a folded Codec from a Hugging Face Hub repo ID, local directory, or local .pt file."""
        import json
        import os

        if os.path.isfile(repo_id_or_path):
            return cls.load(repo_id_or_path, device=device)
        if os.path.isdir(repo_id_or_path):
            if filename is None:
                cfg_path = os.path.join(repo_id_or_path, "config.json")
                if os.path.isfile(cfg_path):
                    with open(cfg_path) as f:
                        filename = json.load(f).get("codec_file")
            if filename is None:
                pts = sorted(fn for fn in os.listdir(repo_id_or_path) if fn.endswith(".pt"))
                filename = "codec.pt" if "codec.pt" in pts else (pts[0] if pts else "codec.pt")
            return cls.load(os.path.join(repo_id_or_path, filename), device=device)

        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError

        if filename is None:
            try:
                cfg_file = hf_hub_download(
                    repo_id=repo_id_or_path, filename="config.json",
                    revision=revision, cache_dir=cache_dir, token=token,
                )
                with open(cfg_file) as f:
                    filename = json.load(f).get("codec_file")
            except EntryNotFoundError:
                filename = None
        if filename is None:
            filename = "codec.pt"
        pt_path = hf_hub_download(
            repo_id=repo_id_or_path, filename=filename,
            revision=revision, cache_dir=cache_dir, token=token,
        )
        return cls.load(pt_path, device=device)

    def _get_cos_sin(self, t0: int, n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Bounded LRU-style cache of (cos, sin) [n, d // 2] fp32 reused across all layers."""
        cache = getattr(self, "_cos_sin_cache", None)
        if cache is None:
            cache = {}
            self._cos_sin_cache = cache
        key = (int(t0), int(n), device)
        hit = cache.get(key)
        if hit is not None:
            return hit
        inv = (
            self.inv_freq.to(device=device, dtype=torch.float64)
            if self.inv_freq is not None
            else (1.0 / (self.theta ** (torch.arange(0, self.d, 2, device=device, dtype=torch.float64) / self.d)))
        )
        ang = torch.arange(t0, t0 + n, device=device, dtype=torch.float64)[:, None] * inv[None, :]
        pair = (ang.cos().float().contiguous(), ang.sin().float().contiguous())
        if len(cache) >= 16:
            cache.pop(next(iter(cache)))
        cache[key] = pair
        return pair

    def _add_fl_into(self, h: torch.Tensor, l: int, fl: torch.Tensor) -> None:
        alpha = self.sE[l]
        if self.r_layer < self.r:
            g, s, b_loc = self.slices[l]
            if g:
                h[:, :g].add_(fl[:, :g], alpha=alpha)
            if b_loc:
                if s + b_loc > self.r:
                    first = self.r - s
                    h[:, s : self.r].add_(fl[:, g : g + first], alpha=alpha)
                    h[:, g : g + (b_loc - first)].add_(fl[:, g + first :], alpha=alpha)
                else:
                    h[:, s : s + b_loc].add_(fl[:, g : g + b_loc], alpha=alpha)
        else:
            h.add_(fl, alpha=alpha)

    def encode_bhsd_into(self, h: torch.Tensor, l: int, k: torch.Tensor, v: torch.Tensor,
                         cos: torch.Tensor, sin: torch.Tensor,
                         scratch: dict[str, torch.Tensor] | None = None) -> None:
        """Fused CUDA encoder projection from native BHSD [B, H_kv, n, d] into h [B * n, r]."""
        ly = self.layers[l]
        x_buf = scratch.get("x_h") if scratch is not None else None
        x_h = prep_encode_x(k, v, ly.mu, cos, sin, bhsd=True, out=x_buf)
        if scratch is not None:
            scratch["x_h"] = x_h
        fl = torch.mm(x_h, self.E_f[l], out_dtype=torch.float32)
        self._add_fl_into(h, l, fl)

    def encode_layer_into(self, h: torch.Tensor, l: int, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor,
                          cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None) -> None:
        """Accumulate layer l's folded encoder projection for [n, H_kv, d] k, v at positions pos into h [n, r]."""
        ly = self.layers[l]
        if k.is_cuda and HAS_TRITON:
            if cos_sin is None:
                inv = (
                    self.inv_freq.to(device=k.device, dtype=torch.float64)
                    if self.inv_freq is not None
                    else (1.0 / (self.theta ** (torch.arange(0, self.d, 2, device=k.device, dtype=torch.float64) / self.d)))
                )
                ang = pos.double()[:, None] * inv[None, :]
                cos, sin = ang.cos().float().contiguous(), ang.sin().float().contiguous()
            else:
                cos, sin = cos_sin
            x_h = prep_encode_x(k, v, ly.mu, cos, sin, bhsd=False)
            fl = torch.mm(x_h, self.E_f[l], out_dtype=torch.float32)
            self._add_fl_into(h, l, fl)
            return
        k0 = k.float() - cd.rope_offset(ly.mu, pos, self.theta, self.d, inv_freq=self.inv_freq).transpose(0, 1)
        x = torch.cat([k0.reshape(len(k), -1), v.float().reshape(len(v), -1)], 1)
        if x.device.type == "cuda":
            fl = torch.mm(x.half(), self.E_f[l], out_dtype=torch.float32)
        else:
            fl = x @ self.E_f[l].float()
        self._add_fl_into(h, l, fl)

    def decode_layer_chunk(self, layer_idx: int, zp_slice: torch.Tensor, pos: torch.Tensor | None,
                           dtype: torch.dtype, *, wv_m: torch.Tensor | None = None,
                           cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
                           scratch: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct layer_idx's post-RoPE (K, V) [B, H_kv, n, d] from packed codes zp_slice [B, n, r // 2]."""
        ly = self.layers[layer_idx]
        B, n, r2_stride = zp_slice.shape
        g2 = self.r_layer // 2 if ly.g2 < 0 else ly.g2
        b2 = self.r_layer // 2 - g2
        if zp_slice.is_cuda and HAS_TRITON:
            total_rows = B * n
            z_buf = scratch.get("z_h") if scratch is not None else None
            if (
                z_buf is not None and z_buf.shape[0] >= total_rows and z_buf.shape[1] == self.r_layer
                and z_buf.dtype == torch.float16 and z_buf.device == zp_slice.device
            ):
                z_out = z_buf[:total_rows]
            else:
                z_out = None
            z_h = unpack_sector_fp16(zp_slice, g2, ly.s2, self.r_layer, out=z_out)
            if scratch is not None and z_out is None:
                scratch["z_h"] = z_h
            wk_t = ly.WK.view(self.H_kv * self.d, self.r_layer).T
            wv_mat = wv_m if wv_m is not None else ly.WV.permute(1, 0, 2).reshape(self.r_layer, self.H_kv * self.d)
            out_w = self.H_kv * self.d
            kr_buf = scratch.get("k_raw") if scratch is not None else None
            vr_buf = scratch.get("v_raw") if scratch is not None else None
            if (
                kr_buf is not None and kr_buf.shape[0] >= total_rows and kr_buf.shape[1] == out_w
                and kr_buf.dtype == torch.float16 and kr_buf.device == zp_slice.device
            ):
                kr_out = kr_buf[:total_rows]
            else:
                kr_out = torch.empty((total_rows, out_w), dtype=torch.float16, device=zp_slice.device)
                if scratch is not None:
                    scratch["k_raw"] = kr_out
            if (
                vr_buf is not None and vr_buf.shape[0] >= total_rows and vr_buf.shape[1] == out_w
                and vr_buf.dtype == torch.float16 and vr_buf.device == zp_slice.device
            ):
                vr_out = vr_buf[:total_rows]
            else:
                vr_out = torch.empty((total_rows, out_w), dtype=torch.float16, device=zp_slice.device)
                if scratch is not None:
                    scratch["v_raw"] = vr_out
            k_raw = torch.mm(z_h, wk_t, out=kr_out).view(B, n, self.H_kv, self.d)
            v_raw = torch.mm(z_h, wv_mat, out=vr_out).view(B, n, self.H_kv, self.d)
            if cos_sin is None:
                assert pos is not None
                inv = (
                    self.inv_freq.to(device=zp_slice.device, dtype=torch.float64)
                    if self.inv_freq is not None
                    else (1.0 / (self.theta ** (torch.arange(0, self.d, 2, device=zp_slice.device, dtype=torch.float64) / self.d)))
                )
                ang = pos.double()[:, None] * inv[None, :]
                cos, sin = ang.cos().float().contiguous(), ang.sin().float().contiguous()
            else:
                cos, sin = cos_sin
            inv_scale = (self.d ** 0.5) / LOG2E
            ok_buf = scratch.get("k_out") if scratch is not None else None
            ov_buf = scratch.get("v_out") if scratch is not None else None
            k_hat, v_hat = finalize_kv_rope(
                k_raw, v_raw, ly.sK, ly.cK_f, ly.mu, ly.sV, ly.cV_f,
                cos, sin, inv_scale, dtype, out_k=ok_buf, out_v=ov_buf,
            )
            if scratch is not None:
                scratch["k_out"] = k_hat
                scratch["v_out"] = v_hat
            return k_hat, v_hat

        assert pos is not None
        parts: list[torch.Tensor] = []
        if g2:
            parts.append(zp_slice[..., :g2])
        if b2:
            if ly.s2 + b2 > r2_stride:
                first = r2_stride - ly.s2
                parts.append(zp_slice[..., ly.s2 : r2_stride])
                parts.append(zp_slice[..., g2 : g2 + (b2 - first)])
            else:
                parts.append(zp_slice[..., ly.s2 : ly.s2 + b2])
        zp = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        z_i16 = torch.cat([(zp & 15).to(torch.int16) * 2 - 15, (zp >> 4).to(torch.int16) * 2 - 15], dim=-1)
        z_2d = z_i16.reshape(B * n, self.r_layer)
        wk_t = ly.WK.view(self.H_kv * self.d, self.r_layer).T
        wv_mat = wv_m if wv_m is not None else ly.WV.permute(1, 0, 2).reshape(self.r_layer, self.H_kv * self.d)
        if zp_slice.is_cuda:
            z_h = z_2d.half()
            k_raw = torch.mm(z_h, wk_t, out_dtype=torch.float32).view(B, n, self.H_kv, self.d)
            v_raw = torch.mm(z_h, wv_mat, out_dtype=torch.float32).view(B, n, self.H_kv, self.d)
        else:
            z_f = z_2d.float()
            k_raw = (z_f @ wk_t.float()).view(B, n, self.H_kv, self.d)
            v_raw = (z_f @ wv_mat.float()).view(B, n, self.H_kv, self.d)
        inv_scale = (self.d ** 0.5) / LOG2E
        rope_m = cd.rope_offset(ly.mu, pos, self.theta, self.d, inv_freq=self.inv_freq).transpose(0, 1).unsqueeze(0)
        k_hat = k_raw * (ly.sK * inv_scale).view(1, 1, self.H_kv, 1) + (ly.cK_f * inv_scale).view(1, 1, self.H_kv, self.d) + rope_m
        v_hat = v_raw * ly.sV.view(1, 1, self.H_kv, 1) + ly.cV_f.view(1, 1, self.H_kv, self.d)
        return k_hat.transpose(1, 2).to(dtype).contiguous(), v_hat.transpose(1, 2).to(dtype).contiguous()

    def quantize_pack(self, h: torch.Tensor) -> torch.Tensor:
        if h.is_cuda and self.levels == 16 and HAS_TRITON:
            return quantize_pack_triton(h)
        return pack(cd.quantize(h, self.levels))


class _Sentinel:
    """Marker returned from KVBitsCache.update during compressed decode so attention invokes zero-materialization decode."""

    def __init__(self, cache: "KVBitsCache", layer_idx: int) -> None:
        self.cache = cache
        self.layer_idx = layer_idx


class _ChunkSentinel:
    """Marker returned from KVBitsCache.update during p0 > 0 chunked/multi-turn prefill."""

    def __init__(self, cache: "KVBitsCache", layer_idx: int, k_cur: torch.Tensor, v_cur: torch.Tensor,
                 k_ex: torch.Tensor | list[torch.Tensor], v_ex: torch.Tensor | list[torch.Tensor]) -> None:
        self.cache = cache
        self.layer_idx = layer_idx
        self.k_cur = k_cur
        self.v_cur = v_cur
        self.k_ex = k_ex
        self.v_ex = v_ex


class _KVBitsLayerProxy(CacheLayerMixin):
    """Minimal CacheLayerMixin adapter so Hugging Face Cache helpers (len, seq_length, crop) work cleanly."""

    def __init__(self, cache: "KVBitsCache", layer_idx: int) -> None:
        super().__init__()
        # The cache owns its layers. A strong back-reference would keep GPU
        # tensors alive between requests until Python runs cyclic GC.
        self.cache = weakref.proxy(cache)
        self.layer_idx = layer_idx
        self.batch_size = cache._batch_size
        self.is_initialized = True

    def lazy_initialization(self, key_states: torch.Tensor) -> None:
        pass

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor,
               cache_kwargs: dict[str, Any] | None = None, **kwargs: Any):
        merged = cache_kwargs
        if kwargs:
            inner = kwargs.get("kwargs")
            merged = dict(cache_kwargs or {})
            if isinstance(inner, dict):
                merged.update(inner)
            merged.update({k: v for k, v in kwargs.items() if k != "kwargs"})
        return self.cache._update_layer(key_states, value_states, self.layer_idx, merged)

    def get_seq_length(self, cache_position: torch.Tensor | None = None) -> int:
        return self.cache._seen

    def get_max_cache_shape(self) -> int:
        return self.cache.max_len

    def get_max_length(self) -> int:
        return self.cache.max_len

    def get_mask_sizes(self, cache_position: torch.Tensor | int) -> tuple[int, int]:
        q_len = cache_position if isinstance(cache_position, int) else cache_position.shape[0]
        return self.cache._seen + q_len, 0


class KVBitsCache(Cache):
    """Drop-in Hugging Face Cache storing all layers' past KV cache as one int4 code per token + exact sinks/window."""

    def __init__(self, codec: Codec, max_len: int = 32_768, batch_size: int = 1,
                 dtype: torch.dtype = torch.bfloat16, skip_eps: float = 0.0,
                 online: bool = True, online_bv: int = 0, online_mode: str = "cuda",
                 prefill_code_thresh: int = 16, prefill_prefix_chunk: int = 8192) -> None:
        self.codec = codec
        self.max_len = max_len
        self._batch_size = batch_size
        self.dtype = dtype
        self.sinks = codec.sinks
        self.window = codec.window
        self.block = codec.block
        self._skip_eps = float(skip_eps)
        self._online = bool(online)
        self._online_bv = int(online_bv)
        self._online_mode = str(online_mode)
        self.prefill_code_thresh = int(prefill_code_thresh)
        self.prefill_prefix_chunk = int(prefill_prefix_chunk)
        dev = codec.device
        L, H, d = codec.num_layers, codec.H_kv, codec.d
        self.kx = torch.zeros(L, batch_size, H, self.sinks + self.window, d, device=dev, dtype=dtype)
        self.vx = torch.zeros_like(self.kx)
        self.Zp = torch.zeros(batch_size, max_len, codec.r // 2, device=dev, dtype=torch.uint8)
        dec_cfg = {"ONLINE": int(bool(online or online_bv)), "ONLINE_BV": online_bv, "ONLINE_MODE": online_mode}
        self.dec = Decoder(codec.r_layer, codec.H_q, H, d, codec.theta, max_len, dev,
                           cfg=dec_cfg, skip_eps=skip_eps, B=batch_size, inv_freq=codec.inv_freq) if dev.type == "cuda" else None
        self._seen = 0
        self._zp_written = 0
        self._prefill_h: torch.Tensor | None = None
        self._prefill_n = 0
        self._cur_pos = 0
        self._chunk_p0 = 0
        self._is_padded = False
        self._valid_idx: list[torch.Tensor] | None = None
        self._valid_chunk_idx: list[torch.Tensor] | None = None
        self._row_seen: list[int] = [0] * batch_size
        self._row_zp_written: list[int] = [0] * batch_size
        self._cur_row_pos: list[int] = [0] * batch_size
        self._chunk_row_p0: list[int] = [0] * batch_size
        self._rope_off: list[int] = [0] * batch_size
        super().__init__(layers=[_KVBitsLayerProxy(self, l) for l in range(L)])

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._seen

    def _slot(self, t: int) -> int:
        return self.sinks + (t - self.sinks) % self.window

    def _write_exact_chunk(self, kx_target: torch.Tensor, vx_target: torch.Tensor,
                           k_new: torch.Tensor, v_new: torch.Tensor, p0: int) -> None:
        """Write [..., q_len, d] tokens starting at logical position p0 into exact sinks + ring buffer."""
        q_len = k_new.shape[-2]
        if q_len <= 0:
            return
        p_end = p0 + q_len
        cap = self.sinks + self.window
        if p_end <= cap:
            kx_target[..., p0:p_end, :] = k_new
            vx_target[..., p0:p_end, :] = v_new
            return
        if p0 < self.sinks:
            s_end = min(self.sinks, p_end)
            kx_target[..., p0:s_end, :] = k_new[..., : s_end - p0, :]
            vx_target[..., p0:s_end, :] = v_new[..., : s_end - p0, :]
        w_lo = max(self.sinks, p0, p_end - self.window)
        if w_lo < p_end:
            slots = self.sinks + (torch.arange(w_lo, p_end, device=k_new.device) - self.sinks) % self.window
            kx_target[..., slots, :] = k_new[..., w_lo - p0 : q_len, :]
            vx_target[..., slots, :] = v_new[..., w_lo - p0 : q_len, :]

    def _encode_unpadded_chunk(self, layer_idx: int, key_states: torch.Tensor, value_states: torch.Tensor,
                               p0: int) -> None:
        b, _, q_len, _ = key_states.shape
        assert self._prefill_h is not None
        if type(self.codec) is Codec and key_states.is_cuda and HAS_TRITON:
            scratch: dict[str, torch.Tensor] = {}
            for i in range(0, q_len, 4096):
                e = min(q_len, i + 4096)
                blk = e - i
                cos, sin = self.codec._get_cos_sin(p0 + i, blk, key_states.device)
                if b == 1 or (i == 0 and e == q_len):
                    self.codec.encode_bhsd_into(
                        self._prefill_h[:, i:e].view(b * blk, -1), layer_idx,
                        key_states[:, :, i:e], value_states[:, :, i:e], cos, sin, scratch=scratch,
                    )
                else:
                    for bi in range(b):
                        self.codec.encode_bhsd_into(
                            self._prefill_h[bi, i:e], layer_idx,
                            key_states[bi : bi + 1, :, i:e], value_states[bi : bi + 1, :, i:e], cos, sin, scratch=scratch,
                        )
            return
        for bi in range(b):
            for i in range(0, q_len, 4096):
                e = min(q_len, i + 4096)
                pos = torch.arange(p0 + i, p0 + e, device=key_states.device)
                self.codec.encode_layer_into(
                    self._prefill_h[bi, i:e], layer_idx,
                    key_states[bi, :, i:e].transpose(0, 1), value_states[bi, :, i:e].transpose(0, 1), pos,
                )

    def _flush_range(self, lo: int, hi: int) -> None:
        """Encode and pack live exact-buffer tokens [lo, hi) (lo >= sinks) into Zp across all layers."""
        hi = min(hi, self.max_len)
        if hi <= lo:
            return
        B = self._batch_size
        dev = self.Zp.device
        cap = self.sinks + self.window
        use_fast = type(self.codec) is Codec and self.Zp.is_cuda and HAS_TRITON
        for i in range(lo, hi, 4096):
            e = min(hi, i + 4096)
            blk = e - i
            a = self._slot(i)
            h = self.codec.e_bias.unsqueeze(0).expand(B * blk, -1).clone()
            is_contig = a + blk <= cap and i >= self.sinks and blk <= self.window
            slots = None if is_contig else (self.sinks + (torch.arange(i, e, device=dev) - self.sinks) % self.window)
            if use_fast:
                cos, sin = self.codec._get_cos_sin(i, blk, dev)
                scratch: dict[str, torch.Tensor] = {}
                for l in range(self.codec.num_layers):
                    if is_contig:
                        k_blk = self.kx[l, :, :, a : a + blk]
                        v_blk = self.vx[l, :, :, a : a + blk]
                    else:
                        assert slots is not None
                        k_blk = self.kx[l, :, :, slots]
                        v_blk = self.vx[l, :, :, slots]
                    self.codec.encode_bhsd_into(h, l, k_blk, v_blk, cos, sin, scratch=scratch)
            else:
                pos = torch.arange(i, e, device=dev).repeat(B)
                for l in range(self.codec.num_layers):
                    if is_contig:
                        k_blk = self.kx[l, :, :, a : a + blk].transpose(1, 2).reshape(B * blk, self.codec.H_kv, self.codec.d)
                        v_blk = self.vx[l, :, :, a : a + blk].transpose(1, 2).reshape(B * blk, self.codec.H_kv, self.codec.d)
                    else:
                        assert slots is not None
                        k_blk = self.kx[l, :, :, slots].transpose(1, 2).reshape(B * blk, self.codec.H_kv, self.codec.d)
                        v_blk = self.vx[l, :, :, slots].transpose(1, 2).reshape(B * blk, self.codec.H_kv, self.codec.d)
                    self.codec.encode_layer_into(h, l, k_blk, v_blk, pos)
            self.Zp[:, i:e] = self.codec.quantize_pack(h).view(B, blk, -1)
        self._zp_written = max(self._zp_written, hi)

    def _flush_row_range(self, bi: int, lo: int, hi: int) -> None:
        """Encode and pack live exact-buffer tokens [lo, hi) for batch row bi into Zp[bi, off+lo:off+hi]."""
        off = self._rope_off[bi]
        hi = min(hi, self.max_len - off)
        if hi <= lo:
            return
        dev = self.Zp.device
        cap = self.sinks + self.window
        for i in range(lo, hi, 4096):
            e = min(hi, i + 4096)
            blk = e - i
            a = self._slot(i)
            pos = torch.arange(off + i, off + e, device=dev)
            h = self.codec.e_bias.unsqueeze(0).expand(blk, -1).clone()
            if a + blk <= cap and i >= self.sinks and blk <= self.window:
                for l in range(self.codec.num_layers):
                    k_blk = self.kx[l, bi, :, a : a + blk].transpose(0, 1).contiguous()
                    v_blk = self.vx[l, bi, :, a : a + blk].transpose(0, 1).contiguous()
                    self.codec.encode_layer_into(h, l, k_blk, v_blk, pos)
            else:
                slots = self.sinks + (torch.arange(i, e, device=dev) - self.sinks) % self.window
                for l in range(self.codec.num_layers):
                    k_blk = self.kx[l, bi, :, slots].transpose(0, 1).contiguous()
                    v_blk = self.vx[l, bi, :, slots].transpose(0, 1).contiguous()
                    self.codec.encode_layer_into(h, l, k_blk, v_blk, pos)
            self.Zp[bi, off + i : off + e] = self.codec.quantize_pack(h)
        self._row_zp_written[bi] = max(self._row_zp_written[bi], hi)

    def _flush_block(self, t: int) -> None:
        blk = min(self.block, self.window, self.max_len - t)
        if blk <= 0:
            return
        self._flush_range(t, t + blk)

    def _flush_row_block(self, bi: int, t: int) -> None:
        off = self._rope_off[bi]
        blk = min(self.block, self.window, self.max_len - (off + t))
        if blk <= 0:
            return
        self._flush_row_range(bi, t, t + blk)

    def _write_prefill_row(self, layer_idx: int, bi: int, k_b: torch.Tensor, v_b: torch.Tensor,
                           off: int, v0: int = 0) -> None:
        v_len = k_b.shape[1]
        if v_len <= 0:
            return
        self._write_exact_chunk(self.kx[layer_idx, bi], self.vx[layer_idx, bi], k_b, v_b, v0)
        assert self._prefill_h is not None
        for i in range(0, v_len, 4096):
            e = min(v_len, i + 4096)
            pos = torch.arange(off + v0 + i, off + v0 + e, device=k_b.device)
            self.codec.encode_layer_into(
                self._prefill_h[bi, i:e], layer_idx,
                k_b[:, i:e].transpose(0, 1), v_b[:, i:e].transpose(0, 1), pos,
            )

    def _pack_padded_prefill(self, row_p0: list[int] | None = None) -> None:
        assert self._prefill_h is not None
        for bi in range(self._batch_size):
            v0 = 0 if row_p0 is None else row_p0[bi]
            v_len = self._row_seen[bi] if row_p0 is None else (
                self._prefill_h.shape[1] if self._valid_chunk_idx is None else int(self._valid_chunk_idx[bi].numel())
            )
            off = self._rope_off[bi]
            for i in range(0, v_len, 4096):
                e = min(v_len, i + 4096)
                self.Zp[bi, off + v0 + i : off + v0 + e] = self.codec.quantize_pack(self._prefill_h[bi, i:e])
            self._row_zp_written[bi] = max(self._row_zp_written[bi], v0 + v_len)
            if row_p0 is not None:
                self._row_seen[bi] = v0 + v_len
        self._prefill_h = None
        self._valid_idx = None

    def _maybe_init_prefill_padding(self, attention_mask: torch.Tensor, key_states: torch.Tensor,
                                    value_states: torch.Tensor, position_ids: torch.Tensor | None) -> None:
        b, _, q_len, _ = key_states.shape
        if attention_mask.ndim == 4:
            row = attention_mask[:, 0, -1, :q_len]
            valid_kv = row if row.dtype == torch.bool else (row > -1e4)
        elif attention_mask.ndim == 2:
            valid_kv = attention_mask[:, :q_len].bool()
        else:
            return
        if bool(valid_kv.all()):
            return
        self._is_padded = True
        self._valid_idx = [torch.where(valid_kv[bi])[0] for bi in range(b)]
        self._row_seen = [int(ix.numel()) for ix in self._valid_idx]
        self._row_zp_written = [0] * b
        assert min(self._row_seen) > 0, "Each batch row must contain at least one unmasked token"
        if position_ids is not None:
            self._rope_off = [
                int(position_ids[bi if position_ids.shape[0] > 1 else 0, int(self._valid_idx[bi][0])].item())
                for bi in range(b)
            ]
        else:
            self._rope_off = [0] * b
        self.kx[0].zero_()
        self.vx[0].zero_()
        self._prefill_h = self.codec.e_bias.view(1, 1, -1).expand(b, q_len, -1).clone()
        for bi in range(b):
            ix = self._valid_idx[bi]
            self._write_prefill_row(0, bi, key_states[bi, :, ix], value_states[bi, :, ix], self._rope_off[bi])
        if self.codec.num_layers == 1:
            self.Zp.zero_()
            self._pack_padded_prefill()

    def _extract_chunk_valid_mask(self, attention_mask: torch.Tensor | None, b: int, p0: int,
                                  q_len: int, device: torch.device) -> torch.Tensor | None:
        """Return [B, q_len] bool mask of valid tokens in the new chunk, or None if all tokens are valid."""
        if attention_mask is None:
            return None
        if attention_mask.ndim == 4:
            if attention_mask.shape[-1] < p0 + q_len:
                return None
            # Each query token's self-visibility entry (bi, 0, qi, p0 + qi) flags whether qi is valid
            idx = torch.arange(q_len, device=attention_mask.device)
            q_idx = idx if attention_mask.shape[-2] >= q_len else None
            if q_idx is None:
                return None
            diag = attention_mask[:, 0, q_idx, p0 + idx]
            valid_new = diag if diag.dtype == torch.bool else (diag > -1e4)
        elif attention_mask.ndim == 2:
            if attention_mask.shape[1] < p0 + q_len:
                return None
            valid_new = attention_mask[:, p0 : p0 + q_len].bool()
        else:
            return None
        if valid_new.shape[0] == 1 and b > 1:
            valid_new = valid_new.expand(b, q_len)
        return None if bool(valid_new.all()) else valid_new.to(device)

    def _update_layer(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int,
                      cache_kwargs: dict[str, Any] | None = None) -> tuple[Any, Any]:
        # Expects [B, H_kv, q_len, d]
        b, _, q_len, _ = key_states.shape
        assert b == self._batch_size, f"Expected batch_size={self._batch_size}, got {b}"
        p0 = self._seen
        if q_len > 1:
            assert p0 + q_len <= self.max_len, f"Total length {p0 + q_len} exceeds max_len={self.max_len}"
            if p0 == 0:
                if layer_idx == 0:
                    self._is_padded = False
                    self._prefill_n = q_len
                    self._prefill_h = self.codec.e_bias.view(1, 1, -1).expand(b, q_len, -1).clone()
                    key_states._kvbits_cache = self  # type: ignore[attr-defined]
                if self._is_padded:
                    assert self._valid_idx is not None
                    for bi in range(b):
                        ix = self._valid_idx[bi]
                        self._write_prefill_row(layer_idx, bi, key_states[bi, :, ix], value_states[bi, :, ix], self._rope_off[bi])
                    if layer_idx == self.codec.num_layers - 1:
                        self._pack_padded_prefill()
                        self._seen = q_len
                        self._zp_written = q_len
                    return key_states, value_states
                # Unpadded p0 == 0 fast path: fill exact sinks and recent window
                self._write_exact_chunk(self.kx[layer_idx], self.vx[layer_idx], key_states, value_states, 0)
                self._encode_unpadded_chunk(layer_idx, key_states, value_states, 0)
                if layer_idx == self.codec.num_layers - 1:
                    for bi in range(b):
                        for i in range(0, q_len, 4096):
                            e = min(q_len, i + 4096)
                            self.Zp[bi, i:e] = self.codec.quantize_pack(self._prefill_h[bi, i:e])
                    self._prefill_h = None
                    self._seen = q_len
                    self._zp_written = q_len
                    self._row_seen = [q_len] * b
                    self._row_zp_written = [q_len] * b
                return key_states, value_states

            # Multi-turn / chunked prefill (p0 > 0, q_len > 1)
            if layer_idx == 0:
                self._chunk_p0 = p0
                self._chunk_row_p0 = list(self._row_seen)
                self._valid_chunk_idx = None
                if self._is_padded:
                    for bi in range(b):
                        v0 = self._chunk_row_p0[bi]
                        lo_f = max(self.sinks, self._row_zp_written[bi])
                        if lo_f < v0:
                            self._flush_row_range(bi, lo_f, v0)
                else:
                    lo_f = max(self.sinks, self._zp_written)
                    if lo_f < p0:
                        self._flush_range(lo_f, p0)
                self._prefill_h = self.codec.e_bias.view(1, 1, -1).expand(b, q_len, -1).clone()

            assert self._prefill_h is not None
            if self._is_padded:
                k_ex_rows: list[torch.Tensor] = []
                v_ex_rows: list[torch.Tensor] = []
                for bi in range(b):
                    v0 = self._chunk_row_p0[bi]
                    n_ex_b = min(v0, self.sinks + self.window)
                    k_ex_rows.append(self.kx[layer_idx, bi, :, :n_ex_b].clone())
                    v_ex_rows.append(self.vx[layer_idx, bi, :, :n_ex_b].clone())
                    if self._valid_chunk_idx is not None:
                        ix = self._valid_chunk_idx[bi]
                        k_b, v_b = key_states[bi, :, ix], value_states[bi, :, ix]
                    else:
                        k_b, v_b = key_states[bi], value_states[bi]
                    self._write_prefill_row(layer_idx, bi, k_b, v_b, self._rope_off[bi], v0=v0)
                if layer_idx == self.codec.num_layers - 1:
                    self._pack_padded_prefill(row_p0=self._chunk_row_p0)
                    self._seen = p0 + q_len
                return _ChunkSentinel(self, layer_idx, key_states, value_states, k_ex_rows, v_ex_rows), None

            n_ex = min(p0, self.sinks + self.window)
            k_ex = self.kx[layer_idx, :, :, :n_ex].clone()
            v_ex = self.vx[layer_idx, :, :, :n_ex].clone()
            self._write_exact_chunk(self.kx[layer_idx], self.vx[layer_idx], key_states, value_states, p0)
            self._encode_unpadded_chunk(layer_idx, key_states, value_states, p0)
            if layer_idx == self.codec.num_layers - 1:
                for bi in range(b):
                    for i in range(0, q_len, 4096):
                        e = min(q_len, i + 4096)
                        self.Zp[bi, p0 + i : p0 + e] = self.codec.quantize_pack(self._prefill_h[bi, i:e])
                self._prefill_h = None
                self._seen = p0 + q_len
                self._zp_written = max(self._zp_written, p0 + q_len)
                self._row_seen = [p0 + q_len] * b
                self._row_zp_written = [self._zp_written] * b
            return _ChunkSentinel(self, layer_idx, key_states, value_states, k_ex, v_ex), None

        # Decode step (q_len == 1)
        if self._is_padded:
            if layer_idx == 0:
                self._cur_pos = p0
                self._cur_row_pos = list(self._row_seen)
                for bi in range(b):
                    v = self._cur_row_pos[bi]
                    if v >= self.sinks + self.window and (v - self.sinks - self.window) % self.block == 0:
                        self._flush_row_block(bi, v - self.window)
            for bi in range(b):
                v = self._cur_row_pos[bi]
                slot = v if v < self.sinks + self.window else self._slot(v)
                self.kx[layer_idx, bi, :, slot] = key_states[bi, :, 0]
                self.vx[layer_idx, bi, :, slot] = value_states[bi, :, 0]
            if layer_idx == self.codec.num_layers - 1:
                self._seen = p0 + 1
                self._row_seen = [v + 1 for v in self._cur_row_pos]
            return _Sentinel(self, layer_idx), None

        p = p0
        if layer_idx == 0:
            self._cur_pos = p
            if p >= self.sinks + self.window and (p - self.sinks - self.window) % self.block == 0:
                self._flush_block(p - self.window)
        if p < self.sinks + self.window:
            self.kx[layer_idx, :, :, p] = key_states[:, :, 0]
            self.vx[layer_idx, :, :, p] = value_states[:, :, 0]
            if layer_idx == self.codec.num_layers - 1:
                self._seen = p + 1
                self._row_seen = [p + 1] * b
            return self.kx[layer_idx, :, :, : p + 1], self.vx[layer_idx, :, :, : p + 1]
        slot = self._slot(p)
        self.kx[layer_idx, :, :, slot] = key_states[:, :, 0]
        self.vx[layer_idx, :, :, slot] = value_states[:, :, 0]
        if layer_idx == self.codec.num_layers - 1:
            self._seen = p + 1
            self._row_seen = [p + 1] * b
        return _Sentinel(self, layer_idx), None

    def _attend_prefix_chunked(self, layer_idx: int, q: torch.Tensor, zp_row: torch.Tensor,
                               t_lo: int, t_hi: int, k_ex: torch.Tensor, v_ex: torch.Tensor,
                               k_cur: torch.Tensor, v_cur: torch.Tensor, scaling: float,
                               cur_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Exact 3-partition attention over [coded prefix] U [exact sinks+window] U [causal current chunk] -> [B, Q, H_q, d]."""
        q = q.contiguous()
        B, H_q, Q, d = q.shape
        n_coded = max(0, t_hi - t_lo)
        use_triton_merge = q.is_cuda and HAS_TRITON and not q.requires_grad
        if n_coded == 0:
            o_acc, lse_acc = _sdpa_with_lse(q, k_ex, v_ex, is_causal=False, scale=scaling)
        elif Q <= self.prefill_code_thresh and self.dec is not None and q.is_cuda:
            ly = self.codec.layers[layer_idx]
            o_acc, lse_acc = self.dec.call_multi_query_with_lse(q, ly, zp_row, t_lo, t_hi, k_ex, v_ex)
        else:
            o_acc, lse_acc = _sdpa_with_lse(q, k_ex, v_ex, is_causal=False, scale=scaling)
            ly = self.codec.layers[layer_idx]
            wv_m = ly.WV.permute(1, 0, 2).reshape(self.codec.r_layer, self.codec.H_kv * self.codec.d)
            scratch: dict[str, torch.Tensor] = {}
            use_fast = q.is_cuda and HAS_TRITON
            if use_triton_merge:
                o_fp32 = torch.empty((B, H_q, Q, d), dtype=torch.float32, device=q.device)
                lse_buf = torch.empty((B, H_q, Q), dtype=torch.float32, device=q.device)
            for t0 in range(t_lo, t_hi, self.prefill_prefix_chunk):
                t1 = min(t_hi, t0 + self.prefill_prefix_chunk)
                if use_fast:
                    cos_sin = self.codec._get_cos_sin(t0, t1 - t0, q.device)
                    k_c, v_c = self.codec.decode_layer_chunk(
                        layer_idx, zp_row[:, t0:t1], None, q.dtype,
                        wv_m=wv_m, cos_sin=cos_sin, scratch=scratch,
                    )
                else:
                    pos = torch.arange(t0, t1, device=q.device)
                    k_c, v_c = self.codec.decode_layer_chunk(
                        layer_idx, zp_row[:, t0:t1], pos, q.dtype, wv_m=wv_m,
                    )
                o_c, lse_c = _sdpa_with_lse(q, k_c, v_c, is_causal=False, scale=scaling)
                if use_triton_merge:
                    o_acc, lse_out = merge_lse_triton(o_acc, lse_acc, o_c, lse_c, out=o_fp32, lse_out=lse_buf)
                    assert lse_out is not None
                    lse_buf, lse_acc = lse_acc, lse_out
                else:
                    o_acc, lse_acc = _merge_lse(o_acc, lse_acc, o_c, lse_c)
        o_cur, lse_cur = _sdpa_with_lse(
            q, k_cur, v_cur, is_causal=(cur_mask is None), scale=scaling, attn_mask=cur_mask,
        )
        if use_triton_merge:
            return merge_lse_triton(o_acc, lse_acc, o_cur, lse_cur, out_bshd=True, out_dtype=q.dtype)[0]
        o_tot, _ = _merge_lse(o_acc, lse_acc, o_cur, lse_cur)
        return o_tot.to(q.dtype).transpose(1, 2).contiguous()

    def attend_chunk(self, sentinel: _ChunkSentinel, q: torch.Tensor,
                     attention_mask: torch.Tensor | None, scaling: float) -> torch.Tensor:
        """Chunked/multi-turn prefill attention for q [B, H_q, Q, d] -> [B, Q, H_q, d]."""
        layer_idx = sentinel.layer_idx
        B, _, Q, _ = q.shape
        p0 = self._chunk_p0
        valid_new = self._extract_chunk_valid_mask(attention_mask, B, p0, Q, q.device) if layer_idx == 0 else None

        # Promote to padded mode (or refine layer-0 chunk write) if the new chunk contains masked pad tokens
        if layer_idx == 0 and valid_new is not None:
            if not self._is_padded:
                self._is_padded = True
                self._row_seen = [p0] * B
                self._row_zp_written = [self._zp_written] * B
                self._chunk_row_p0 = [p0] * B
                self._rope_off = [0] * B
                k_ex0 = [sentinel.k_ex[bi].clone() for bi in range(B)] if isinstance(sentinel.k_ex, torch.Tensor) else sentinel.k_ex
                v_ex0 = [sentinel.v_ex[bi].clone() for bi in range(B)] if isinstance(sentinel.v_ex, torch.Tensor) else sentinel.v_ex
                sentinel.k_ex, sentinel.v_ex = k_ex0, v_ex0
            self._valid_chunk_idx = [torch.where(valid_new[bi])[0] for bi in range(B)]
            self._prefill_h = self.codec.e_bias.view(1, 1, -1).expand(B, Q, -1).clone()
            for bi in range(B):
                v0 = self._chunk_row_p0[bi]
                k_eb = sentinel.k_ex[bi]
                v_eb = sentinel.v_ex[bi]
                n_ex_b = k_eb.shape[1]
                self.kx[0, bi].zero_()
                self.vx[0, bi].zero_()
                self.kx[0, bi, :, :n_ex_b] = k_eb
                self.vx[0, bi, :, :n_ex_b] = v_eb
                ix = self._valid_chunk_idx[bi]
                self._write_prefill_row(0, bi, sentinel.k_cur[bi, :, ix], sentinel.v_cur[bi, :, ix], self._rope_off[bi], v0=v0)
            if self.codec.num_layers == 1:
                self._pack_padded_prefill(row_p0=self._chunk_row_p0)
                self._seen = p0 + Q

        if self._is_padded:
            assert isinstance(sentinel.k_ex, list) and isinstance(sentinel.v_ex, list)
            outs: list[torch.Tensor] = []
            for bi in range(B):
                v0 = self._chunk_row_p0[bi]
                off = self._rope_off[bi]
                t_lo = off + self.sinks
                t_hi = off + max(self.sinks, v0 - self.window)
                k_cur_b = sentinel.k_cur[bi : bi + 1]
                v_cur_b = sentinel.v_cur[bi : bi + 1]
                cur_mask: torch.Tensor | None = None
                if self._valid_chunk_idx is not None and int(self._valid_chunk_idx[bi].numel()) < Q:
                    valid_b = torch.zeros(Q, dtype=torch.bool, device=q.device)
                    valid_b[self._valid_chunk_idx[bi]] = True
                    qi = torch.arange(Q, device=q.device)[:, None]
                    ki = torch.arange(Q, device=q.device)[None, :]
                    cur_mask = (ki <= qi) & valid_b[None, :]
                    cur_mask = cur_mask.unsqueeze(0).unsqueeze(0)
                out_b = self._attend_prefix_chunked(
                    layer_idx, q[bi : bi + 1], self.Zp[bi : bi + 1], t_lo, t_hi,
                    sentinel.k_ex[bi : bi + 1] if isinstance(sentinel.k_ex, torch.Tensor) else sentinel.k_ex[bi].unsqueeze(0),
                    sentinel.v_ex[bi : bi + 1] if isinstance(sentinel.v_ex, torch.Tensor) else sentinel.v_ex[bi].unsqueeze(0),
                    k_cur_b, v_cur_b, scaling, cur_mask=cur_mask,
                )
                outs.append(out_b)
            if layer_idx == self.codec.num_layers - 1:
                self._valid_chunk_idx = None
            return torch.cat(outs, dim=0)

        assert isinstance(sentinel.k_ex, torch.Tensor) and isinstance(sentinel.v_ex, torch.Tensor)
        t_lo = self.sinks
        t_hi = max(self.sinks, p0 - self.window)
        return self._attend_prefix_chunked(
            layer_idx, q, self.Zp, t_lo, t_hi,
            sentinel.k_ex, sentinel.v_ex, sentinel.k_cur, sentinel.v_cur, scaling,
        )

    def fork(self, batch_size: int | None = None, max_len: int | None = None) -> "KVBitsCache":
        """Clone populated cache state into a new independent KVBitsCache (supports B=1 -> B>1 broadcast)."""
        B_out = self._batch_size if batch_size is None else int(batch_size)
        assert B_out == self._batch_size or self._batch_size == 1, (
            f"Cannot fork batch_size={self._batch_size} to batch_size={B_out}"
        )
        ml = self.max_len if max_len is None else int(max_len)
        assert ml >= self._seen, f"max_len={ml} is smaller than populated sequence length {self._seen}"
        out = KVBitsCache(
            self.codec, max_len=ml, batch_size=B_out, dtype=self.dtype,
            skip_eps=self._skip_eps, online=self._online, online_bv=self._online_bv,
            online_mode=self._online_mode, prefill_code_thresh=self.prefill_code_thresh,
            prefill_prefix_chunk=self.prefill_prefix_chunk,
        )
        out.kx.copy_(self.kx)
        out.vx.copy_(self.vx)
        if self._is_padded:
            for bi in range(B_out):
                src_b = 0 if self._batch_size == 1 else bi
                n_zp = min(self._rope_off[src_b] + self._row_zp_written[src_b], ml)
                if n_zp > 0:
                    out.Zp[bi, :n_zp].copy_(self.Zp[src_b, :n_zp])
            out._row_seen = [self._row_seen[0]] * B_out if self._batch_size == 1 else list(self._row_seen)
            out._row_zp_written = [self._row_zp_written[0]] * B_out if self._batch_size == 1 else list(self._row_zp_written)
            out._rope_off = [self._rope_off[0]] * B_out if self._batch_size == 1 else list(self._rope_off)
            out._cur_row_pos = [self._cur_row_pos[0]] * B_out if self._batch_size == 1 else list(self._cur_row_pos)
            out._chunk_row_p0 = [self._chunk_row_p0[0]] * B_out if self._batch_size == 1 else list(self._chunk_row_p0)
        else:
            n_zp = min(self._zp_written, self._seen)
            if n_zp > 0:
                out.Zp[:, :n_zp].copy_(self.Zp[:, :n_zp])
            out._row_seen = [self._seen] * B_out
            out._row_zp_written = [self._zp_written] * B_out
            out._rope_off = [0] * B_out
        out._seen = self._seen
        out._zp_written = self._zp_written
        out._cur_pos = self._cur_pos
        out._chunk_p0 = self._chunk_p0
        out._is_padded = self._is_padded
        return out

    def save_state(self, path: str) -> None:
        """Save the populated compact KVBits prefix state (Zp + exact sinks/window) to disk."""
        if self._is_padded:
            zp_end = max((self._rope_off[bi] + self._row_zp_written[bi] for bi in range(self._batch_size)), default=0)
        else:
            zp_end = min(self._zp_written, self._seen)
        state = {
            "kx": self.kx.detach().cpu(),
            "vx": self.vx.detach().cpu(),
            "Zp": self.Zp[:, :zp_end].detach().cpu(),
            "batch_size": self._batch_size,
            "dtype": str(self.dtype).removeprefix("torch."),
            "seen": self._seen,
            "zp_written": self._zp_written,
            "is_padded": self._is_padded,
            "row_seen": list(self._row_seen),
            "row_zp_written": list(self._row_zp_written),
            "rope_off": list(self._rope_off),
            "sinks": self.sinks,
            "window": self.window,
            "block": self.block,
            "r": self.codec.r,
        }
        torch.save(state, path)

    @classmethod
    def load_state(cls, path: str, codec: Codec, max_len: int | None = None,
                   batch_size: int | None = None, **kwargs: Any) -> "KVBitsCache":
        """Restore a compact KVBits prefix state saved by save_state() (supports B=1 -> B>1 broadcast)."""
        st = torch.load(path, map_location="cpu", weights_only=True)
        for k, expected in (("sinks", codec.sinks), ("window", codec.window), ("block", codec.block), ("r", codec.r)):
            assert st[k] == expected, f"Saved cache {k}={st[k]} does not match codec {k}={expected}"
        src_b = int(st["batch_size"])
        B_out = src_b if batch_size is None else int(batch_size)
        assert B_out == src_b or src_b == 1, f"Cannot load batch_size={src_b} state into batch_size={B_out}"
        seen = int(st["seen"])
        zp_t = st["Zp"]
        min_len = max(seen, zp_t.shape[1])
        ml = max(32_768, min_len) if max_len is None else int(max_len)
        assert ml >= min_len, f"max_len={ml} is smaller than saved cache length {min_len}"
        dtype = getattr(torch, str(st["dtype"]))
        out = cls(codec, max_len=ml, batch_size=B_out, dtype=dtype, **kwargs)
        out.kx.copy_(st["kx"].to(device=codec.device, dtype=dtype))
        out.vx.copy_(st["vx"].to(device=codec.device, dtype=dtype))
        if zp_t.shape[1] > 0:
            out.Zp[:, : zp_t.shape[1]].copy_(zp_t.to(device=codec.device))
        out._seen = seen
        out._zp_written = int(st["zp_written"])
        out._is_padded = bool(st["is_padded"])
        if src_b == 1 and B_out > 1:
            out._row_seen = [int(st["row_seen"][0])] * B_out
            out._row_zp_written = [int(st["row_zp_written"][0])] * B_out
            out._rope_off = [int(st["rope_off"][0])] * B_out
        else:
            out._row_seen = [int(x) for x in st["row_seen"]]
            out._row_zp_written = [int(x) for x in st["row_zp_written"]]
            out._rope_off = [int(x) for x in st["rope_off"]]
        return out

    def _attend_exact_only(self, layer_idx: int, bi: int, q: torch.Tensor, n_exact: int) -> torch.Tensor:
        c = self.codec
        g = c.H_q // c.H_kv
        scale = 1.4426950408889634 / c.d ** 0.5
        qs = (q.float() * scale).view(c.H_kv, g, c.d)
        s_ex = torch.bmm(qs, self.kx[layer_idx, bi, :, :n_exact].float().transpose(1, 2)).view(c.H_q, -1)
        p_e = torch.exp2(s_ex - s_ex.max(1, keepdim=True).values)
        p_e = p_e / p_e.sum(1, keepdim=True)
        return torch.bmm(p_e.view(c.H_kv, g, -1), self.vx[layer_idx, bi, :, :n_exact].float()).view(c.H_q, c.d)

    def attend(self, layer_idx: int, q: torch.Tensor) -> torch.Tensor:
        """Zero-materialization decode attention for q [B, H_q, 1, d] -> [B, 1, H_q, d]."""
        ly = self.codec.layers[layer_idx]
        B = q.shape[0]
        if self._is_padded:
            outs = []
            for bi in range(B):
                v_cur = self._cur_row_pos[bi]
                off = self._rope_off[bi]
                t_lo = off + self.sinks
                t_hi = off + v_cur - self.window + 1
                if t_hi <= t_lo:
                    outs.append(self._attend_exact_only(layer_idx, bi, q[bi, :, 0], v_cur + 1))
                elif self.dec is not None:
                    outs.append(self.dec(q[bi, :, 0], ly, self.Zp[bi], t_lo, t_hi, self.kx[layer_idx, bi], self.vx[layer_idx, bi]))
                else:
                    outs.append(self._attend_cpu(layer_idx, bi, q[bi, :, 0], t_hi, t_lo=t_lo))
            return torch.stack(outs, 0).to(q.dtype).view(B, 1, self.codec.H_q, self.codec.d)
        p = self._cur_pos
        t_hi = p - self.window + 1
        if self.dec is not None:
            if B == 1:
                o = self.dec(q[0, :, 0], ly, self.Zp[0], self.sinks, t_hi, self.kx[layer_idx, 0], self.vx[layer_idx, 0])
                return o.to(q.dtype).view(1, 1, self.codec.H_q, self.codec.d)
            o = self.dec(q[:, :, 0], ly, self.Zp, self.sinks, t_hi, self.kx[layer_idx], self.vx[layer_idx])
            return o.to(q.dtype).view(B, 1, self.codec.H_q, self.codec.d)
        # CPU fallback using folded WK / WV directly (for unit tests without GPU)
        outs = [self._attend_cpu(layer_idx, bi, q[bi, :, 0], t_hi) for bi in range(B)]
        return torch.stack(outs, 0).to(q.dtype).view(B, 1, self.codec.H_q, self.codec.d)

    def _attend_cpu(self, layer_idx: int, bi: int, q: torch.Tensor, t_hi: int, t_lo: int | None = None) -> torch.Tensor:
        c = self.codec
        ly = c.layers[layer_idx]
        lo = self.sinks if t_lo is None else t_lo
        g = c.H_q // c.H_kv
        qf = q.float()
        q_hkv = qf.view(c.H_kv, g, c.d)
        qh = torch.bmm(q_hkv * ly.sK[:, None, None], ly.WK.float()).view(c.H_q, c.r_layer)
        # Unpack layer's slice of Zp[bi, lo:t_hi] in [even | odd] order
        g2 = c.r_layer // 2 if ly.g2 < 0 else ly.g2
        b2 = c.r_layer // 2 - g2
        zp_all = self.Zp[bi, lo:t_hi]
        parts = []
        if g2:
            parts.append(zp_all[:, :g2])
        if b2:
            r2_stride = zp_all.shape[1]
            if ly.s2 + b2 > r2_stride:
                first = r2_stride - ly.s2
                parts.append(zp_all[:, ly.s2 : r2_stride])
                parts.append(zp_all[:, g2 : g2 + (b2 - first)])
            else:
                parts.append(zp_all[:, ly.s2 : ly.s2 + b2])
        zp = torch.cat(parts, 1)
        z_ord = torch.cat([(zp & 15).float() * 2 - 15, (zp >> 4).float() * 2 - 15], 1)  # [n, r_layer]
        pos = torch.arange(lo, t_hi, device=q.device)
        rope_m = cd.rope_offset(ly.mu, pos, c.theta, c.d, inv_freq=c.inv_freq).transpose(0, 1)  # [n, H_kv, d]
        kvh = torch.arange(c.H_q, device=q.device) // g
        scale = 1.4426950408889634 / c.d ** 0.5
        s_code = qh @ z_ord.T + (q_hkv * ly.cK_f[:, None, :]).sum(-1).view(c.H_q, 1)
        s_code = s_code + torch.einsum("hd,nhd->hn", qf * scale, rope_m[:, kvh])
        s_ex = torch.bmm((qf * scale).view(c.H_kv, g, c.d), self.kx[layer_idx, bi].float().transpose(1, 2)).view(c.H_q, -1)
        s_all = torch.cat([s_code, s_ex], 1)
        p_all = torch.exp2(s_all - s_all.max(1, keepdim=True).values)
        p_all = p_all / p_all.sum(1, keepdim=True)
        n = t_hi - lo
        p_c, p_e = p_all[:, :n], p_all[:, n:]
        u_norm = p_c @ z_ord
        oc = (torch.bmm(u_norm.view(c.H_kv, g, c.r_layer), ly.WV.float()) * ly.sV[:, None, None]).view(c.H_q, c.d)
        oc = oc + p_c.sum(1, keepdim=True) * ly.cV_f[kvh]
        oe = torch.bmm(p_e.view(c.H_kv, g, -1), self.vx[layer_idx, bi].float()).view(c.H_q, c.d)
        return oc + oe


def kvbits_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: Any,
    value: Any,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    if isinstance(key, _Sentinel):
        return key.cache.attend(key.layer_idx, query), None
    if isinstance(key, _ChunkSentinel):
        return key.cache.attend_chunk(key, query, attention_mask, scaling), None
    cache = getattr(key, "_kvbits_cache", None)
    if cache is not None:
        delattr(key, "_kvbits_cache")
        if attention_mask is not None and query.shape[2] > 1:
            cache._maybe_init_prefill_padding(attention_mask, key, value, kwargs.get("position_ids"))
    is_causal = query.shape[2] > 1 and attention_mask is None
    o = F.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, dropout_p=dropout,
        is_causal=is_causal, scale=scaling, enable_gqa=(query.shape[1] != key.shape[1]),
    )
    return o.transpose(1, 2).contiguous(), None


def register_attention(name: str = "kvbits") -> None:
    if hasattr(ALL_ATTENTION_FUNCTIONS, "register"):
        ALL_ATTENTION_FUNCTIONS.register(name, kvbits_attention_forward)
    ALL_ATTENTION_FUNCTIONS[name] = kvbits_attention_forward
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

        sdpa_mask = ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]
        if hasattr(ALL_MASK_ATTENTION_FUNCTIONS, "register"):
            ALL_MASK_ATTENTION_FUNCTIONS.register(name, sdpa_mask)
        ALL_MASK_ATTENTION_FUNCTIONS[name] = sdpa_mask
    except (ImportError, KeyError):
        pass
