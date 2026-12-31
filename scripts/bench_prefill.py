"""Benchmark and accuracy verification for KVBits chunked/multi-turn prefill and prefix caching (p0 > 0)."""

from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, CacheLayerMixin, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import kvbits as kvb
from kvbits.cache import _merge_lse, _sdpa_with_lse
from kvbits.common import CACHE, DEV, MODEL, RESULTS, gpu_lock, wiki_tokens
from kvbits.prefill_kernels import HAS_TRITON, merge_lse_triton


def _kl(logits_ref: torch.Tensor, logits_got: torch.Tensor) -> float:
    lp_ref = F.log_softmax(logits_ref.float(), dim=-1)
    lp_got = F.log_softmax(logits_got.float(), dim=-1)
    return float((lp_ref.exp() * (lp_ref - lp_got)).sum(-1).mean())


class _FairPrefixSentinel:
    def __init__(self, layer: "_FairPrefixLayer", k_cur: torch.Tensor, v_cur: torch.Tensor) -> None:
        self.layer = layer
        self.k_cur = k_cur
        self.v_cur = v_cur


class _FairPrefixLayer(CacheLayerMixin):
    """Mask-free preallocated bf16 KV cache using FlashAttention prefix + causal chunk + LSE merge."""

    def __init__(self, B: int, H_kv: int, p_ctx: int, max_q: int, d: int, device: torch.device) -> None:
        super().__init__()
        self.p_ctx = p_ctx
        self.k = torch.randn(B, H_kv, p_ctx + max_q, d, device=device, dtype=torch.bfloat16)
        self.v = torch.randn(B, H_kv, p_ctx + max_q, d, device=device, dtype=torch.bfloat16)
        self.is_initialized = True

    def lazy_initialization(self, k: torch.Tensor) -> None:
        pass

    def update(self, k: torch.Tensor, v: torch.Tensor, cache_kwargs: dict[str, Any] | None = None):
        q_len = k.shape[2]
        self.k[:, :, self.p_ctx : self.p_ctx + q_len] = k
        self.v[:, :, self.p_ctx : self.p_ctx + q_len] = v
        return _FairPrefixSentinel(self, k, v), None

    def get_seq_length(self, cp=None) -> int:
        return self.p_ctx

    def get_max_cache_shape(self) -> int:
        return self.k.shape[2]

    def get_mask_sizes(self, cp: torch.Tensor) -> tuple[int, int]:
        q_len = cp if isinstance(cp, int) else cp.shape[0]
        return self.p_ctx + q_len, 0


def _bf16_fair_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if isinstance(key, _FairPrefixSentinel):
        ly = key.layer
        q = query.contiguous()
        o_pre, l_pre = _sdpa_with_lse(q, ly.k[:, :, : ly.p_ctx], ly.v[:, :, : ly.p_ctx], is_causal=False, scale=scaling)
        o_cur, l_cur = _sdpa_with_lse(q, key.k_cur, key.v_cur, is_causal=True, scale=scaling)
        if q.is_cuda and HAS_TRITON:
            return merge_lse_triton(o_pre, l_pre, o_cur, l_cur, out_bshd=True, out_dtype=q.dtype)[0], None
        o_tot, _ = _merge_lse(o_pre, l_pre, o_cur, l_cur)
        return o_tot.to(q.dtype).transpose(1, 2).contiguous(), None
    o = F.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, dropout_p=dropout,
        is_causal=(query.shape[2] > 1 and attention_mask is None), scale=scaling,
        enable_gqa=(query.shape[1] != key.shape[1]),
    )
    return o.transpose(1, 2).contiguous(), None


@torch.no_grad()
def main() -> None:
    kvb.register_attention()
    if hasattr(ALL_ATTENTION_FUNCTIONS, "register"):
        ALL_ATTENTION_FUNCTIONS.register("bf16_fair", _bf16_fair_attn)
    ALL_ATTENTION_FUNCTIONS["bf16_fair"] = _bf16_fair_attn
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        sdpa_mask = ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]
        if hasattr(ALL_MASK_ATTENTION_FUNCTIONS, "register"):
            ALL_MASK_ATTENTION_FUNCTIONS.register("bf16_fair", sdpa_mask)
        ALL_MASK_ATTENTION_FUNCTIONS["bf16_fair"] = sdpa_mask
    except (ImportError, KeyError):
        pass

    pair = os.environ.get("KVBITS_PAIR", "sector1536_long")
    folded = os.path.join(CACHE, "heal", f"{pair}_folded.pt")
    p_ctx = 32000
    q_grid = [4, 8, 16, 64, 512, 2048, 4096]
    max_len = p_ctx + max(q_grid) + 128

    with gpu_lock():
        tok = AutoTokenizer.from_pretrained(MODEL)
        wiki = wiki_tokens("validation", tok)
        if wiki.numel() < max_len:
            wiki = wiki.repeat((max_len // wiki.numel()) + 2)
        ids_full = wiki[: p_ctx + max(q_grid)].to(DEV).unsqueeze(0)

        codec = kvb.Codec.load(folded, device=DEV)

        # 0) Microbenchmark fused 36-layer decode_layer_chunk (hoisted wv_m, shared scratch, cached cos/sin)
        Zp_bench = torch.randint(0, 256, (1, p_ctx, codec.r // 2), device=DEV, dtype=torch.uint8)
        def run_decode_36l() -> None:
            for l in range(codec.num_layers):
                ly = codec.layers[l]
                wv_m = ly.WV.permute(1, 0, 2).reshape(codec.r_layer, codec.H_kv * codec.d)
                scratch: dict[str, torch.Tensor] = {}
                for t0 in range(4, 31872, 8192):
                    t1 = min(31872, t0 + 8192)
                    cos_sin = codec._get_cos_sin(t0, t1 - t0, DEV)
                    codec.decode_layer_chunk(l, Zp_bench[:, t0:t1], None, torch.bfloat16, wv_m=wv_m, cos_sin=cos_sin, scratch=scratch)
        for _ in range(2):
            run_decode_36l()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(5):
            run_decode_36l()
        e1.record()
        e1.synchronize()
        decode_36l_ms = e0.elapsed_time(e1) / 5.0
        del Zp_bench
        print(f"[microbench] 36L 32k fused decode_layer_chunk: {decode_36l_ms:.1f} ms", flush=True)

        model_kv = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.bfloat16, attn_implementation="kvbits",
        ).to(DEV).eval()

        # 1) Cold 32k prefill: KVBits single-shot vs 4k-chunked
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        c_single = kvb.KVBitsCache(codec, max_len=max_len)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits_single = model_kv(ids_full[:, :p_ctx], past_key_values=c_single, use_cache=True, logits_to_keep=1).logits[:, -1]
        torch.cuda.synchronize()
        kv_single_s = time.perf_counter() - t0
        kv_single_peak_gb = torch.cuda.max_memory_allocated() / 1e9

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        c_chunk = kvb.KVBitsCache(codec, max_len=max_len)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(0, p_ctx, 4096):
            e = min(p_ctx, i + 4096)
            out_c = model_kv(ids_full[:, i:e], past_key_values=c_chunk, use_cache=True, logits_to_keep=1)
        logits_chunk = out_c.logits[:, -1]
        torch.cuda.synchronize()
        kv_chunk_s = time.perf_counter() - t0
        kv_chunk_peak_gb = torch.cuda.max_memory_allocated() / 1e9

        chunk_vs_single_kl = _kl(logits_single, logits_chunk)
        chunk_vs_single_top1 = float((logits_single.argmax(-1) == logits_chunk.argmax(-1)).float().mean())
        print(
            f"[cold 32k] kvbits single: {kv_single_s:.3f}s ({kv_single_peak_gb:.2f} GB) | "
            f"kvbits 4k-chunk: {kv_chunk_s:.3f}s ({kv_chunk_peak_gb:.2f} GB) | "
            f"KL={chunk_vs_single_kl:.4f} top1={chunk_vs_single_top1:.2f}",
            flush=True,
        )

        # 2) save_state / load_state size & reload latency
        with tempfile.TemporaryDirectory() as td:
            st_path = os.path.join(td, "prefix_32k.pt")
            c_single.save_state(st_path)
            st_mb = os.path.getsize(st_path) / 1e6
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c_reloaded = kvb.KVBitsCache.load_state(st_path, codec, max_len=max_len)
            torch.cuda.synchronize()
            reload_ms = (time.perf_counter() - t0) * 1000.0
            del c_reloaded
        print(f"[state IO] 32k prefix state: {st_mb:.1f} MB | load_state -> GPU: {reload_ms:.2f} ms", flush=True)

        # 3) Numerical parity at p0=16384 and p0=32000: small-Q code-space vs large-Q materialize
        parity: dict[str, dict[str, float]] = {}
        for p0 in (16384, 32000):
            base_c = c_single if p0 == 32000 else kvb.KVBitsCache(codec, max_len=max_len)
            if p0 != 32000:
                model_kv(ids_full[:, :p0], past_key_values=base_c, use_cache=True, logits_to_keep=1)
            q_ids = ids_full[:, p0 : p0 + 4]
            c_a = base_c.fork()
            c_a.prefill_code_thresh = 16
            c_b = base_c.fork()
            c_b.prefill_code_thresh = 0
            la = model_kv(q_ids, past_key_values=c_a, use_cache=True).logits
            lb = model_kv(q_ids, past_key_values=c_b, use_cache=True).logits
            rel = float((la.float() - lb.float()).norm() / lb.float().norm())
            kl = _kl(lb, la)
            top1 = float((la.argmax(-1) == lb.argmax(-1)).float().mean())
            parity[f"p0_{p0}"] = {"rel_l2": round(rel, 6), "kl": round(kl, 6), "top1": round(top1, 4)}
            print(f"[parity p0={p0}] code(Q=4) vs mat(Q=4): rel_l2={rel:.3e} KL={kl:.5f} top1={top1:.3f}", flush=True)
            del c_a, c_b
            if p0 != 32000:
                del base_c

        # 4) Turn-2 TTFT sweep on top of 32k prefix (code-space L2-shared vs fused materialized FA)
        kv_turn2: dict[str, dict[str, float]] = {}
        for Q in q_grid:
            q_ids = ids_full[:, p_ctx : p_ctx + Q]

            def time_mode(thresh: int) -> float:
                times: list[float] = []
                for i in range(4):
                    c_t = c_single.fork()
                    c_t.prefill_code_thresh = thresh
                    torch.cuda.synchronize()
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    model_kv(q_ids, past_key_values=c_t, use_cache=True, logits_to_keep=1)
                    e1.record()
                    e1.synchronize()
                    if i > 0:
                        times.append(e0.elapsed_time(e1))
                    del c_t
                return sorted(times)[len(times) // 2]

            row: dict[str, float] = {}
            if Q <= 64:
                row["code_ms"] = round(time_mode(Q), 2)
                row["mat_ms"] = round(time_mode(0), 2)
            else:
                row["mat_ms"] = round(time_mode(0), 2)
            kv_turn2[str(Q)] = row
            print(f"[turn2 Q={Q:4d} @ 32k] {row}", flush=True)

        del c_single, c_chunk, model_kv
        torch.cuda.empty_cache()

        # 5) Exact bf16 reference: cold 32k prefill + Turn-2 TTFT (DynamicCache AND fair mask-free FlashAttention)
        model_bf = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to(DEV).eval()
        torch.cuda.reset_peak_memory_stats()
        bf_cache = DynamicCache()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        bf_logits = model_bf(ids_full[:, :p_ctx], past_key_values=bf_cache, use_cache=True, logits_to_keep=1).logits[:, -1]
        torch.cuda.synchronize()
        bf_single_s = time.perf_counter() - t0
        bf_peak_gb = torch.cuda.max_memory_allocated() / 1e9
        bf_single_kl = _kl(bf_logits, logits_single)
        bf_chunk_kl = _kl(bf_logits, logits_chunk)
        print(
            f"[cold 32k] bf16: {bf_single_s:.3f}s ({bf_peak_gb:.2f} GB) | "
            f"KL(bf16||single)={bf_single_kl:.4f} KL(bf16||4k-chunk)={bf_chunk_kl:.4f}",
            flush=True,
        )

        bf_dyn_turn2: dict[str, float] = {}
        for Q in q_grid:
            q_ids = ids_full[:, p_ctx : p_ctx + Q]
            times = []
            for i in range(4):
                bf_cache.crop(p_ctx)
                torch.cuda.synchronize()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                model_bf(q_ids, past_key_values=bf_cache, use_cache=True, logits_to_keep=1)
                e1.record()
                e1.synchronize()
                if i > 0:
                    times.append(e0.elapsed_time(e1))
            bf_dyn_turn2[str(Q)] = round(sorted(times)[len(times) // 2], 2)
        del bf_cache, model_bf
        torch.cuda.empty_cache()

        model_fair = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.bfloat16, attn_implementation="bf16_fair",
        ).to(DEV).eval()
        L = model_fair.config.num_hidden_layers
        H_kv = model_fair.config.num_key_value_heads
        d = getattr(model_fair.config, "head_dim", model_fair.config.hidden_size // model_fair.config.num_attention_heads)
        fair_cache = Cache(layers=[_FairPrefixLayer(1, H_kv, p_ctx, max(q_grid), d, DEV) for _ in range(L)])
        bf_fair_turn2: dict[str, float] = {}
        for Q in q_grid:
            q_ids = ids_full[:, p_ctx : p_ctx + Q]
            cp = torch.arange(p_ctx, p_ctx + Q, device=DEV)
            times = []
            for i in range(4):
                torch.cuda.synchronize()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                model_fair(q_ids, past_key_values=fair_cache, cache_position=cp, use_cache=True, logits_to_keep=1)
                e1.record()
                e1.synchronize()
                if i > 0:
                    times.append(e0.elapsed_time(e1))
            bf_fair_turn2[str(Q)] = round(sorted(times)[len(times) // 2], 2)
            print(f"[bf16 turn2 Q={Q:4d} @ 32k] dynamic={bf_dyn_turn2[str(Q)]:.2f} ms | fair_fa={bf_fair_turn2[str(Q)]:.2f} ms", flush=True)

        summary = {
            "model": MODEL,
            "pair": pair,
            "p_ctx": p_ctx,
            "decode_36l_32k_ms": round(decode_36l_ms, 2),
            "cold_32k": {
                "bf16_s": round(bf_single_s, 3),
                "bf16_peak_GB": round(bf_peak_gb, 2),
                "kvbits_single_s": round(kv_single_s, 3),
                "kvbits_single_peak_GB": round(kv_single_peak_gb, 2),
                "kvbits_4k_chunk_s": round(kv_chunk_s, 3),
                "kvbits_4k_chunk_peak_GB": round(kv_chunk_peak_gb, 2),
                "kl_single_vs_4k_chunk": round(chunk_vs_single_kl, 5),
                "top1_single_vs_4k_chunk": round(chunk_vs_single_top1, 4),
                "kl_bf16_vs_single": round(bf_single_kl, 5),
                "kl_bf16_vs_4k_chunk": round(bf_chunk_kl, 5),
            },
            "state_io": {
                "prefix_32k_MB": round(st_mb, 2),
                "reload_ms": round(reload_ms, 2),
            },
            "parity_code_vs_mat": parity,
            "turn2_kvbits_ms": kv_turn2,
            "turn2_bf16_dynamic_ms": bf_dyn_turn2,
            "turn2_bf16_fair_fa_ms": bf_fair_turn2,
        }
        os.makedirs(RESULTS, exist_ok=True)
        out_path = os.path.join(RESULTS, f"bench_prefill_{pair}_S{p_ctx}.json")
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=1)
        print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
