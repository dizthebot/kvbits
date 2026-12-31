"""CPU unit test for kvbits.py: verifies drop-in Hugging Face model.generate() with KVBitsCache,
folded encoder/decoder equivalence, band-sharded codecs, and Checkpoint save/load roundtrip."""

from collections import Counter
import os
import tempfile
import weakref

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import kvbits as kvb
from kvbits.decode_kernel import Layer


def _rope_theta(cfg: Qwen3Config) -> float:
    theta = getattr(cfg, "rope_theta", None)
    if theta is not None:
        return float(theta)
    return float(cfg.rope_parameters["rope_theta"])


def _make_dummy_codec(cfg: Qwen3Config, r: int, r_layer: int, g: int,
                      sinks: int = 4, window: int = 32, block: int = 8) -> kvb.Codec:
    torch.manual_seed(0)
    L, H_kv, H_q, d = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.num_attention_heads, cfg.head_dim
    slices = kvb.band_slices(L, r, r_layer, g)
    lys, E_f, sE = [], [], []
    for l in range(L):
        WK = torch.randn(H_kv, d, r_layer).half() * 0.05
        WV = torch.randn(H_kv, r_layer, d).half() * 0.05
        g2, s2 = slices[l][0] // 2, slices[l][1] // 2
        lys.append(Layer(
            WK, WV, torch.ones(H_kv), torch.ones(H_kv),
            torch.randn(H_kv, d) * 0.01, torch.randn(H_kv, d) * 0.01,
            torch.zeros(H_kv * d), torch.zeros(H_kv * d), torch.randn(H_kv, d) * 0.05,
            g2=g2, s2=s2,
        ))
        E_f.append((torch.randn(2 * H_kv * d, r_layer) * 0.1).half())
        sE.append(0.5)
    return kvb.Codec(
        layers=lys, E_f=E_f, sE=sE, e_bias=torch.zeros(r),
        r=r, r_layer=r_layer, g=g, levels=16, theta=_rope_theta(cfg),
        H_kv=H_kv, H_q=H_q, d=d, sinks=sinks, window=window, block=block, slices=slices,
    )


def test_cache_released_without_cyclic_gc() -> None:
    cfg = Qwen3Config(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    codec = _make_dummy_codec(cfg, 256, 128, 64)
    cache = kvb.KVBitsCache(codec, max_len=256)
    refs = [weakref.ref(obj) for obj in (cache, cache.Zp, cache.kx, cache.vx)]
    assert cache.layers[0].get_seq_length() == 0
    del cache
    assert all(ref() is None for ref in refs)


def test_hf_generate_dense_and_band() -> None:
    kvb.register_attention()
    torch.manual_seed(42)
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
        attn_implementation="kvbits",
    )
    model = Qwen3ForCausalLM(cfg).float().eval().requires_grad_(False)
    prompt = torch.randint(0, 128, (1, 96))

    for r, rl, g in [(256, 256, 256), (256, 128, 64)]:
        codec = _make_dummy_codec(cfg, r, rl, g)
        # Roundtrip save/load
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "codec.pt")
            codec.save(p)
            codec2 = kvb.Codec.load(p, device="cpu")
        cache = kvb.KVBitsCache(codec2, max_len=256, dtype=torch.float32)
        with torch.no_grad():
            out = model.generate(prompt, max_new_tokens=20, do_sample=False, past_key_values=cache, use_cache=True)
        assert out.shape == (1, 116)
        assert cache.get_seq_length() == 115  # generate runs forward on tokens 0..114 to predict token 115
        # Verify codes were actually written for prefill + flushed block
        assert cache.Zp[0, : 96 - 32 + 16].abs().sum() > 0
        print(f"ok hf_generate r={r} r_layer={rl} g={g} -> shape {tuple(out.shape)}, seq_len={cache.get_seq_length()}")
    # Batched generation (B=2) must match B=1 token-for-token
    codec_b = _make_dummy_codec(cfg, 256, 128, 64)
    p2 = torch.cat([prompt, prompt], 0)
    c1 = kvb.KVBitsCache(codec_b, max_len=256, batch_size=1, dtype=torch.float32)
    c2 = kvb.KVBitsCache(codec_b, max_len=256, batch_size=2, dtype=torch.float32)
    with torch.no_grad():
        o1 = model.generate(prompt, max_new_tokens=20, do_sample=False, past_key_values=c1, use_cache=True)
        o2 = model.generate(p2, max_new_tokens=20, do_sample=False, past_key_values=c2, use_cache=True)
    assert torch.equal(o2[0], o1[0]) and torch.equal(o2[1], o1[0])
    print("ok hf_generate batched B=2 matches B=1 exactly")


def test_folded_encoder_exactness() -> None:
    """Verify folding L * w into E_f and -c @ E into e_bias equals unfolded (layer_target - c) @ E."""
    from kvbits import codes as cd
    from kvbits.shared import Shared

    torch.manual_seed(7)
    L, H, d, r, rl, g = 4, 2, 16, 256, 128, 64
    D = H * d
    slices = kvb.band_slices(L, r, rl, g)
    idxs = kvb.band_indices(slices, torch.device("cpu"))
    L_mats = [(torch.randn(H, d, d) * 0.5, torch.randn(H, d, d) * 0.5) for _ in range(L)]
    Li_mats = [(torch.linalg.inv(a), torch.linalg.inv(b)) for a, b in L_mats]
    sh = Shared(
        Gk=torch.empty(0), W=torch.empty(0), c=torch.randn(2 * L * D) * 0.2,
        L=L_mats, Li=Li_mats, w=torch.rand(2 * L) + 0.5, mu=[torch.randn(H, d) * 0.3 for _ in range(L)],
        levels=16, search=0, theta=1e6, H=H, d=d,
    )
    E_raw = [torch.randn(2 * D, rl) * 0.1 for _ in range(L)]
    D_raw = [torch.randn(rl, 2 * D) * 0.1 for _ in range(L)]
    with tempfile.TemporaryDirectory() as td:
        sp, hp = os.path.join(td, "sh.pt"), os.path.join(td, "hp.pt")
        torch.save(sh.__dict__, sp)
        torch.save({"E": E_raw, "D": D_raw, "r": r, "r_layer": rl, "g": g}, hp)
        codec = kvb.Codec.from_heal(sp, hp, H_q=4, device="cpu")
    n = 32
    pos = torch.arange(100, 100 + n)
    h_ref = torch.zeros(n, r)
    h_got = codec.e_bias.unsqueeze(0).expand(n, -1).clone()
    for l in range(L):
        k, v = torch.randn(n, H, d), torch.randn(n, H, d)
        y = sh.layer_target(l, k, v, pos) - sh.c[sh.cols(l)]
        h_ref.index_add_(1, idxs[l], y @ E_raw[l])
        codec.encode_layer_into(h_got, l, k, v, pos)
    rel = float((h_got - h_ref).norm() / h_ref.norm())
    assert rel < 2e-3, f"folded encoder mismatch: {rel}"
    print(f"ok folded_encoder_exactness rel_err={rel:.2e}")


class _TagRecordingCodec(kvb.Codec):
    """Records (source_token_tag, supplied_rope_pos) per encoded row to audit cache indexing invariants."""

    def encode_layer_into(self, h: torch.Tensor, l: int, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor) -> None:
        k_tags = k[:, 0, 0].round().long()
        v_tags = v[:, 0, 0].round().long()
        assert torch.equal(k_tags, v_tags), f"K/V tag mismatch at layer {l}: {k_tags} vs {v_tags}"
        if l == 0:
            h[:, 0] = k_tags.float()
            h[:, 1] = pos.float()
        else:
            assert torch.equal(h[:, 0].long(), k_tags), f"Cross-layer tag mismatch at layer {l}"
            assert torch.equal(h[:, 1].long(), pos.long()), f"Cross-layer pos mismatch at layer {l}"

    def quantize_pack(self, h: torch.Tensor) -> torch.Tensor:
        # Pack (tag + 1, pos + 1) as uint16 little-endian inside the first 4 bytes so unwritten zeros stay (0, 0)
        out = torch.zeros(h.shape[0], self.r // 2, dtype=torch.uint8, device=h.device)
        tags = (h[:, 0].round().long() + 1).clamp(0, 65535)
        poss = (h[:, 1].round().long() + 1).clamp(0, 65535)
        out[:, 0] = (tags & 0xFF).to(torch.uint8)
        out[:, 1] = ((tags >> 8) & 0xFF).to(torch.uint8)
        out[:, 2] = (poss & 0xFF).to(torch.uint8)
        out[:, 3] = ((poss >> 8) & 0xFF).to(torch.uint8)
        return out


def _unpack_recorded(zp_row: torch.Tensor) -> tuple[list[int], list[int]]:
    tags = (zp_row[:, 0].long() | (zp_row[:, 1].long() << 8)) - 1
    poss = (zp_row[:, 2].long() | (zp_row[:, 3].long() << 8)) - 1
    return tags.tolist(), poss.tolist()


def test_ring_eviction_and_short_prefill_regression() -> None:
    """Regression test for first-eviction ring-buffer overwrite (pos 4 duplicated / pos 8 lost) and short-prefill flushes."""
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
        attn_implementation="kvbits",
    )
    # 1) Exact multiset + coded-position tag invariant across all boundary geometries
    schedules = [
        (4, 32, 8, [1, 4, 35, 36, 37, 96], 48),
        (4, 128, 16, [4, 131, 132, 133, 149], 160),
        (0, 32, 8, [1, 31, 32, 33, 96], 48),
        (8, 32, 8, [4, 39, 40, 41, 96], 48),
    ]
    for sinks, window, block, starts, extra_steps in schedules:
        base = _make_dummy_codec(cfg, r=64, r_layer=64, g=64, sinks=sinks, window=window, block=block)
        rec = _TagRecordingCodec(**base.__dict__)
        for n0 in starts:
            total = n0 + extra_steps
            seq = torch.arange(total, dtype=torch.float32).view(1, 1, total, 1).expand(1, rec.H_kv, total, rec.d).clone()
            cache = kvb.KVBitsCache(rec, max_len=total + block, dtype=torch.float32)
            for l in range(rec.num_layers):
                cache._update_layer(seq[:, :, :n0], seq[:, :, :n0], l)
            for p in range(n0, total):
                for l in range(rec.num_layers):
                    cache._update_layer(seq[:, :, p : p + 1], seq[:, :, p : p + 1], l)
                n_exact = min(p + 1, sinks + window)
                hi = max(sinks, p - window + 1)
                expected_exact = (
                    Counter(range(p + 1)) if p + 1 <= sinks + window
                    else Counter(range(sinks)) + Counter(range(hi, p + 1))
                )
                for l in range(rec.num_layers):
                    got_k = Counter(cache.kx[l, 0, 0, :n_exact, 0].round().long().tolist())
                    got_v = Counter(cache.vx[l, 0, 0, :n_exact, 0].round().long().tolist())
                    assert got_k == expected_exact, (
                        f"geom={sinks}/{window}/{block} start={n0} p={p} exact K mismatch: "
                        f"missing={list((expected_exact - got_k).elements())} extra={list((got_k - expected_exact).elements())}"
                    )
                    assert got_v == expected_exact
                if hi > sinks:
                    tags, poss = _unpack_recorded(cache.Zp[0, sinks:hi])
                    want = list(range(sinks, hi))
                    assert tags == want, f"geom={sinks}/{window}/{block} start={n0} p={p} coded tags {tags[:8]} != {want[:8]}"
                    assert poss == want, f"geom={sinks}/{window}/{block} start={n0} p={p} coded pos {poss[:8]} != {want[:8]}"

    # 2) Frozen-KV replay invariance across prefill/decode splits (including 132 vs 133 and 4 vs 133 on 4/128/16)
    torch.manual_seed(123)
    for sinks, window, block, pairs in [
        (4, 32, 8, [(36, 38), (4, 38), (35, 50)]),
        (4, 128, 16, [(132, 134), (4, 134), (131, 150)]),
    ]:
        codec = _make_dummy_codec(cfg, r=256, r_layer=128, g=64, sinks=sinks, window=window, block=block)
        max_end = max(end for _, end in pairs)
        kv_frozen = [
            (torch.randn(1, codec.H_kv, max_end, codec.d), torch.randn(1, codec.H_kv, max_end, codec.d))
            for _ in range(codec.num_layers)
        ]
        q = torch.randn(1, codec.H_q, 1, codec.d)

        def _replay(n_pre: int, end: int) -> kvb.KVBitsCache:
            c = kvb.KVBitsCache(codec, max_len=max_end + 32, dtype=torch.float32)
            for i, j in [(0, n_pre)] + [(t, t + 1) for t in range(n_pre, end)]:
                for l, (k, v) in enumerate(kv_frozen):
                    c._update_layer(k[:, :, i:j], v[:, :, i:j], l)
            assert c.get_seq_length() == end
            return c

        for n_pre, end in pairs:
            ca = _replay(n_pre, end)
            cb = _replay(end - 1, end)
            vis = slice(sinks, end - window)
            assert torch.equal(ca.Zp[:, vis], cb.Zp[:, vis]), f"Visible Zp mismatch for {n_pre} vs {end - 1} -> {end}"
            assert torch.equal(ca.kx, cb.kx), f"Exact kx mismatch for {n_pre} vs {end - 1} -> {end}"
            assert torch.equal(ca.vx, cb.vx), f"Exact vx mismatch for {n_pre} vs {end - 1} -> {end}"
            for l in range(codec.num_layers):
                diff = float((ca.attend(l, q) - cb.attend(l, q)).abs().max())
                assert diff < 1e-6, f"Attention output mismatch ({diff}) for {n_pre} vs {end - 1} -> {end} layer {l}"
    print("ok ring_eviction_and_short_prefill_regression")


def test_left_padded_batch_regression() -> None:
    """Regression test for left-padded batches: masked pad-ID invariance (2D & 4D masks) and unpadded B=1 parity."""
    kvb.register_attention()
    torch.manual_seed(99)
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
        attn_implementation="kvbits",
    )
    model = Qwen3ForCausalLM(cfg).float().eval().requires_grad_(False)
    codec = _make_dummy_codec(cfg, r=256, r_layer=128, g=64, sinks=4, window=32, block=8)

    # 1) Changing ONLY masked left-pad token IDs (8 pads spanning 4 sinks + 4 coded slots) must change logits by 0.0
    pre_len, decode_steps = 44, 12
    full_a = torch.randint(10, 120, (2, pre_len + decode_steps))
    full_b = full_a.clone()
    full_a[0, :8] = 2
    full_b[0, :8] = 125
    full_mask = torch.ones(2, pre_len + decode_steps, dtype=torch.long)
    full_mask[0, :8] = 0

    def _step_inputs(ids: torch.Tensor, mask: torch.Tensor, offset: int, explicit_4d: bool) -> dict[str, object]:
        positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
        attn_mask: torch.Tensor = mask
        if explicit_4d:
            t = torch.arange(mask.size(1), device=mask.device)
            causal = t[None, :] <= t[offset:, None]
            attn_mask = causal[None, None] & mask[:, None, None, :].bool()
        return {
            "input_ids": ids[:, offset:],
            "position_ids": positions[:, offset:],
            "attention_mask": attn_mask,
            "use_cache": True,
        }

    for explicit_4d in (False, True):
        ca = kvb.KVBitsCache(codec, max_len=128, batch_size=2, dtype=torch.float32)
        cb = kvb.KVBitsCache(codec, max_len=128, batch_size=2, dtype=torch.float32)
        offsets = [(0, pre_len)] + [(pre_len + s, pre_len + s + 1) for s in range(decode_steps)]
        with torch.no_grad():
            for off, end in offsets:
                la = model(**_step_inputs(full_a[:, :end], full_mask[:, :end], off, explicit_4d), past_key_values=ca).logits[:, -1]
                lb = model(**_step_inputs(full_b[:, :end], full_mask[:, :end], off, explicit_4d), past_key_values=cb).logits[:, -1]
                max_diff = float((la - lb).abs().max())
                assert max_diff == 0.0, f"explicit_4d={explicit_4d} step {off}->{end} masked pad leak: max_diff={max_diff}"

    # 2) Left-padded B=2 batch (with mixed dense/compressed rows crossing eviction at different steps) matches standalone unpadded B=1
    len0, len1, pad0 = 28, 40, 12  # row 0 valid=28 (<36, dense at prefill, evicts mid-decode); row 1 valid=40 (>36, compressed at prefill)
    p0 = torch.randint(5, 120, (1, len0))
    p1 = torch.randint(5, 120, (1, len1))
    batched_ids = torch.cat([torch.cat([torch.full((1, pad0), 127, dtype=torch.long), p0], dim=1), p1], dim=0)
    batched_mask = torch.ones(2, len1, dtype=torch.long)
    batched_mask[0, :pad0] = 0

    c_row0 = kvb.KVBitsCache(codec, max_len=128, batch_size=1, dtype=torch.float32)
    c_row1 = kvb.KVBitsCache(codec, max_len=128, batch_size=1, dtype=torch.float32)
    c_batch = kvb.KVBitsCache(codec, max_len=128, batch_size=2, dtype=torch.float32)
    with torch.no_grad():
        out0 = model.generate(p0, max_new_tokens=20, do_sample=False, past_key_values=c_row0, use_cache=True)
        out1 = model.generate(p1, max_new_tokens=20, do_sample=False, past_key_values=c_row1, use_cache=True)
        out_b = model.generate(
            batched_ids, attention_mask=batched_mask, max_new_tokens=20,
            do_sample=False, past_key_values=c_batch, use_cache=True,
        )
    assert torch.equal(out_b[0, pad0:], out0[0]), f"Row 0 left-padded generate mismatch:\n{out_b[0, pad0:]}\nvs\n{out0[0]}"
    assert torch.equal(out_b[1], out1[0]), f"Row 1 batched generate mismatch:\n{out_b[1]}\nvs\n{out1[0]}"
    print("ok left_padded_batch_regression (2D/4D mask invariance + B=1 parity)")


def test_from_pretrained_local_and_hub() -> None:
    """Verify Codec.from_pretrained and Codec.load with local file, local directory + config.json, and HF Hub repo ID."""
    import json
    from unittest.mock import patch
    import huggingface_hub

    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
    )
    codec = _make_dummy_codec(cfg, r=256, r_layer=128, g=64)
    with tempfile.TemporaryDirectory() as td:
        pt_name = "kvbits_dummy_folded.pt"
        pt_path = os.path.join(td, pt_name)
        cfg_path = os.path.join(td, "config.json")
        codec.save(pt_path)
        with open(cfg_path, "w") as f:
            json.dump({"library_name": "kvbits", "codec_file": pt_name}, f)

        # 1) Direct file path and local directory
        c_file = kvb.Codec.from_pretrained(pt_path, device="cpu")
        c_dir = kvb.Codec.from_pretrained(td, device="cpu")
        assert torch.equal(c_file.E_f[0], codec.E_f[0]) and torch.equal(c_dir.E_f[0], codec.E_f[0])

        # 2) Mocked HF Hub repo_id via both Codec.from_pretrained and Codec.load
        calls: list[tuple[str, str]] = []

        def _fake_download(repo_id: str, filename: str, **kwargs: object) -> str:
            calls.append((repo_id, filename))
            if filename == "config.json":
                return cfg_path
            if filename == pt_name:
                return pt_path
            raise FileNotFoundError(filename)

        with patch.object(huggingface_hub, "hf_hub_download", side_effect=_fake_download):
            c_hub1 = kvb.Codec.from_pretrained("lucianbicsi/kvbits-dummy", device="cpu")
            c_hub2 = kvb.Codec.load("lucianbicsi/kvbits-dummy", device="cpu")
        assert torch.equal(c_hub1.E_f[0], codec.E_f[0]) and torch.equal(c_hub2.E_f[0], codec.E_f[0])
        assert calls == [
            ("lucianbicsi/kvbits-dummy", "config.json"),
            ("lucianbicsi/kvbits-dummy", pt_name),
            ("lucianbicsi/kvbits-dummy", "config.json"),
            ("lucianbicsi/kvbits-dummy", pt_name),
        ]
    print("ok from_pretrained_local_and_hub")


def test_sdpa_lse_and_merge_exactness() -> None:
    """Verify _sdpa_with_lse + _merge_lse match dense SDPA across GQA, causal, multi-chunk, and all-masked rows."""
    torch.manual_seed(11)
    B, H_q, H_kv, Q, S1, S2, d = 2, 8, 2, 37, 29, 43, 16
    g = H_q // H_kv
    scale = d ** -0.5
    q = torch.randn(B, H_q, Q, d)
    k1, v1 = torch.randn(B, H_kv, S1, d), torch.randn(B, H_kv, S1, d)
    k2, v2 = torch.randn(B, H_kv, S2, d), torch.randn(B, H_kv, S2, d)
    kc, vc = torch.randn(B, H_kv, Q, d), torch.randn(B, H_kv, Q, d)

    # Full ground truth: [k1 | k2 | causal kc]
    k_all = torch.cat([k1, k2, kc], dim=2).repeat_interleave(g, dim=1)
    v_all = torch.cat([v1, v2, vc], dim=2).repeat_interleave(g, dim=1)
    qi = torch.arange(Q)[:, None]
    ki = torch.arange(S1 + S2 + Q)[None, :]
    mask = ki <= (S1 + S2 + qi)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, scale=scale)

    o1, l1 = kvb.cache._sdpa_with_lse(q, k1, v1, is_causal=False, scale=scale, q_chunk=16)
    o2, l2 = kvb.cache._sdpa_with_lse(q, k2, v2, is_causal=False, scale=scale, q_chunk=16)
    oc, lc = kvb.cache._sdpa_with_lse(q, kc, vc, is_causal=True, scale=scale, q_chunk=16)
    o_m, l_m = kvb.cache._merge_lse(o1, l1, o2, l2)
    o_m, l_m = kvb.cache._merge_lse(o_m, l_m, oc, lc)
    rel = float((o_m - ref).norm() / ref.norm())
    assert rel < 1e-5, f"_sdpa_with_lse/_merge_lse mismatch: {rel}"

    # All-masked row + NaN output guard in _merge_lse
    m_all_false = torch.zeros(B, 1, Q, S1, dtype=torch.bool)
    m_all_false[:, :, 1:, :] = True
    o_e, l_e = kvb.cache._sdpa_with_lse(q, k1, v1, is_causal=False, scale=scale, attn_mask=m_all_false, q_chunk=16)
    assert torch.isinf(l_e[:, :, 0]).all() and (l_e[:, :, 0] < 0).all()
    assert torch.isfinite(o_e).all()
    o_e_nan = o_e.clone()
    o_e_nan[:, :, 0, :] = float("nan")
    o_safe, l_safe = kvb.cache._merge_lse(o_e_nan, l_e, o2, l2)
    assert torch.isfinite(o_safe).all() and torch.isfinite(l_safe).all()
    assert float((o_safe[:, :, 0] - o2[:, :, 0]).abs().max()) < 1e-6
    print(f"ok sdpa_lse_and_merge_exactness rel_err={rel:.2e}")


def test_decode_layer_chunk_parity() -> None:
    """Verify Codec.decode_layer_chunk + _sdpa_with_lse matches KVBitsCache._attend_cpu across dense, band, and cyclic wrap."""
    torch.manual_seed(17)
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
    )
    for r, rl, g, cyclic in [(256, 256, 256, False), (256, 128, 64, False), (256, 128, 64, True)]:
        codec = _make_dummy_codec(cfg, r, rl, g)
        if cyclic:
            codec.cyclic = True
            codec.slices = kvb.band_slices(cfg.num_hidden_layers, r, rl, g, cyclic=True)
            codec.idx = kvb.band_indices(codec.slices, codec.device, r=r)
            for l, ly in enumerate(codec.layers):
                ly.g2, ly.s2 = codec.slices[l][0] // 2, codec.slices[l][1] // 2
        cache = kvb.KVBitsCache(codec, max_len=128, dtype=torch.float32)
        cache.Zp[:, :80].random_(0, 256)
        cache.kx.normal_()
        cache.vx.normal_()
        t_lo, t_hi = 4, 48
        pos = torch.arange(t_lo, t_hi)
        q = torch.randn(1, codec.H_q, 1, codec.d)
        scale = codec.d ** -0.5
        for l in range(cfg.num_hidden_layers):
            ref = cache._attend_cpu(l, 0, q[0, :, 0], t_hi, t_lo=t_lo)
            kc, vc = codec.decode_layer_chunk(l, cache.Zp[:, t_lo:t_hi], pos, torch.float32)
            o_c, l_c = kvb.cache._sdpa_with_lse(q, kc, vc, is_causal=False, scale=scale)
            o_e, l_e = kvb.cache._sdpa_with_lse(q, cache.kx[l], cache.vx[l], is_causal=False, scale=scale)
            got = kvb.cache._merge_lse(o_c, l_c, o_e, l_e)[0][0, :, 0]
            rel = float((got - ref).norm() / ref.norm())
            assert rel < 1e-5, f"decode_layer_chunk mismatch cyclic={cyclic} l={l}: {rel}"
    print("ok decode_layer_chunk_parity (dense, open band, cyclic wrap)")


def test_chunked_prefill_tag_invariants() -> None:
    """Verify zero lost/duplicated tokens across mixed prefill/chunk/decode schedules and boundary geometries."""
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
        attn_implementation="kvbits",
    )
    schedules = [
        (4, 32, 8, [4, 1, 1, 30, 5, 1, 1, 1, 17, 1, 20, 40]),
        (4, 32, 8, [40, 1, 1, 1, 1, 12, 1, 1, 33, 7]),
        (4, 128, 16, [10, 50, 72, 1, 1, 16, 15, 2, 140]),
        (0, 32, 8, [3, 5, 24, 1, 1, 1, 35, 10]),
        (8, 32, 8, [6, 4, 30, 1, 1, 1, 1, 1, 11, 20]),
        (4, 32, 8, [2, 1, 1, 1, 1, 45, 3, 1, 1, 50]),
    ]
    for sinks, window, block, steps in schedules:
        base = _make_dummy_codec(cfg, r=64, r_layer=64, g=64, sinks=sinks, window=window, block=block)
        rec = _TagRecordingCodec(**base.__dict__)
        total = sum(steps)
        seq = torch.arange(total, dtype=torch.float32).view(1, 1, total, 1).expand(1, rec.H_kv, total, rec.d).clone()
        cache = kvb.KVBitsCache(rec, max_len=total + block, dtype=torch.float32)
        p = 0
        for step_len in steps:
            for l in range(rec.num_layers):
                cache._update_layer(seq[:, :, p : p + step_len], seq[:, :, p : p + step_len], l)
            p += step_len
            assert cache.get_seq_length() == p
            n_exact = min(p, sinks + window)
            hi = max(sinks, p - window)
            expected_exact = (
                Counter(range(p)) if p <= sinks + window
                else Counter(range(sinks)) + Counter(range(hi, p))
            )
            for l in range(rec.num_layers):
                got_k = Counter(cache.kx[l, 0, 0, :n_exact, 0].round().long().tolist())
                got_v = Counter(cache.vx[l, 0, 0, :n_exact, 0].round().long().tolist())
                assert got_k == expected_exact, (
                    f"geom={sinks}/{window}/{block} steps={steps} p={p} exact K mismatch: "
                    f"missing={list((expected_exact - got_k).elements())} extra={list((got_k - expected_exact).elements())}"
                )
                assert got_v == expected_exact
            if hi > sinks:
                tags, poss = _unpack_recorded(cache.Zp[0, sinks:hi])
                want = list(range(sinks, hi))
                assert tags == want, f"geom={sinks}/{window}/{block} p={p} coded tags mismatch"
                assert poss == want, f"geom={sinks}/{window}/{block} p={p} coded pos mismatch"
    print("ok chunked_prefill_tag_invariants")


def test_chunked_and_multiturn_frozen_kv_parity() -> None:
    """Verify exact Zp, kx, vx, and attention parity across single-shot, chunked prefill, and multi-turn decode->chunk."""
    torch.manual_seed(2026)
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
    )
    codec = _make_dummy_codec(cfg, r=256, r_layer=128, g=64, sinks=4, window=32, block=8)
    total = 110
    kv_frozen = [
        (torch.randn(1, codec.H_kv, total, codec.d), torch.randn(1, codec.H_kv, total, codec.d))
        for _ in range(codec.num_layers)
    ]
    q_tail = torch.randn(1, codec.H_q, 10, codec.d)

    def _run_schedule(spans: list[int]) -> tuple[kvb.KVBitsCache, list[torch.Tensor]]:
        c = kvb.KVBitsCache(codec, max_len=total + 32, dtype=torch.float32)
        p = 0
        outs: list[torch.Tensor] = []
        for idx, n in enumerate(spans):
            last_outs: list[torch.Tensor] = []
            for l, (k, v) in enumerate(kv_frozen):
                res, _ = c._update_layer(k[:, :, p : p + n], v[:, :, p : p + n], l)
                if idx == len(spans) - 1:
                    assert isinstance(res, kvb.cache._ChunkSentinel)
                    last_outs.append(c.attend_chunk(res, q_tail, None, codec.d ** -0.5))
            if idx == len(spans) - 1:
                outs = last_outs
            p += n
        assert c.get_seq_length() == total
        return c, outs

    # All end with a 10-token chunk at p0=100 after different prefill/decode histories
    c_ref, o_ref = _run_schedule([100, 10])
    for spans in (
        [20, 20, 20, 20, 20, 10],
        [40, 1, 1, 1, 1, 1, 17, 1, 1, 1, 35, 10],
        [10, 1, 1, 1, 1, 1, 30, 1, 1, 53, 10],
        [4, 32, 1, 1, 1, 1, 30, 30, 10],
    ):
        c_got, o_got = _run_schedule(spans)
        vis = slice(codec.sinks, total - codec.window)
        assert torch.equal(c_got.Zp[:, vis], c_ref.Zp[:, vis]), f"Zp mismatch for spans={spans}"
        assert torch.equal(c_got.kx, c_ref.kx), f"kx mismatch for spans={spans}"
        assert torch.equal(c_got.vx, c_ref.vx), f"vx mismatch for spans={spans}"
        for l in range(codec.num_layers):
            diff = float((o_got[l] - o_ref[l]).abs().max())
            assert diff < 1e-6, f"attend_chunk mismatch ({diff}) for spans={spans} layer={l}"
    print("ok chunked_and_multiturn_frozen_kv_parity")


def test_multiturn_generate_fork_and_state_io() -> None:
    """Verify Qwen3ForCausalLM chunked prefill, multi-turn generate(), batched B=2, fork(), save/load_state(), and padded multi-turn."""
    kvb.register_attention()
    torch.manual_seed(77)
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
        attn_implementation="kvbits",
    )
    model = Qwen3ForCausalLM(cfg).float().eval().requires_grad_(False)
    codec = _make_dummy_codec(cfg, r=256, r_layer=128, g=64, sinks=4, window=32, block=8)

    turn1 = torch.randint(5, 120, (1, 48))
    turn2 = torch.randint(5, 120, (1, 18))
    turn3 = torch.randint(5, 120, (1, 12))

    with torch.no_grad():
        # 1) Turn 1 -> generate 5 -> Turn 2 -> generate 5 -> Turn 3 -> generate 5
        c_mt = kvb.KVBitsCache(codec, max_len=256, dtype=torch.float32)
        seq = model.generate(turn1, max_new_tokens=5, do_sample=False, past_key_values=c_mt, use_cache=True)
        assert c_mt.get_seq_length() == 48 + 4
        # Feed last generated token + turn2 (or feed turn2 after generating directly with full seq)
        seq2 = model.generate(torch.cat([seq, turn2], dim=1), max_new_tokens=6, do_sample=False, past_key_values=c_mt, use_cache=True)
        assert seq2.shape[1] == seq.shape[1] + 18 + 6
        seq3 = model.generate(torch.cat([seq2, turn3], dim=1), max_new_tokens=6, do_sample=False, past_key_values=c_mt, use_cache=True)
        assert seq3.shape[1] == seq2.shape[1] + 12 + 6

        # 2) Chunked prefill + fork (B=1->1 and B=1->2) + save_state/load_state bit-exact parity
        prefix = torch.randint(5, 120, (1, 64))
        c_pre = kvb.KVBitsCache(codec, max_len=256, dtype=torch.float32)
        for i in range(0, 64, 16):
            model(prefix[:, i : i + 16], past_key_values=c_pre, use_cache=True)
        assert c_pre.get_seq_length() == 64

        c_fork1 = c_pre.fork()
        c_fork2 = c_pre.fork(batch_size=2)
        with tempfile.TemporaryDirectory() as td:
            sp = os.path.join(td, "prefix_state.pt")
            c_pre.save_state(sp)
            c_load1 = kvb.KVBitsCache.load_state(sp, codec, max_len=256)
            c_load2 = kvb.KVBitsCache.load_state(sp, codec, max_len=256, batch_size=2)

        suffix = torch.randint(5, 120, (1, 14))
        full_in = torch.cat([prefix, suffix], dim=1)
        out_orig = model.generate(full_in, max_new_tokens=10, do_sample=False, past_key_values=c_pre, use_cache=True)
        out_fork1 = model.generate(full_in, max_new_tokens=10, do_sample=False, past_key_values=c_fork1, use_cache=True)
        out_load1 = model.generate(full_in, max_new_tokens=10, do_sample=False, past_key_values=c_load1, use_cache=True)
        out_fork2 = model.generate(full_in.repeat(2, 1), max_new_tokens=10, do_sample=False, past_key_values=c_fork2, use_cache=True)
        out_load2 = model.generate(full_in.repeat(2, 1), max_new_tokens=10, do_sample=False, past_key_values=c_load2, use_cache=True)
        assert torch.equal(out_fork1, out_orig)
        assert torch.equal(out_load1, out_orig)
        assert torch.equal(out_fork2[0], out_orig[0]) and torch.equal(out_fork2[1], out_orig[0])
        assert torch.equal(out_load2[0], out_orig[0]) and torch.equal(out_load2[1], out_orig[0])

        # 3) Left-padded multi-turn batch matches standalone unpadded B=1 token-for-token
        len0, len1, pad0 = 28, 40, 12
        p0, p1 = torch.randint(5, 120, (1, len0)), torch.randint(5, 120, (1, len1))
        t2_0, t2_1 = torch.randint(5, 120, (1, 10)), torch.randint(5, 120, (1, 10))
        batched_t1 = torch.cat([torch.cat([torch.full((1, pad0), 127, dtype=torch.long), p0], dim=1), p1], dim=0)
        mask_t1 = torch.ones(2, len1, dtype=torch.long)
        mask_t1[0, :pad0] = 0
        pos_t1 = (mask_t1.cumsum(-1) - 1).masked_fill(mask_t1 == 0, 1)
        batched_t2 = torch.cat([t2_0, t2_1], dim=0)
        mask_t2 = torch.cat([mask_t1, torch.ones(2, 10, dtype=torch.long)], dim=1)

        c0 = kvb.KVBitsCache(codec, max_len=256, batch_size=1, dtype=torch.float32)
        c1 = kvb.KVBitsCache(codec, max_len=256, batch_size=1, dtype=torch.float32)
        cb = kvb.KVBitsCache(codec, max_len=256, batch_size=2, dtype=torch.float32)
        model(p0, past_key_values=c0, use_cache=True)
        model(p1, past_key_values=c1, use_cache=True)
        model(batched_t1, attention_mask=mask_t1, position_ids=pos_t1, past_key_values=cb, use_cache=True)
        g0 = model.generate(torch.cat([p0, t2_0], dim=1), max_new_tokens=10, do_sample=False, past_key_values=c0, use_cache=True)
        g1 = model.generate(torch.cat([p1, t2_1], dim=1), max_new_tokens=10, do_sample=False, past_key_values=c1, use_cache=True)
        gb = model.generate(
            torch.cat([batched_t1, batched_t2], dim=1), attention_mask=mask_t2,
            max_new_tokens=10, do_sample=False, past_key_values=cb, use_cache=True,
        )
        assert torch.equal(gb[0, pad0:], g0[0]), f"Padded multi-turn row 0 mismatch:\n{gb[0, pad0:]}\nvs\n{g0[0]}"
        assert torch.equal(gb[1], g1[0]), f"Padded multi-turn row 1 mismatch:\n{gb[1]}\nvs\n{g1[0]}"
        # Ensure masked pad token changes do not leak across Turn 2 either
        batched_t1_alt = batched_t1.clone()
        batched_t1_alt[0, :pad0] = 2
        cb_alt = kvb.KVBitsCache(codec, max_len=256, batch_size=2, dtype=torch.float32)
        model(batched_t1_alt, attention_mask=mask_t1, position_ids=pos_t1, past_key_values=cb_alt, use_cache=True)
        gb_alt = model.generate(
            torch.cat([batched_t1_alt, batched_t2], dim=1), attention_mask=mask_t2,
            max_new_tokens=10, do_sample=False, past_key_values=cb_alt, use_cache=True,
        )
        assert torch.equal(gb_alt[0, pad0:], gb[0, pad0:]) and torch.equal(gb_alt[1], gb[1])

        # 4) Turn 2 introducing NEW padding after an unpadded Turn 1
        unpad_t1 = torch.randint(5, 120, (2, 44))
        pad_t2_ids = torch.cat([torch.cat([torch.full((1, 4), 126, dtype=torch.long), t2_0[:, :6]], dim=1), t2_1], dim=0)
        pad_t2_mask = torch.ones(2, 54, dtype=torch.long)
        pad_t2_mask[0, 44:48] = 0
        cu_a = kvb.KVBitsCache(codec, max_len=256, batch_size=2, dtype=torch.float32)
        cu_b = kvb.KVBitsCache(codec, max_len=256, batch_size=2, dtype=torch.float32)
        pad_t2_alt = pad_t2_ids.clone()
        pad_t2_alt[0, :4] = 3
        model(unpad_t1, past_key_values=cu_a, use_cache=True)
        model(unpad_t1, past_key_values=cu_b, use_cache=True)
        pos_t2 = (pad_t2_mask.cumsum(-1) - 1).masked_fill(pad_t2_mask == 0, 1)[:, 44:]
        la = model(pad_t2_ids, position_ids=pos_t2, attention_mask=pad_t2_mask, past_key_values=cu_a, use_cache=True).logits[:, -1]
        lb = model(pad_t2_alt, position_ids=pos_t2, attention_mask=pad_t2_mask, past_key_values=cu_b, use_cache=True).logits[:, -1]
        assert float((la - lb).abs().max()) == 0.0
    print("ok multiturn_generate_fork_and_state_io")


def test_cuda_prefill_kernels_exactness() -> None:
    """Verify fused Triton unpack, quantize_pack, finalize_kv_rope, prep_encode_x, and multi-query online CUDA."""
    if not torch.cuda.is_available():
        print("skip cuda_prefill_kernels_exactness (no CUDA)")
        return
    from kvbits import codes as cd
    from kvbits.decode_kernel import LOG2E, pack
    from kvbits.prefill_kernels import (
        HAS_TRITON, finalize_kv_rope, merge_lse_triton, prep_encode_x, quantize_pack_triton, unpack_sector_fp16,
    )
    if not HAS_TRITON:
        print("skip cuda_prefill_kernels_exactness (no Triton)")
        return

    torch.manual_seed(1234)
    # 1) unpack_sector_fp16 bit-exact vs reference across dense, open band, and cyclic wrap
    B, n, r, r_layer, g = 2, 137, 4096, 1536, 256
    zp = torch.randint(0, 256, (B, n, r // 2), device="cuda", dtype=torch.uint8)
    for rl, g_v, cyclic in [(4096, 4096, False), (1536, 256, False), (1536, 256, True)]:
        slices = kvb.band_slices(36, r, rl, g_v, cyclic=cyclic)
        for l in (0, 17, 35):
            g2, s2 = slices[l][0] // 2, slices[l][1] // 2
            b2 = rl // 2 - g2
            got = unpack_sector_fp16(zp, g2, s2, rl)
            parts = []
            if g2:
                parts.append(zp[..., :g2])
            if b2:
                if s2 + b2 > r // 2:
                    first = r // 2 - s2
                    parts.append(zp[..., s2 : r // 2])
                    parts.append(zp[..., g2 : g2 + (b2 - first)])
                else:
                    parts.append(zp[..., s2 : s2 + b2])
            zc = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
            ref = torch.cat([(zc & 15).to(torch.int16) * 2 - 15, (zc >> 4).to(torch.int16) * 2 - 15], dim=-1).reshape(B * n, rl).half()
            assert torch.equal(got, ref), f"unpack_sector_fp16 mismatch rl={rl} cyclic={cyclic} l={l}"
    print("ok unpack_sector_fp16 (bit-exact: dense, open band, cyclic wrap)")

    # 2) quantize_pack_triton bit-exact vs pack(cd.quantize(h, 16)), including rounding & clamp boundaries
    h = torch.randn(137, 4096, device="cuda", dtype=torch.float32) * 8.0
    bounds = torch.tensor([-20.0, -15.5, -15.0, -14.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 14.0, 15.0, 15.5, 20.0], device="cuda")
    h[0, : bounds.numel()] = bounds
    got_p = quantize_pack_triton(h)
    ref_p = pack(cd.quantize(h, 16))
    assert torch.equal(got_p, ref_p), f"quantize_pack_triton mismatch: {(got_p != ref_p).sum().item()} bytes differ"
    print("ok quantize_pack_triton (bit-exact incl. rounding ties & clamps)")

    # 3) finalize_kv_rope & prep_encode_x (incl. non-contiguous BHSD inputs)
    H_kv, d, theta = 8, 128, 1e6
    pos = torch.arange(31000, 31000 + n, device="cuda")
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, device="cuda", dtype=torch.float64) / d))
    ang = pos.double()[:, None] * inv[None, :]
    cos, sin = ang.cos().float().contiguous(), ang.sin().float().contiguous()
    k_raw = torch.randn(B, n, H_kv, d, device="cuda", dtype=torch.float16)
    v_raw = torch.randn(B, n, H_kv, d, device="cuda", dtype=torch.float16)
    sK, sV = torch.rand(H_kv, device="cuda") + 0.1, torch.rand(H_kv, device="cuda") + 0.1
    cK_f, cV_f = torch.randn(H_kv, d, device="cuda") * 0.1, torch.randn(H_kv, d, device="cuda") * 0.1
    mu = torch.randn(H_kv, d, device="cuda") * 0.2
    inv_scale = (d ** 0.5) / LOG2E
    ok_t, ov_t = finalize_kv_rope(k_raw, v_raw, sK, cK_f, mu, sV, cV_f, cos, sin, inv_scale, torch.bfloat16)
    rope_m = cd.rope_offset(mu, pos, theta, d).transpose(0, 1).unsqueeze(0)
    ok_ref = (k_raw.float() * (sK * inv_scale).view(1, 1, H_kv, 1) + (cK_f * inv_scale).view(1, 1, H_kv, d) + rope_m).transpose(1, 2)
    ov_ref = (v_raw.float() * sV.view(1, 1, H_kv, 1) + cV_f.view(1, 1, H_kv, d)).transpose(1, 2)
    err_k = float((ok_t.float() - ok_ref).norm() / ok_ref.norm())
    err_v = float((ov_t.float() - ov_ref).norm() / ov_ref.norm())
    assert err_k < 5e-3 and err_v < 5e-3, f"finalize_kv_rope mismatch: k={err_k} v={err_v}"
    # Check non-contiguous BHSD slice into prep_encode_x
    k_big = torch.randn(B, H_kv, n + 10, d, device="cuda", dtype=torch.bfloat16)
    v_big = torch.randn(B, H_kv, n + 10, d, device="cuda", dtype=torch.bfloat16)
    k_sl, v_sl = k_big[:, :, 3 : 3 + n], v_big[:, :, 3 : 3 + n]
    x_got = prep_encode_x(k_sl, v_sl, mu, cos, sin, bhsd=True)
    k0_ref = k_sl.transpose(1, 2).float() - rope_m
    x_ref = torch.cat([k0_ref.reshape(B * n, -1), v_sl.transpose(1, 2).float().reshape(B * n, -1)], dim=1).half()
    err_x = float((x_got.float() - x_ref.float()).norm() / x_ref.float().norm())
    assert err_x < 1e-3, f"prep_encode_x mismatch: {err_x}"
    print(f"ok finalize_kv_rope (k={err_k:.2e}, v={err_v:.2e}) & prep_encode_x (x={err_x:.2e})")

    # 4) Decoder.call_multi_query_with_lse vs per-query call_with_lse (Q=4, 8, 16; B=1, 2)
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=32, num_key_value_heads=8, head_dim=128, max_position_embeddings=8192,
    )
    codec = _make_dummy_codec(cfg, r=4096, r_layer=1536, g=256, sinks=4, window=128, block=16)
    codec = kvb.Codec(
        layers=[
            Layer(**{
                f.name: (
                    (getattr(ly, f.name).cuda() * 0.01) if f.name in ("WK", "WV")
                    else (getattr(ly, f.name).cuda() if isinstance(getattr(ly, f.name), torch.Tensor) else getattr(ly, f.name))
                )
                for f in __import__("dataclasses").fields(Layer)
            })
            for ly in codec.layers
        ],
        E_f=[e.cuda() for e in codec.E_f], sE=codec.sE, e_bias=codec.e_bias.cuda(),
        r=codec.r, r_layer=codec.r_layer, g=codec.g, levels=codec.levels, theta=codec.theta,
        H_kv=codec.H_kv, H_q=codec.H_q, d=codec.d, sinks=codec.sinks, window=codec.window, block=codec.block,
        slices=kvb.band_slices(cfg.num_hidden_layers, 4096, 1536, 256, cyclic=True), cyclic=True,
    )
    for l, ly in enumerate(codec.layers):
        ly.g2, ly.s2 = codec.slices[l][0] // 2, codec.slices[l][1] // 2
    from kvbits.decode_kernel import Decoder
    dec = Decoder(1536, 32, 8, 128, codec.theta, 4096, torch.device("cuda"), cfg={"ONLINE": 1}, B=2, inv_freq=codec.inv_freq)
    Zp_t = torch.randint(0, 256, (2, 4096, 2048), device="cuda", dtype=torch.uint8)
    kx_t = torch.randn(2, 8, 132, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    vx_t = torch.randn(2, 8, 132, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    with torch.no_grad():
        for B_t in (1, 2):
            for Q_t in (4, 8, 16):
                q_t = torch.randn(B_t, 32, Q_t, 128, device="cuda", dtype=torch.bfloat16)
                o_mq, l_mq = dec.call_multi_query_with_lse(q_t, codec.layers[1], Zp_t[:B_t], 4, 2048, kx_t[:B_t], vx_t[:B_t])
                o_ref_l, l_ref_l = [], []
                for bi in range(B_t):
                    oo, ll = [], []
                    for qi in range(Q_t):
                        oq, lq = dec.call_with_lse(q_t[bi, :, qi], codec.layers[1], Zp_t[bi], 4, 2048, kx_t[bi], vx_t[bi])
                        oo.append(oq)
                        ll.append(lq)
                    o_ref_l.append(torch.stack(oo, dim=1))
                    l_ref_l.append(torch.stack(ll, dim=1))
                o_r = torch.stack(o_ref_l, dim=0)
                l_r = torch.stack(l_ref_l, dim=0)
                oe = float((o_mq - o_r).norm() / o_r.norm())
                le = float((l_mq - l_r).abs().max())
                assert oe < 5e-4 and le < 1e-3, f"multi-query mismatch B={B_t} Q={Q_t}: o_err={oe} lse_err={le}"
    print("ok call_multi_query_with_lse (B=1,2 Q=4,8,16 match call_with_lse)")

    # 5) merge_lse_triton: 8 sequential in-place fp32 merges + ping-pong LSE + NaN/-inf guards + bshd bf16 + alias checks
    for B_m in (1, 2):
        for Q_m in (1, 17, 64, 512, 2048):
            for D_m in (16, 96, 128):
                H_m = 8
                o_acc = torch.randn(B_m, H_m, Q_m, D_m, device="cuda", dtype=torch.float32)
                l_in = torch.randn(B_m, H_m, Q_m, device="cuda", dtype=torch.float32)
                l_out = torch.empty_like(l_in)
                o_ref, l_ref = o_acc.clone(), l_in.clone()
                for step in range(8):
                    o_new = torch.randn(B_m, H_m, Q_m, D_m, device="cuda", dtype=torch.bfloat16)
                    l_new = torch.randn(B_m, H_m, Q_m, device="cuda", dtype=torch.float32)
                    if step == 0:
                        # Inject single-sided -inf LSE + NaN output
                        l_new[:, 0, 0] = float("-inf")
                        o_new[:, 0, 0, :] = float("nan")
                        # Inject double-sided -inf LSE + NaN outputs on row 1 (if H_m > 1)
                        l_in[:, 1, 0] = float("-inf")
                        o_acc[:, 1, 0, :] = float("nan")
                        l_ref[:, 1, 0] = float("-inf")
                        o_ref[:, 1, 0, :] = float("nan")
                        l_new[:, 1, 0] = float("-inf")
                        o_new[:, 1, 0, :] = float("nan")
                    elif step == 3:
                        l_new[:, 0, 0] = float("-inf")
                        o_new[:, 0, 0, :] = float("nan")
                    o_ref, l_ref = kvb.cache._merge_lse(o_ref, l_ref, o_new, l_new)
                    _, lo = merge_lse_triton(o_acc, l_in, o_new, l_new, out=o_acc, lse_out=l_out)
                    assert lo is not None
                    l_in, l_out = l_out, l_in
                assert torch.isfinite(o_acc).all()
                assert torch.equal(torch.isinf(l_in), torch.isinf(l_ref))
                fin = torch.isfinite(l_ref)
                o_max = float((o_acc - o_ref).abs().max())
                l_max = float((l_in[fin] - l_ref[fin]).abs().max()) if bool(fin.any()) else 0.0
                assert o_max < 1e-5 and l_max < 1e-5, f"merge_lse_triton B={B_m} Q={Q_m} D={D_m}: o={o_max} l={l_max}"

                o_tail = torch.randn(B_m, H_m, Q_m, D_m, device="cuda", dtype=torch.bfloat16)
                l_tail = torch.randn(B_m, H_m, Q_m, device="cuda", dtype=torch.float32)
                o_ref_f, _ = kvb.cache._merge_lse(o_ref, l_ref, o_tail, l_tail)
                o_ref_bshd = o_ref_f.to(torch.bfloat16).transpose(1, 2).contiguous()
                o_got_bshd, lo_none = merge_lse_triton(
                    o_acc, l_in, o_tail, l_tail, out_bshd=True, out_dtype=torch.bfloat16,
                )
                assert lo_none is None and o_got_bshd.shape == (B_m, Q_m, H_m, D_m) and o_got_bshd.is_contiguous()
                assert torch.isfinite(o_got_bshd).all()
                rel_bshd = float((o_got_bshd.float() - o_ref_bshd.float()).norm() / o_ref_bshd.float().norm().clamp_min(1e-8))
                assert rel_bshd < 5e-3, f"merge_lse_triton bshd B={B_m} Q={Q_m} D={D_m}: rel={rel_bshd}"
    # Verify aliasing guards on lse_out
    o_a = torch.randn(1, 4, 8, 16, device="cuda", dtype=torch.float32)
    l_a = torch.randn(1, 4, 8, device="cuda", dtype=torch.float32)
    l_b = torch.randn(1, 4, 8, device="cuda", dtype=torch.float32)
    for bad_lo in (l_a, l_b):
        raised = False
        try:
            merge_lse_triton(o_a, l_a, o_a, l_b, out=o_a, lse_out=bad_lo)
        except AssertionError:
            raised = True
        assert raised, "merge_lse_triton must reject aliasing lse_out"
    print("ok merge_lse_triton (B=1,2 Q=1..2048 D=16,96,128; -inf/NaN, bshd bf16, alias guards)")


def test_cuda_prefill_code_vs_materialize_parity() -> None:
    """On CUDA, verify small-Q code-space prefix attention matches large-Q materialized FlashAttention."""
    if not torch.cuda.is_available():
        print("skip cuda_prefill_code_vs_materialize_parity (no CUDA)")
        return
    torch.manual_seed(314)
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=32, num_key_value_heads=8, head_dim=128, max_position_embeddings=8192,
    )
    codec = _make_dummy_codec(cfg, r=4096, r_layer=1536, g=256, sinks=4, window=128, block=16)
    codec = kvb.Codec(
        layers=[
            Layer(**{
                f.name: (
                    (getattr(ly, f.name).cuda() * 0.01) if f.name in ("WK", "WV")
                    else (getattr(ly, f.name).cuda() if isinstance(getattr(ly, f.name), torch.Tensor) else getattr(ly, f.name))
                )
                for f in __import__("dataclasses").fields(Layer)
            })
            for ly in codec.layers
        ],
        E_f=[e.cuda() for e in codec.E_f], sE=codec.sE, e_bias=codec.e_bias.cuda(),
        r=codec.r, r_layer=codec.r_layer, g=codec.g, levels=codec.levels, theta=codec.theta,
        H_kv=codec.H_kv, H_q=codec.H_q, d=codec.d, sinks=codec.sinks, window=codec.window, block=codec.block,
        slices=kvb.band_slices(cfg.num_hidden_layers, 4096, 1536, 256, cyclic=True), cyclic=True,
    )
    for l, ly in enumerate(codec.layers):
        ly.g2, ly.s2 = codec.slices[l][0] // 2, codec.slices[l][1] // 2
    p0 = 2048
    scale = codec.d ** -0.5
    for Q in (4, 16):
        c_code = kvb.KVBitsCache(codec, max_len=4096, dtype=torch.bfloat16, prefill_code_thresh=16)
        c_mat = kvb.KVBitsCache(codec, max_len=4096, dtype=torch.bfloat16, prefill_code_thresh=0, prefill_prefix_chunk=512)
        c_code.Zp[:, :p0].random_(0, 256)
        c_code.kx.normal_(0, 0.5)
        c_code.vx.normal_(0, 0.5)
        c_code._seen = c_code._zp_written = p0
        c_code._row_seen = c_code._row_zp_written = [p0]
        c_mat.Zp.copy_(c_code.Zp)
        c_mat.kx.copy_(c_code.kx)
        c_mat.vx.copy_(c_code.vx)
        c_mat._seen = c_mat._zp_written = p0
        c_mat._row_seen = c_mat._row_zp_written = [p0]
        q = torch.randn(1, codec.H_q, Q, codec.d, device="cuda", dtype=torch.bfloat16)
        kc = torch.randn(1, codec.H_kv, Q, codec.d, device="cuda", dtype=torch.bfloat16)
        vc = torch.randn(1, codec.H_kv, Q, codec.d, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            s_code, _ = c_code._update_layer(kc, vc, 0)
            s_mat, _ = c_mat._update_layer(kc, vc, 0)
            o_code = c_code.attend_chunk(s_code, q, None, scale)
            o_mat = c_mat.attend_chunk(s_mat, q, None, scale)
        rel = float((o_code.float() - o_mat.float()).norm() / o_mat.float().norm())
        assert rel < 5e-3, f"CUDA code vs materialize Q={Q} parity error: {rel}"
        print(f"ok cuda_prefill_code_vs_materialize_parity Q={Q} rel_err={rel:.3e}")


if __name__ == "__main__":
    test_cache_released_without_cyclic_gc()
    test_hf_generate_dense_and_band()
    test_folded_encoder_exactness()
    test_ring_eviction_and_short_prefill_regression()
    test_left_padded_batch_regression()
    test_from_pretrained_local_and_hub()
    test_sdpa_lse_and_merge_exactness()
    test_decode_layer_chunk_parity()
    test_chunked_prefill_tag_invariants()
    test_chunked_and_multiturn_frozen_kv_parity()
    test_multiturn_generate_fork_and_state_io()
    test_cuda_prefill_kernels_exactness()
    test_cuda_prefill_code_vs_materialize_parity()
