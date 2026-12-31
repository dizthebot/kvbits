"""Fused Triton kernels for KVBits chunked/multi-turn prefill unpacking and encoding."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    HAS_TRITON = True
except ImportError:  # CPU-only environments without Triton installed
    HAS_TRITON = False
    triton = tl = libdevice = None  # type: ignore[assignment]


if HAS_TRITON:

    @triton.jit
    def _unpack_sector_fp16_kernel(
        Zp, Out,
        n_tok, total_rows, r2_stride, g2, s2,
        szb, szn, szr,
        R2: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_k = tl.program_id(1)
        row = pid_t * BT + tl.arange(0, BT)
        valid_r = row < total_rows
        b = row // n_tok
        t = row - b * n_tok
        j = pid_k * BK + tl.arange(0, BK)
        valid_j = j < R2

        col_raw = tl.where(j < g2, j, s2 + j - g2)
        col = tl.where(col_raw < r2_stride, col_raw, col_raw - (r2_stride - g2))

        ptrs = Zp + b[:, None].to(tl.int64) * szb + t[:, None].to(tl.int64) * szn + col[None, :].to(tl.int64) * szr
        zp = tl.load(ptrs, mask=valid_r[:, None] & valid_j[None, :], other=0)

        # Branchless IEEE-754 fp16 unpack: 1024 + nibble - 1032 = v - 8, then 2*(v - 8) + 1 in {-15, ..., +15}
        c = tl.full((), 1032.0, tl.float16)
        two = tl.full((), 2.0, tl.float16)
        one = tl.full((), 1.0, tl.float16)
        lo = (((zp & 15).to(tl.int16) | 0x6400).to(tl.float16, bitcast=True) - c) * two + one
        hi = (((zp >> 4).to(tl.int16) | 0x6400).to(tl.float16, bitcast=True) - c) * two + one

        r_full: tl.constexpr = 2 * R2
        out_base = Out + row[:, None].to(tl.int64) * r_full + j[None, :]
        mask = valid_r[:, None] & valid_j[None, :]
        tl.store(out_base, lo, mask=mask)
        tl.store(out_base + R2, hi, mask=mask)

    @triton.jit
    def _finalize_kv_rope_kernel(
        K_raw, V_raw, sK, cK_f, Mu, sV, cV_f, Cos, Sin,
        Out_k, Out_v,
        n_tok, H_kv, half_d, inv_scale,
        skb, skt, skh, svb, svt, svh,
        sob, soh, sot,
        BT: tl.constexpr, HALF_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H_kv
        h = bh - b * H_kv

        t = pid_t * BT + tl.arange(0, BT)
        valid_t = t < n_tok
        j = tl.arange(0, HALF_D)
        valid_j = j < half_d
        mask = valid_t[:, None] & valid_j[None, :]

        d_full = 2 * half_d
        sk = tl.load(sK + h).to(tl.float32) * inv_scale
        sv = tl.load(sV + h).to(tl.float32)
        ck0 = tl.load(cK_f + h * d_full + j, mask=valid_j, other=0.0).to(tl.float32) * inv_scale
        ck1 = tl.load(cK_f + h * d_full + half_d + j, mask=valid_j, other=0.0).to(tl.float32) * inv_scale
        cv0 = tl.load(cV_f + h * d_full + j, mask=valid_j, other=0.0).to(tl.float32)
        cv1 = tl.load(cV_f + h * d_full + half_d + j, mask=valid_j, other=0.0).to(tl.float32)
        mu0 = tl.load(Mu + h * d_full + j, mask=valid_j, other=0.0).to(tl.float32)
        mu1 = tl.load(Mu + h * d_full + half_d + j, mask=valid_j, other=0.0).to(tl.float32)

        cs = tl.load(Cos + t[:, None] * half_d + j[None, :], mask=mask, other=0.0).to(tl.float32)
        sn = tl.load(Sin + t[:, None] * half_d + j[None, :], mask=mask, other=0.0).to(tl.float32)

        k_base = K_raw + b.to(tl.int64) * skb + t[:, None].to(tl.int64) * skt + h.to(tl.int64) * skh + j[None, :]
        v_base = V_raw + b.to(tl.int64) * svb + t[:, None].to(tl.int64) * svt + h.to(tl.int64) * svh + j[None, :]
        k0 = tl.load(k_base, mask=mask, other=0.0).to(tl.float32)
        k1 = tl.load(k_base + half_d, mask=mask, other=0.0).to(tl.float32)
        v0 = tl.load(v_base, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(v_base + half_d, mask=mask, other=0.0).to(tl.float32)

        # HF rotate_half convention: R_p mu = (mu0 * cos - mu1 * sin, mu1 * cos + mu0 * sin)
        ok0 = k0 * sk + ck0[None, :] + (mu0[None, :] * cs - mu1[None, :] * sn)
        ok1 = k1 * sk + ck1[None, :] + (mu1[None, :] * cs + mu0[None, :] * sn)
        ov0 = v0 * sv + cv0[None, :]
        ov1 = v1 * sv + cv1[None, :]

        ok_base = Out_k + b.to(tl.int64) * sob + h.to(tl.int64) * soh + t[:, None].to(tl.int64) * sot + j[None, :]
        ov_base = Out_v + b.to(tl.int64) * sob + h.to(tl.int64) * soh + t[:, None].to(tl.int64) * sot + j[None, :]
        tl.store(ok_base, ok0.to(Out_k.dtype.element_ty), mask=mask)
        tl.store(ok_base + half_d, ok1.to(Out_k.dtype.element_ty), mask=mask)
        tl.store(ov_base, ov0.to(Out_v.dtype.element_ty), mask=mask)
        tl.store(ov_base + half_d, ov1.to(Out_v.dtype.element_ty), mask=mask)

    @triton.jit
    def _prep_encode_x_kernel(
        K, V, Mu, Cos, Sin, Out,
        n_tok, H_kv, half_d,
        skb, skt, skh, skd,
        svb, svt, svh, svd,
        BT: tl.constexpr, HALF_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H_kv
        h = bh - b * H_kv

        t = pid_t * BT + tl.arange(0, BT)
        valid_t = t < n_tok
        j = tl.arange(0, HALF_D)
        valid_j = j < half_d
        mask = valid_t[:, None] & valid_j[None, :]

        d_full = 2 * half_d
        d_blk = H_kv * d_full
        row_stride = 2 * d_blk

        mu0 = tl.load(Mu + h * d_full + j, mask=valid_j, other=0.0).to(tl.float32)
        mu1 = tl.load(Mu + h * d_full + half_d + j, mask=valid_j, other=0.0).to(tl.float32)
        cs = tl.load(Cos + t[:, None] * half_d + j[None, :], mask=mask, other=0.0).to(tl.float32)
        sn = tl.load(Sin + t[:, None] * half_d + j[None, :], mask=mask, other=0.0).to(tl.float32)

        k_base = K + b.to(tl.int64) * skb + t[:, None].to(tl.int64) * skt + h.to(tl.int64) * skh
        v_base = V + b.to(tl.int64) * svb + t[:, None].to(tl.int64) * svt + h.to(tl.int64) * svh
        k0 = tl.load(k_base + j[None, :].to(tl.int64) * skd, mask=mask, other=0.0).to(tl.float32)
        k1 = tl.load(k_base + (j[None, :] + half_d).to(tl.int64) * skd, mask=mask, other=0.0).to(tl.float32)
        v0 = tl.load(v_base + j[None, :].to(tl.int64) * svd, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(v_base + (j[None, :] + half_d).to(tl.int64) * svd, mask=mask, other=0.0).to(tl.float32)

        rk0 = k0 - (mu0[None, :] * cs - mu1[None, :] * sn)
        rk1 = k1 - (mu1[None, :] * cs + mu0[None, :] * sn)

        row = b.to(tl.int64) * n_tok + t[:, None].to(tl.int64)
        out_base = Out + row * row_stride + h.to(tl.int64) * d_full + j[None, :]
        tl.store(out_base, rk0.to(tl.float16), mask=mask)
        tl.store(out_base + half_d, rk1.to(tl.float16), mask=mask)
        tl.store(out_base + d_blk, v0.to(tl.float16), mask=mask)
        tl.store(out_base + d_blk + half_d, v1.to(tl.float16), mask=mask)

    @triton.jit
    def _quantize_pack_kernel(
        H, Out,
        n_rows, r2, shn, shr,
        BT: tl.constexpr, BK: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_k = tl.program_id(1)
        row = pid_t * BT + tl.arange(0, BT)
        j = pid_k * BK + tl.arange(0, BK)
        mask = (row[:, None] < n_rows) & (j[None, :] < r2)

        base = H + row[:, None].to(tl.int64) * shn
        he = tl.load(base + (2 * j[None, :]).to(tl.int64) * shr, mask=mask, other=0.0).to(tl.float32)
        ho = tl.load(base + (2 * j[None, :] + 1).to(tl.int64) * shr, mask=mask, other=0.0).to(tl.float32)

        # Match pack(cd.quantize(h, 16)): IEEE round-to-nearest-even of (h + 15) / 2 clamped to [0, 15]
        ie = tl.minimum(tl.maximum(libdevice.rint((he + 15.0) * 0.5), 0.0), 15.0).to(tl.uint8)
        io = tl.minimum(tl.maximum(libdevice.rint((ho + 15.0) * 0.5), 0.0), 15.0).to(tl.uint8)
        tl.store(Out + row[:, None].to(tl.int64) * r2 + j[None, :], ie | (io << 4), mask=mask)

    @triton.jit
    def _merge_lse_kernel(
        O_acc, L_in, O_new, L_new, Out, L_out,
        H, Q,
        soa_b, soa_h, soa_q,
        son_b, son_h, son_q,
        sout_b, sout_h, sout_q,
        sli_b, sli_h, sli_q,
        sln_b, sln_h, sln_q,
        slo_b, slo_h, slo_q,
        WRITE_LSE: tl.constexpr,
        D: tl.constexpr, D_PAD: tl.constexpr, BQ: tl.constexpr,
    ):
        pid_q = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh - b * H
        q_off = pid_q * BQ + tl.arange(0, BQ)
        valid_q = q_off < Q
        d_off = tl.arange(0, D_PAD)
        valid_d = d_off < D
        mask = valid_q[:, None] & valid_d[None, :]

        b64 = b.to(tl.int64)
        h64 = h.to(tl.int64)
        q64 = q_off.to(tl.int64)

        li_ptrs = L_in + b64 * sli_b + h64 * sli_h + q64 * sli_q
        ln_ptrs = L_new + b64 * sln_b + h64 * sln_h + q64 * sln_q
        l1 = tl.load(li_ptrs, mask=valid_q, other=float("-inf")).to(tl.float32)
        l2 = tl.load(ln_ptrs, mask=valid_q, other=float("-inf")).to(tl.float32)

        fin1 = tl.abs(l1) < 3.4e38
        fin2 = tl.abs(l2) < 3.4e38
        neg_inf = tl.full((), float("-inf"), tl.float32)
        l1_s = tl.where(fin1, l1, neg_inf)
        l2_s = tl.where(fin2, l2, neg_inf)
        m = tl.maximum(l1_s, l2_s)
        safe_m = tl.where(fin1 | fin2, m, 0.0)
        w1 = tl.where(fin1, tl.exp(l1_s - safe_m), 0.0)
        w2 = tl.where(fin2, tl.exp(l2_s - safe_m), 0.0)
        denom = w1 + w2
        has = denom > 0.0
        safe_d = tl.maximum(denom, 1e-38)
        inv_d = tl.where(has, 1.0 / safe_d, 0.0)
        a1 = w1 * inv_d
        a2 = w2 * inv_d
        if WRITE_LSE:
            lo_ptrs = L_out + b64 * slo_b + h64 * slo_h + q64 * slo_q
            l_tot = tl.where(has, safe_m + tl.log(safe_d), neg_inf)
            tl.store(lo_ptrs, l_tot, mask=valid_q)

        oa_ptrs = O_acc + b64 * soa_b + h64 * soa_h + q64[:, None] * soa_q + d_off[None, :]
        on_ptrs = O_new + b64 * son_b + h64 * son_h + q64[:, None] * son_q + d_off[None, :]
        out_ptrs = Out + b64 * sout_b + h64 * sout_h + q64[:, None] * sout_q + d_off[None, :]

        o1 = tl.load(oa_ptrs, mask=mask, other=0.0).to(tl.float32)
        o2 = tl.load(on_ptrs, mask=mask, other=0.0).to(tl.float32)
        p1 = tl.where(w1[:, None] > 0.0, o1 * a1[:, None], 0.0)
        p2 = tl.where(w2[:, None] > 0.0, o2 * a2[:, None], 0.0)
        tl.store(out_ptrs, (p1 + p2).to(Out.dtype.element_ty), mask=mask)


def merge_lse_triton(
    o_acc: torch.Tensor, lse_in: torch.Tensor,
    o_new: torch.Tensor, lse_new: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    lse_out: torch.Tensor | None = None,
    out_bshd: bool = False,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused NaN/inf-safe online-softmax LSE merge in fp32 with optional output transpose to [B, Q, H, D]."""
    assert HAS_TRITON
    if o_acc.stride(-1) != 1:
        o_acc = o_acc.contiguous()
    if o_new.stride(-1) != 1:
        o_new = o_new.contiguous()
    B, H, Q, D = o_acc.shape
    if out_bshd:
        if out is None:
            out = torch.empty((B, Q, H, D), dtype=(out_dtype or o_new.dtype), device=o_acc.device)
        assert out.shape == (B, Q, H, D) and out.stride(-1) == 1
        sout_b, sout_h, sout_q = out.stride(0), out.stride(2), out.stride(1)
    else:
        if out is None:
            out = torch.empty((B, H, Q, D), dtype=(out_dtype or torch.float32), device=o_acc.device)
        assert out.shape == (B, H, Q, D) and out.stride(-1) == 1
        sout_b, sout_h, sout_q = out.stride(0), out.stride(1), out.stride(2)
    write_lse = lse_out is not None
    if write_lse:
        assert lse_out.shape == (B, H, Q)
        assert lse_out.data_ptr() != lse_in.data_ptr() and lse_out.data_ptr() != lse_new.data_ptr(), (
            "lse_out must not alias lse_in or lse_new (multi-warp 1D LSE read/write race)"
        )
        lo_t = lse_out
    else:
        lo_t = lse_in
    if B == 0 or H == 0 or Q == 0 or D == 0:
        return out, lse_out
    BQ = 32 if D <= 128 else 16
    D_PAD = triton.next_power_of_2(D)
    grid = (triton.cdiv(Q, BQ), B * H)
    _merge_lse_kernel[grid](
        o_acc, lse_in, o_new, lse_new, out, lo_t,
        H, Q,
        o_acc.stride(0), o_acc.stride(1), o_acc.stride(2),
        o_new.stride(0), o_new.stride(1), o_new.stride(2),
        sout_b, sout_h, sout_q,
        lse_in.stride(0), lse_in.stride(1), lse_in.stride(2),
        lse_new.stride(0), lse_new.stride(1), lse_new.stride(2),
        lo_t.stride(0), lo_t.stride(1), lo_t.stride(2),
        WRITE_LSE=write_lse, D=D, D_PAD=D_PAD, BQ=BQ, num_warps=4,
    )
    return out, lse_out


def unpack_sector_fp16(
    zp_slice: torch.Tensor, g2: int, s2: int, r_layer: int, out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpack [B, n, r2_stride] packed int4 sector codes directly into [B * n, r_layer] fp16 [even | odd]."""
    assert HAS_TRITON
    B, n, r2_stride = zp_slice.shape
    R2 = r_layer // 2
    total_rows = B * n
    if out is None or out.shape != (total_rows, r_layer) or out.dtype != torch.float16 or out.device != zp_slice.device:
        out = torch.empty((total_rows, r_layer), dtype=torch.float16, device=zp_slice.device)
    if total_rows == 0 or R2 == 0:
        return out
    BT, BK = 32, 128
    grid = (triton.cdiv(total_rows, BT), triton.cdiv(R2, BK))
    _unpack_sector_fp16_kernel[grid](
        zp_slice, out,
        n, total_rows, r2_stride, g2, s2,
        zp_slice.stride(0), zp_slice.stride(1), zp_slice.stride(2),
        R2=R2, BT=BT, BK=BK, num_warps=4,
    )
    return out


def finalize_kv_rope(
    k_raw: torch.Tensor, v_raw: torch.Tensor,
    sK: torch.Tensor, cK_f: torch.Tensor, mu: torch.Tensor,
    sV: torch.Tensor, cV_f: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor,
    inv_scale: float, dtype: torch.dtype,
    out_k: torch.Tensor | None = None, out_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply scale, bias, RoPE mean, cast, and transpose [B, n, H_kv, d] -> BHSD [B, H_kv, n, d]."""
    assert HAS_TRITON
    B, n, H_kv, d = k_raw.shape
    half_d = d // 2
    if out_k is None or out_k.shape != (B, H_kv, n, d) or out_k.dtype != dtype or out_k.device != k_raw.device:
        out_k = torch.empty((B, H_kv, n, d), dtype=dtype, device=k_raw.device)
    if out_v is None or out_v.shape != (B, H_kv, n, d) or out_v.dtype != dtype or out_v.device != v_raw.device:
        out_v = torch.empty((B, H_kv, n, d), dtype=dtype, device=v_raw.device)
    if B == 0 or n == 0:
        return out_k, out_v
    BT = 16 if half_d >= 64 else 32
    HALF_D = triton.next_power_of_2(half_d)
    grid = (triton.cdiv(n, BT), B * H_kv)
    _finalize_kv_rope_kernel[grid](
        k_raw, v_raw, sK, cK_f, mu, sV, cV_f, cos, sin,
        out_k, out_v,
        n, H_kv, half_d, float(inv_scale),
        k_raw.stride(0), k_raw.stride(1), k_raw.stride(2),
        v_raw.stride(0), v_raw.stride(1), v_raw.stride(2),
        out_k.stride(0), out_k.stride(1), out_k.stride(2),
        BT=BT, HALF_D=HALF_D, num_warps=4,
    )
    return out_k, out_v


def prep_encode_x(
    k: torch.Tensor, v: torch.Tensor, mu: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor,
    bhsd: bool = False, out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Subtract R_p mu and pack [k0 | v] into contiguous [B * n, 2 * H_kv * d] fp16 with zero transpose copy."""
    assert HAS_TRITON
    if k.ndim == 3:
        n, H_kv, d = k.shape
        B = 1
        skb, skt, skh, skd = 0, k.stride(0), k.stride(1), k.stride(2)
        svb, svt, svh, svd = 0, v.stride(0), v.stride(1), v.stride(2)
    elif bhsd:
        B, H_kv, n, d = k.shape
        skb, skt, skh, skd = k.stride(0), k.stride(2), k.stride(1), k.stride(3)
        svb, svt, svh, svd = v.stride(0), v.stride(2), v.stride(1), v.stride(3)
    else:
        B, n, H_kv, d = k.shape
        skb, skt, skh, skd = k.stride(0), k.stride(1), k.stride(2), k.stride(3)
        svb, svt, svh, svd = v.stride(0), v.stride(1), v.stride(2), v.stride(3)
    width = 2 * H_kv * d
    total = B * n
    if out is None or out.shape != (total, width) or out.dtype != torch.float16 or out.device != k.device:
        out = torch.empty((total, width), dtype=torch.float16, device=k.device)
    if total == 0:
        return out
    half_d = d // 2
    BT = 16 if half_d >= 64 else 32
    HALF_D = triton.next_power_of_2(half_d)
    grid = (triton.cdiv(n, BT), B * H_kv)
    _prep_encode_x_kernel[grid](
        k, v, mu, cos, sin, out,
        n, H_kv, half_d,
        skb, skt, skh, skd,
        svb, svt, svh, svd,
        BT=BT, HALF_D=HALF_D, num_warps=4,
    )
    return out


def quantize_pack_triton(h: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Bit-exact fused int4 quantize + nibble pack matching pack(cd.quantize(h, 16))."""
    assert HAS_TRITON
    n_rows, r = h.shape
    r2 = r // 2
    if out is None or out.shape != (n_rows, r2) or out.dtype != torch.uint8 or out.device != h.device:
        out = torch.empty((n_rows, r2), dtype=torch.uint8, device=h.device)
    if n_rows == 0 or r2 == 0:
        return out
    BT, BK = 32, 128
    grid = (triton.cdiv(n_rows, BT), triton.cdiv(r2, BK))
    _quantize_pack_kernel[grid](
        h, out,
        n_rows, r2, h.stride(0), h.stride(1),
        BT=BT, BK=BK, num_warps=4,
    )
    return out
