"""Fused Triton kernels for Inkling-2 training on ROCm/CUDA.

Replaces the major eager / Inductor-bottlenecked hotspots in Inkling-2-Mini:
1. ``relative_attention_triton``: Causal packed-document GQA FlashAttention-2 with
   relative-distance bias ``rel_THE[q, h, q - k]`` (0 <= q - k < E), optional
   sliding window, natural-log LSE output, and exact ``grad_lse`` support.
   Splits tiles into far (``q - k >= E``, zero rel loads/stores) and near
   (``0 <= q - k < E``, direct non-atomic ``grad_rel_THE`` stores in ``bwd_dq``).
2. ``softcapped_swiglu_triton``: Fused FP32-compute softcapped SwiGLU saving only
   native-dtype ``(gate, up)`` for backward.
3. ``block_attn_res_triton``: Fused depth-wise RMS-normalized attention over
   residual block sources without materializing the ``[N, T, D]`` FP32 stack.
4. ``short_conv_static_triton`` / ``short_conv_dynamic_triton``: Fused causal
   depthwise short convolutions with residual tap and zero-atomic deterministic
   backward.
5. ``pair_rms_norm_concat_triton`` / ``gated_mix_triton``: Fused MessageController
   pointwise normalization and tanh-gated residual mixing.
"""

from __future__ import annotations

import os
from functools import cache

import torch
from torch.distributed.tensor import DTensor

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

_RMS_EPS = 1e-6
_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


def triton_enabled(tensor: torch.Tensor) -> bool:
    """Return True when fused Triton kernels should be used for ``tensor``."""
    if not _HAS_TRITON:
        return False
    if os.environ.get("MILES_INKLING2_TRITON", "1") == "0":
        return False
    if isinstance(tensor, DTensor):
        return False
    return tensor.is_cuda


def compute_doc_bounds(positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token ``(doc_starts, doc_ends)`` (int32, ``[T]``) with zero host sync.

    Matches ``PackedDocs.doc_ids = cumsum(positions == 0) - 1``: a new document begins
    wherever ``positions == 0`` (and at token 0). ``doc_starts[t]`` is the inclusive
    start index of ``t``'s document; ``doc_ends[t]`` is the exclusive end index.
    """
    length = positions.shape[0]
    device = positions.device
    idx = torch.arange(length, device=device, dtype=torch.int32)
    is_start = positions == 0
    is_start[0] = True
    doc_starts = torch.cummax(torch.where(is_start, idx, 0), dim=0).values

    is_end = torch.empty(length, device=device, dtype=torch.bool)
    if length > 1:
        is_end[:-1] = positions[1:] == 0
    is_end[-1] = True
    end_marker = torch.where(is_end, idx + 1, length)
    doc_ends = torch.cummin(end_marker.flip(0), dim=0).values.flip(0)
    return doc_starts.contiguous(), doc_ends.contiguous()


if _HAS_TRITON:
    _TL_RMS_EPS = tl.constexpr(_RMS_EPS)
    _TL_LOG2E = tl.constexpr(_LOG2E)
    _TL_LN2 = tl.constexpr(_LN2)

    # -------------------------------------------------------------------------
    # 1. Fused Relative-Bias Packed-Document FlashAttention-2 (Fwd + Bwd)
    # -------------------------------------------------------------------------

    @triton.jit(do_not_specialize=["T", "EXTENT", "WINDOW", "SCALE_LOG2"])
    def _rel_attn_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        REL_ptr,
        OUT_ptr,
        LSE_ptr,
        DOC_STARTS_ptr,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_rt,
        stride_rh,
        stride_re,
        stride_ot,
        stride_oh,
        stride_od,
        stride_lt,
        stride_lh,
        T,
        EXTENT,
        WINDOW,
        SCALE_LOG2,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        # Launch heaviest (largest q_start) blocks first to avoid tail wave stragglers
        pid_m = (tl.num_programs(1) - 1) - tl.program_id(1)
        h_kv = pid_h // GQA_GROUP

        q_start = pid_m * BM
        q_end = tl.minimum(q_start + BM, T)
        offs_m = q_start + tl.arange(0, BM)
        offs_m_i64 = offs_m.to(tl.int64)
        offs_n = tl.arange(0, BN)
        offs_d = tl.arange(0, BLOCK_D)
        q_mask = offs_m < T
        d_mask = offs_d < HEAD_DIM

        # Load Q tile [BM, BLOCK_D]
        q_ptrs = Q_ptr + offs_m_i64[:, None] * stride_qt + pid_h.to(tl.int64) * stride_qh + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0)

        # Per-query document starts (monotonically non-decreasing)
        q_doc_starts = tl.load(DOC_STARTS_ptr + offs_m, mask=q_mask, other=T)
        doc_start_first = tl.load(DOC_STARTS_ptr + q_start)
        doc_start_last = tl.load(DOC_STARTS_ptr + (q_end - 1))
        same_doc = doc_start_first == doc_start_last

        if HAS_WINDOW:
            k_min = tl.maximum(doc_start_first, q_start - WINDOW)
            k_min = tl.maximum(k_min, 0)
        else:
            k_min = doc_start_first
        k_max = q_end

        # Split [k_min, k_max) into:
        #   Far  [k_min, k_far_end): q_m - k_n >= EXTENT for all (m, n) -> no rel bias
        #   Near [k_far_end, k_max): may overlap 0 <= q_m - k_n < EXTENT
        raw_far_end = tl.minimum(k_max, q_start - EXTENT + 1)
        num_far_blocks = tl.maximum(0, (raw_far_end - k_min) // BN)
        k_far_end = k_min + num_far_blocks * BN

        m_i = tl.full([BM], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, BLOCK_D], dtype=tl.float32)

        k_base = K_ptr + h_kv.to(tl.int64) * stride_kh
        v_base = V_ptr + h_kv.to(tl.int64) * stride_vh
        rel_base = REL_ptr + pid_h.to(tl.int64) * stride_rh

        # ---- Loop 1: Far keys (q - k >= EXTENT, zero rel loads) ----
        # Hoist `same_doc and not HAS_WINDOW` outside the loop so the inner loop has no branches.
        if same_doc and (not HAS_WINDOW):
            for k_start in range(k_min, k_far_end, BN):
                k_idx = k_start + offs_n
                k_idx_i64 = k_idx.to(tl.int64)
                k_ptrs = k_base + k_idx_i64[:, None] * stride_kt + offs_d[None, :] * stride_kd
                v_ptrs = v_base + k_idx_i64[:, None] * stride_vt + offs_d[None, :] * stride_vd
                k = tl.load(k_ptrs, mask=d_mask[None, :], other=0.0)
                v = tl.load(v_ptrs, mask=d_mask[None, :], other=0.0)

                qk = tl.dot(q, tl.trans(k)) * SCALE_LOG2
                m_ij = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_new))
                p = tl.math.exp2(qk - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                m_i = m_new
        else:
            for k_start in range(k_min, k_far_end, BN):
                k_idx = k_start + offs_n
                k_idx_i64 = k_idx.to(tl.int64)
                k_ptrs = k_base + k_idx_i64[:, None] * stride_kt + offs_d[None, :] * stride_kd
                v_ptrs = v_base + k_idx_i64[:, None] * stride_vt + offs_d[None, :] * stride_vd
                k = tl.load(k_ptrs, mask=d_mask[None, :], other=0.0)
                v = tl.load(v_ptrs, mask=d_mask[None, :], other=0.0)

                qk = tl.dot(q, tl.trans(k)) * SCALE_LOG2
                valid = k_idx[None, :] >= q_doc_starts[:, None]
                if HAS_WINDOW:
                    valid = valid & ((offs_m[:, None] - k_idx[None, :]) <= WINDOW)
                qk = tl.where(valid, qk, -float("inf"))
                m_ij = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                m_new_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_new_safe))
                p = tl.math.exp2(qk - m_new_safe[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                m_i = m_new

        # ---- Loop 2: Near keys (overlaps 0 <= q - k < EXTENT and causal diagonal) ----
        for k_start in range(k_far_end, k_max, BN):
            k_idx = k_start + offs_n
            k_idx_i64 = k_idx.to(tl.int64)
            k_in_bounds = k_idx < T
            k_ptrs = k_base + k_idx_i64[:, None] * stride_kt + offs_d[None, :] * stride_kd
            v_ptrs = v_base + k_idx_i64[:, None] * stride_vt + offs_d[None, :] * stride_vd
            k = tl.load(k_ptrs, mask=k_in_bounds[:, None] & d_mask[None, :], other=0.0)
            v = tl.load(v_ptrs, mask=k_in_bounds[:, None] & d_mask[None, :], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * SCALE_LOG2

            dist = offs_m[:, None] - k_idx[None, :]
            valid = (dist >= 0) & (k_idx[None, :] >= q_doc_starts[:, None]) & k_in_bounds[None, :]
            if HAS_WINDOW:
                valid = valid & (dist <= WINDOW)

            rel_valid = valid & (dist < EXTENT) & q_mask[:, None]
            dist_safe = tl.where(rel_valid, dist, 0)
            rel_ptrs = rel_base + offs_m_i64[:, None] * stride_rt + dist_safe.to(tl.int64) * stride_re
            bias = tl.load(rel_ptrs, mask=rel_valid, other=0.0).to(tl.float32)
            qk = qk + bias * _TL_LOG2E
            qk = tl.where(valid, qk, -float("inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            m_new_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_new_safe))
            p = tl.math.exp2(qk - m_new_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

        inv_l = 1.0 / l_i
        out = acc * inv_l[:, None]
        lse_nat = (m_i + tl.math.log2(l_i)) * _TL_LN2

        o_ptrs = OUT_ptr + offs_m_i64[:, None] * stride_ot + pid_h.to(tl.int64) * stride_oh + offs_d[None, :] * stride_od
        tl.store(o_ptrs, out, mask=q_mask[:, None] & d_mask[None, :])
        l_ptrs = LSE_ptr + offs_m_i64 * stride_lt + pid_h.to(tl.int64) * stride_lh
        tl.store(l_ptrs, lse_nat, mask=q_mask)

    @triton.jit(do_not_specialize=["T", "EXTENT", "WINDOW", "SCALE", "SCALE_LOG2"])
    def _rel_attn_bwd_dq_drel_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        REL_ptr,
        DO_ptr,
        LSE_ptr,
        DELTA_ptr,
        DQ_ptr,
        DREL_ptr,
        DOC_STARTS_ptr,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_rt,
        stride_rh,
        stride_re,
        stride_dot,
        stride_doh,
        stride_dod,
        stride_lt,
        stride_lh,
        stride_dt,
        stride_dh,
        stride_dqt,
        stride_dqh,
        stride_dqd,
        stride_grt,
        stride_grh,
        stride_gre,
        T,
        EXTENT,
        WINDOW,
        SCALE,
        SCALE_LOG2,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
        STORE_DREL: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        # Launch heaviest (largest q_start) blocks first to avoid tail wave stragglers
        pid_m = (tl.num_programs(1) - 1) - tl.program_id(1)
        h_kv = pid_h // GQA_GROUP

        q_start = pid_m * BM
        q_end = tl.minimum(q_start + BM, T)
        offs_m = q_start + tl.arange(0, BM)
        offs_m_i64 = offs_m.to(tl.int64)
        offs_n = tl.arange(0, BN)
        offs_d = tl.arange(0, BLOCK_D)
        q_mask = offs_m < T
        d_mask = offs_d < HEAD_DIM

        pid_h_i64 = pid_h.to(tl.int64)
        q_ptrs = Q_ptr + offs_m_i64[:, None] * stride_qt + pid_h_i64 * stride_qh + offs_d[None, :] * stride_qd
        do_ptrs = DO_ptr + offs_m_i64[:, None] * stride_dot + pid_h_i64 * stride_doh + offs_d[None, :] * stride_dod
        q = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0)
        do = tl.load(do_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0).to(q.dtype)

        lse_log2 = tl.load(LSE_ptr + offs_m_i64 * stride_lt + pid_h_i64 * stride_lh, mask=q_mask, other=0.0) * _TL_LOG2E
        delta = tl.load(DELTA_ptr + offs_m_i64 * stride_dt + pid_h_i64 * stride_dh, mask=q_mask, other=0.0)

        q_doc_starts = tl.load(DOC_STARTS_ptr + offs_m, mask=q_mask, other=T)
        doc_start_first = tl.load(DOC_STARTS_ptr + q_start)
        doc_start_last = tl.load(DOC_STARTS_ptr + (q_end - 1))
        same_doc = doc_start_first == doc_start_last

        if HAS_WINDOW:
            k_min = tl.maximum(doc_start_first, q_start - WINDOW)
            k_min = tl.maximum(k_min, 0)
        else:
            k_min = doc_start_first
        k_max = q_end

        raw_far_end = tl.minimum(k_max, q_start - EXTENT + 1)
        num_far_blocks = tl.maximum(0, (raw_far_end - k_min) // BN)
        k_far_end = k_min + num_far_blocks * BN

        dq_acc = tl.zeros([BM, BLOCK_D], dtype=tl.float32)

        k_base = K_ptr + h_kv.to(tl.int64) * stride_kh
        v_base = V_ptr + h_kv.to(tl.int64) * stride_vh
        rel_base = REL_ptr + pid_h_i64 * stride_rh
        drel_base = DREL_ptr + pid_h_i64 * stride_grh

        # ---- Loop 1: Far keys (q - k >= EXTENT, zero rel loads / zero drel stores) ----
        if same_doc and (not HAS_WINDOW):
            for k_start in range(k_min, k_far_end, BN):
                k_idx = k_start + offs_n
                k_idx_i64 = k_idx.to(tl.int64)
                k_ptrs = k_base + k_idx_i64[:, None] * stride_kt + offs_d[None, :] * stride_kd
                v_ptrs = v_base + k_idx_i64[:, None] * stride_vt + offs_d[None, :] * stride_vd
                k = tl.load(k_ptrs, mask=d_mask[None, :], other=0.0)
                v = tl.load(v_ptrs, mask=d_mask[None, :], other=0.0)

                qk = tl.dot(q, tl.trans(k)) * SCALE_LOG2
                dp = tl.dot(do, tl.trans(v))
                p = tl.math.exp2(qk - lse_log2[:, None])
                ds = p * (dp - delta[:, None])
                dq_acc += tl.dot(ds.to(k.dtype), k)
        else:
            for k_start in range(k_min, k_far_end, BN):
                k_idx = k_start + offs_n
                k_idx_i64 = k_idx.to(tl.int64)
                k_ptrs = k_base + k_idx_i64[:, None] * stride_kt + offs_d[None, :] * stride_kd
                v_ptrs = v_base + k_idx_i64[:, None] * stride_vt + offs_d[None, :] * stride_vd
                k = tl.load(k_ptrs, mask=d_mask[None, :], other=0.0)
                v = tl.load(v_ptrs, mask=d_mask[None, :], other=0.0)

                qk = tl.dot(q, tl.trans(k)) * SCALE_LOG2
                dp = tl.dot(do, tl.trans(v))
                valid = k_idx[None, :] >= q_doc_starts[:, None]
                if HAS_WINDOW:
                    valid = valid & ((offs_m[:, None] - k_idx[None, :]) <= WINDOW)
                p = tl.where(valid, tl.math.exp2(qk - lse_log2[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq_acc += tl.dot(ds.to(k.dtype), k)

        # ---- Loop 2: Near keys (0 <= q - k < EXTENT, direct non-atomic drel store) ----
        for k_start in range(k_far_end, k_max, BN):
            k_idx = k_start + offs_n
            k_idx_i64 = k_idx.to(tl.int64)
            k_in_bounds = k_idx < T
            k_ptrs = k_base + k_idx_i64[:, None] * stride_kt + offs_d[None, :] * stride_kd
            v_ptrs = v_base + k_idx_i64[:, None] * stride_vt + offs_d[None, :] * stride_vd
            k = tl.load(k_ptrs, mask=k_in_bounds[:, None] & d_mask[None, :], other=0.0)
            v = tl.load(v_ptrs, mask=k_in_bounds[:, None] & d_mask[None, :], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * SCALE_LOG2
            dist = offs_m[:, None] - k_idx[None, :]
            valid = (dist >= 0) & (k_idx[None, :] >= q_doc_starts[:, None]) & k_in_bounds[None, :]
            if HAS_WINDOW:
                valid = valid & (dist <= WINDOW)

            rel_valid = valid & (dist < EXTENT) & q_mask[:, None]
            dist_safe = tl.where(rel_valid, dist, 0).to(tl.int64)
            rel_ptrs = rel_base + offs_m_i64[:, None] * stride_rt + dist_safe * stride_re
            bias = tl.load(rel_ptrs, mask=rel_valid, other=0.0).to(tl.float32)
            qk = qk + bias * _TL_LOG2E

            p = tl.where(valid, tl.math.exp2(qk - lse_log2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])

            if STORE_DREL:
                drel_ptrs = drel_base + offs_m_i64[:, None] * stride_grt + dist_safe * stride_gre
                tl.store(drel_ptrs, ds, mask=rel_valid)

            dq_acc += tl.dot(ds.to(k.dtype), k)

        dq_acc = dq_acc * SCALE
        dq_ptrs = DQ_ptr + offs_m_i64[:, None] * stride_dqt + pid_h_i64 * stride_dqh + offs_d[None, :] * stride_dqd
        tl.store(dq_ptrs, dq_acc, mask=q_mask[:, None] & d_mask[None, :])

    @triton.jit(do_not_specialize=["T", "EXTENT", "WINDOW", "SCALE", "SCALE_LOG2"])
    def _rel_attn_bwd_dkdv_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        REL_ptr,
        DO_ptr,
        LSE_ptr,
        DELTA_ptr,
        DK_ptr,
        DV_ptr,
        DOC_ENDS_ptr,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_rt,
        stride_rh,
        stride_re,
        stride_dot,
        stride_doh,
        stride_dod,
        stride_lt,
        stride_lh,
        stride_dt,
        stride_dh,
        stride_dkt,
        stride_dkh,
        stride_dkd,
        stride_dvt,
        stride_dvh,
        stride_dvd,
        T,
        EXTENT,
        WINDOW,
        SCALE,
        SCALE_LOG2,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
    ):
        # Parallelize over all H query heads (pid_h) and K blocks (pid_n, launching
        # heaviest small-k blocks first across all H heads) to eliminate GQA unroll
        # register spilling and causal tail load imbalance.
        pid_h = tl.program_id(0)
        pid_n = tl.program_id(1)
        h_kv = pid_h // GQA_GROUP

        k_start = pid_n * BN
        k_end = tl.minimum(k_start + BN, T)
        offs_n = k_start + tl.arange(0, BN)
        offs_n_i64 = offs_n.to(tl.int64)
        offs_m_base = tl.arange(0, BM)
        offs_d = tl.arange(0, BLOCK_D)
        k_mask = offs_n < T
        d_mask = offs_d < HEAD_DIM

        pid_h_i64 = pid_h.to(tl.int64)
        h_kv_i64 = h_kv.to(tl.int64)
        k_ptrs = K_ptr + offs_n_i64[:, None] * stride_kt + h_kv_i64 * stride_kh + offs_d[None, :] * stride_kd
        v_ptrs = V_ptr + offs_n_i64[:, None] * stride_vt + h_kv_i64 * stride_vh + offs_d[None, :] * stride_vd
        k = tl.load(k_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0)
        v = tl.load(v_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0)

        k_doc_ends = tl.load(DOC_ENDS_ptr + offs_n, mask=k_mask, other=0)
        doc_end_first = tl.load(DOC_ENDS_ptr + k_start)
        doc_end_last = tl.load(DOC_ENDS_ptr + (k_end - 1))
        same_doc = doc_end_first == doc_end_last

        q_min = k_start
        if HAS_WINDOW:
            q_max = tl.minimum(doc_end_last, (k_end - 1) + WINDOW + 1)
        else:
            q_max = doc_end_last
        q_max = tl.minimum(q_max, T)

        # Split [q_min, q_max) into:
        #   Near [q_min, q_near_end): may overlap 0 <= q_m - k_n < EXTENT
        #   Far  [q_near_end, q_max): q_m - k_n >= EXTENT for all (m, n) -> no rel bias
        raw_near_end = tl.minimum(q_max, (k_end - 1) + EXTENT)
        num_near_blocks = tl.maximum(0, (raw_near_end - q_min + BM - 1) // BM)
        q_near_end = tl.minimum(q_max, q_min + num_near_blocks * BM)

        dk_acc = tl.zeros([BN, BLOCK_D], dtype=tl.float32)
        dv_acc = tl.zeros([BN, BLOCK_D], dtype=tl.float32)

        q_base = Q_ptr + pid_h_i64 * stride_qh
        do_base = DO_ptr + pid_h_i64 * stride_doh
        rel_base = REL_ptr + pid_h_i64 * stride_rh
        lse_base = LSE_ptr + pid_h_i64 * stride_lh
        delta_base = DELTA_ptr + pid_h_i64 * stride_dh

        # ---- Loop 1: Near queries (overlaps 0 <= q - k < EXTENT and causal diagonal) ----
        for q_start in range(q_min, q_near_end, BM):
            q_idx = q_start + offs_m_base
            q_idx_i64 = q_idx.to(tl.int64)
            q_in_bounds = q_idx < q_max
            q_ptrs = q_base + q_idx_i64[:, None] * stride_qt + offs_d[None, :] * stride_qd
            do_ptrs = do_base + q_idx_i64[:, None] * stride_dot + offs_d[None, :] * stride_dod
            q = tl.load(q_ptrs, mask=q_in_bounds[:, None] & d_mask[None, :], other=0.0)
            do = tl.load(do_ptrs, mask=q_in_bounds[:, None] & d_mask[None, :], other=0.0)
            lse_log2 = tl.load(lse_base + q_idx_i64 * stride_lt, mask=q_in_bounds, other=0.0) * _TL_LOG2E
            delta = tl.load(delta_base + q_idx_i64 * stride_dt, mask=q_in_bounds, other=0.0)

            ktq = tl.dot(k, tl.trans(q)) * SCALE_LOG2
            dist = q_idx[None, :] - offs_n[:, None]
            valid = (dist >= 0) & (q_idx[None, :] < k_doc_ends[:, None]) & q_in_bounds[None, :] & k_mask[:, None]
            if HAS_WINDOW:
                valid = valid & (dist <= WINDOW)

            rel_valid = valid & (dist < EXTENT)
            dist_safe = tl.where(rel_valid, dist, 0).to(tl.int64)
            rel_ptrs = rel_base + q_idx_i64[None, :] * stride_rt + dist_safe * stride_re
            bias = tl.load(rel_ptrs, mask=rel_valid, other=0.0).to(tl.float32)
            ktq = ktq + bias * _TL_LOG2E

            pt = tl.where(valid, tl.math.exp2(ktq - lse_log2[None, :]), 0.0)
            dv_acc += tl.dot(pt.to(do.dtype), do)
            dpt = tl.dot(v, tl.trans(do))
            dst = pt * (dpt - delta[None, :])
            dk_acc += tl.dot(dst.to(q.dtype), q)

        # ---- Loop 2: Far queries (q - k >= EXTENT, zero rel loads) ----
        # Hoist `same_doc and not HAS_WINDOW` outside the loop so the hot inner loop has no branches.
        if same_doc and (not HAS_WINDOW):
            q_far_full_end = q_near_end + tl.maximum(0, (q_max - q_near_end) // BM) * BM
            for q_start in range(q_near_end, q_far_full_end, BM):
                q_idx = q_start + offs_m_base
                q_idx_i64 = q_idx.to(tl.int64)
                q_ptrs = q_base + q_idx_i64[:, None] * stride_qt + offs_d[None, :] * stride_qd
                do_ptrs = do_base + q_idx_i64[:, None] * stride_dot + offs_d[None, :] * stride_dod
                q = tl.load(q_ptrs, mask=d_mask[None, :], other=0.0)
                do = tl.load(do_ptrs, mask=d_mask[None, :], other=0.0)
                lse_log2 = tl.load(lse_base + q_idx_i64 * stride_lt) * _TL_LOG2E
                delta = tl.load(delta_base + q_idx_i64 * stride_dt)

                ktq = tl.dot(k, tl.trans(q)) * SCALE_LOG2
                pt = tl.math.exp2(ktq - lse_log2[None, :])
                dv_acc += tl.dot(pt.to(do.dtype), do)
                dpt = tl.dot(v, tl.trans(do))
                dst = pt * (dpt - delta[None, :])
                dk_acc += tl.dot(dst.to(q.dtype), q)

            if q_far_full_end < q_max:
                q_idx = q_far_full_end + offs_m_base
                q_idx_i64 = q_idx.to(tl.int64)
                q_in_bounds = q_idx < q_max
                q_ptrs = q_base + q_idx_i64[:, None] * stride_qt + offs_d[None, :] * stride_qd
                do_ptrs = do_base + q_idx_i64[:, None] * stride_dot + offs_d[None, :] * stride_dod
                q = tl.load(q_ptrs, mask=q_in_bounds[:, None] & d_mask[None, :], other=0.0)
                do = tl.load(do_ptrs, mask=q_in_bounds[:, None] & d_mask[None, :], other=0.0)
                lse_log2 = tl.load(lse_base + q_idx_i64 * stride_lt, mask=q_in_bounds, other=0.0) * _TL_LOG2E
                delta = tl.load(delta_base + q_idx_i64 * stride_dt, mask=q_in_bounds, other=0.0)

                ktq = tl.dot(k, tl.trans(q)) * SCALE_LOG2
                pt = tl.where(q_in_bounds[None, :], tl.math.exp2(ktq - lse_log2[None, :]), 0.0)
                dv_acc += tl.dot(pt.to(do.dtype), do)
                dpt = tl.dot(v, tl.trans(do))
                dst = pt * (dpt - delta[None, :])
                dk_acc += tl.dot(dst.to(q.dtype), q)
        else:
            for q_start in range(q_near_end, q_max, BM):
                q_idx = q_start + offs_m_base
                q_idx_i64 = q_idx.to(tl.int64)
                q_in_bounds = q_idx < q_max
                q_ptrs = q_base + q_idx_i64[:, None] * stride_qt + offs_d[None, :] * stride_qd
                do_ptrs = do_base + q_idx_i64[:, None] * stride_dot + offs_d[None, :] * stride_dod
                q = tl.load(q_ptrs, mask=q_in_bounds[:, None] & d_mask[None, :], other=0.0)
                do = tl.load(do_ptrs, mask=q_in_bounds[:, None] & d_mask[None, :], other=0.0)
                lse_log2 = tl.load(lse_base + q_idx_i64 * stride_lt, mask=q_in_bounds, other=0.0) * _TL_LOG2E
                delta = tl.load(delta_base + q_idx_i64 * stride_dt, mask=q_in_bounds, other=0.0)

                ktq = tl.dot(k, tl.trans(q)) * SCALE_LOG2
                valid = (q_idx[None, :] < k_doc_ends[:, None]) & q_in_bounds[None, :] & k_mask[:, None]
                if HAS_WINDOW:
                    valid = valid & ((q_idx[None, :] - offs_n[:, None]) <= WINDOW)
                pt = tl.where(valid, tl.math.exp2(ktq - lse_log2[None, :]), 0.0)
                dv_acc += tl.dot(pt.to(do.dtype), do)
                dpt = tl.dot(v, tl.trans(do))
                dst = pt * (dpt - delta[None, :])
                dk_acc += tl.dot(dst.to(q.dtype), q)

        dk_acc = dk_acc * SCALE
        dk_ptrs = DK_ptr + offs_n_i64[:, None] * stride_dkt + pid_h_i64 * stride_dkh + offs_d[None, :] * stride_dkd
        dv_ptrs = DV_ptr + offs_n_i64[:, None] * stride_dvt + pid_h_i64 * stride_dvh + offs_d[None, :] * stride_dvd
        tl.store(dk_ptrs, dk_acc, mask=k_mask[:, None] & d_mask[None, :])
        tl.store(dv_ptrs, dv_acc, mask=k_mask[:, None] & d_mask[None, :])

    class _RelativeAttentionTritonFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            q_THD: torch.Tensor,
            k_TKD: torch.Tensor,
            v_TKD: torch.Tensor,
            rel_THE: torch.Tensor,
            doc_starts: torch.Tensor,
            doc_ends: torch.Tensor,
            window: int | None,
            scale: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            q = q_THD.contiguous()
            k = k_TKD.contiguous()
            v = v_TKD.contiguous()
            rel = rel_THE.contiguous()

            T, H, D = q.shape
            _, Hkv, _ = k.shape
            E = rel.shape[2]
            assert H % Hkv == 0, f"n_heads={H} must be divisible by n_kv_heads={Hkv}"
            gqa_group = H // Hkv
            block_d = max(16, triton.next_power_of_2(D))

            out = torch.empty((T, H, D), device=q.device, dtype=torch.float32)
            lse = torch.empty((T, H), device=q.device, dtype=torch.float32)

            BM = 128
            BN = 64
            grid = (H, triton.cdiv(T, BM))
            _rel_attn_fwd_kernel[grid](
                q,
                k,
                v,
                rel,
                out,
                lse,
                doc_starts,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                rel.stride(0),
                rel.stride(1),
                rel.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                lse.stride(0),
                lse.stride(1),
                T,
                E,
                0 if window is None else window,
                scale * _LOG2E,
                GQA_GROUP=gqa_group,
                HEAD_DIM=D,
                BLOCK_D=block_d,
                BM=BM,
                BN=BN,
                HAS_WINDOW=window is not None,
                num_warps=4,
                num_stages=1,
            )

            ctx.save_for_backward(q, k, v, rel, out, lse, doc_starts, doc_ends)
            ctx.window = window
            ctx.scale = scale
            ctx.gqa_group = gqa_group
            ctx.head_dim = D
            ctx.block_d = block_d
            return out, lse

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor, grad_lse: torch.Tensor | None):
            q, k, v, rel, out, lse, doc_starts, doc_ends = ctx.saved_tensors
            window = ctx.window
            scale = ctx.scale
            gqa_group = ctx.gqa_group
            D = ctx.head_dim
            block_d = ctx.block_d

            T, H, _ = q.shape
            _, Hkv, _ = k.shape
            E = rel.shape[2]

            do_f32 = grad_out.contiguous()
            # Exact delta incorporating grad_lse:
            #   dL/ds = P * (dot(do, v) - (dot(do, out) - grad_lse))
            delta = (do_f32.float() * out).sum(dim=-1)
            if grad_lse is not None:
                delta = delta - grad_lse.float()
            delta = delta.contiguous()
            # Pre-cast grad_out once to q.dtype (bf16) so bwd_dkdv halves HBM traffic on do loads
            do = do_f32.to(q.dtype).contiguous()

            need_dq = ctx.needs_input_grad[0]
            need_dk = ctx.needs_input_grad[1]
            need_dv = ctx.needs_input_grad[2]
            need_drel = ctx.needs_input_grad[3]

            dq = torch.empty_like(q) if (need_dq or need_drel) else None
            drel = torch.zeros_like(rel) if need_drel else None

            BM_Q = 128
            BN_Q = 64
            if need_dq or need_drel:
                drel_arg = drel if need_drel else rel
                grid_q = (H, triton.cdiv(T, BM_Q))
                _rel_attn_bwd_dq_drel_kernel[grid_q](
                    q,
                    k,
                    v,
                    rel,
                    do,
                    lse,
                    delta,
                    dq,
                    drel_arg,
                    doc_starts,
                    q.stride(0),
                    q.stride(1),
                    q.stride(2),
                    k.stride(0),
                    k.stride(1),
                    k.stride(2),
                    v.stride(0),
                    v.stride(1),
                    v.stride(2),
                    rel.stride(0),
                    rel.stride(1),
                    rel.stride(2),
                    do.stride(0),
                    do.stride(1),
                    do.stride(2),
                    lse.stride(0),
                    lse.stride(1),
                    delta.stride(0),
                    delta.stride(1),
                    dq.stride(0),
                    dq.stride(1),
                    dq.stride(2),
                    drel_arg.stride(0),
                    drel_arg.stride(1),
                    drel_arg.stride(2),
                    T,
                    E,
                    0 if window is None else window,
                    scale,
                    scale * _LOG2E,
                    GQA_GROUP=gqa_group,
                    HEAD_DIM=D,
                    BLOCK_D=block_d,
                    BM=BM_Q,
                    BN=BN_Q,
                    HAS_WINDOW=window is not None,
                    STORE_DREL=need_drel,
                    num_warps=4,
                    num_stages=1,
                )
                if not need_dq:
                    dq = None

            dk = None
            dv = None
            if need_dk or need_dv:
                dk_exp = torch.empty((T, H, D), device=k.device, dtype=k.dtype)
                dv_exp = torch.empty((T, H, D), device=v.device, dtype=v.dtype)
                BM_KV = 32
                BN_KV = 128
                grid_k = (H, triton.cdiv(T, BN_KV))
                _rel_attn_bwd_dkdv_kernel[grid_k](
                    q,
                    k,
                    v,
                    rel,
                    do,
                    lse,
                    delta,
                    dk_exp,
                    dv_exp,
                    doc_ends,
                    q.stride(0),
                    q.stride(1),
                    q.stride(2),
                    k.stride(0),
                    k.stride(1),
                    k.stride(2),
                    v.stride(0),
                    v.stride(1),
                    v.stride(2),
                    rel.stride(0),
                    rel.stride(1),
                    rel.stride(2),
                    do.stride(0),
                    do.stride(1),
                    do.stride(2),
                    lse.stride(0),
                    lse.stride(1),
                    delta.stride(0),
                    delta.stride(1),
                    dk_exp.stride(0),
                    dk_exp.stride(1),
                    dk_exp.stride(2),
                    dv_exp.stride(0),
                    dv_exp.stride(1),
                    dv_exp.stride(2),
                    T,
                    E,
                    0 if window is None else window,
                    scale,
                    scale * _LOG2E,
                    GQA_GROUP=gqa_group,
                    HEAD_DIM=D,
                    BLOCK_D=block_d,
                    BM=BM_KV,
                    BN=BN_KV,
                    HAS_WINDOW=window is not None,
                    num_warps=4,
                    num_stages=1,
                )
                if gqa_group > 1:
                    dk = dk_exp.view(T, Hkv, gqa_group, D).sum(dim=2, dtype=torch.float32).to(k.dtype) if need_dk else None
                    dv = dv_exp.view(T, Hkv, gqa_group, D).sum(dim=2, dtype=torch.float32).to(v.dtype) if need_dv else None
                else:
                    dk = dk_exp if need_dk else None
                    dv = dv_exp if need_dv else None

            return dq, dk, dv, drel, None, None, None, None

    # -------------------------------------------------------------------------
    # 2. Fused SoftcappedSwiGLU (1-pass Fwd + 1-pass Bwd)
    # -------------------------------------------------------------------------

    @triton.jit(do_not_specialize=["N", "GATE_CAP", "UP_CAP"])
    def _softcapped_swiglu_fwd_kernel(
        GATE_ptr,
        UP_ptr,
        OUT_ptr,
        N,
        GATE_CAP,
        UP_CAP,
        HAS_GATE_CAP: tl.constexpr,
        HAS_UP_CAP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        g = tl.load(GATE_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(UP_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE_CAP:
            tg = 2.0 * tl.sigmoid(2.0 * (g / GATE_CAP)) - 1.0
            cg = GATE_CAP * tg
        else:
            cg = g
        if HAS_UP_CAP:
            tu = 2.0 * tl.sigmoid(2.0 * (u / UP_CAP)) - 1.0
            cu = UP_CAP * tu
        else:
            cu = u
        out = cg * tl.sigmoid(g) * cu
        tl.store(OUT_ptr + offs, out, mask=mask)

    @triton.jit(do_not_specialize=["N", "GATE_CAP", "UP_CAP"])
    def _softcapped_swiglu_bwd_kernel(
        GATE_ptr,
        UP_ptr,
        GO_ptr,
        GG_ptr,
        GU_ptr,
        N,
        GATE_CAP,
        UP_CAP,
        HAS_GATE_CAP: tl.constexpr,
        HAS_UP_CAP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        g = tl.load(GATE_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(UP_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        go = tl.load(GO_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE_CAP:
            tg = 2.0 * tl.sigmoid(2.0 * (g / GATE_CAP)) - 1.0
            cg = GATE_CAP * tg
            dcg = 1.0 - tg * tg
        else:
            cg = g
            dcg = 1.0
        if HAS_UP_CAP:
            tu = 2.0 * tl.sigmoid(2.0 * (u / UP_CAP)) - 1.0
            cu = UP_CAP * tu
            dcu = 1.0 - tu * tu
        else:
            cu = u
            dcu = 1.0
        sig = tl.sigmoid(g)
        dsig = sig * (1.0 - sig)
        gg = go * cu * (dcg * sig + cg * dsig)
        gu = go * cg * sig * dcu
        tl.store(GG_ptr + offs, gg, mask=mask)
        tl.store(GU_ptr + offs, gu, mask=mask)

    class _SoftcappedSwiGLUTritonFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
            g = gate.contiguous()
            u = up.contiguous()
            out = torch.empty_like(g)
            n = g.numel()
            if n > 0:
                BLOCK = 1024
                _softcapped_swiglu_fwd_kernel[(triton.cdiv(n, BLOCK),)](
                    g,
                    u,
                    out,
                    n,
                    float(gate_cap),
                    float(up_cap),
                    HAS_GATE_CAP=gate_cap > 0,
                    HAS_UP_CAP=up_cap > 0,
                    BLOCK=BLOCK,
                    num_warps=4,
                )
            ctx.save_for_backward(g, u)
            ctx.gate_cap = gate_cap
            ctx.up_cap = up_cap
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            g, u = ctx.saved_tensors
            go = grad_out.contiguous()
            gg = torch.empty_like(g)
            gu = torch.empty_like(u)
            n = g.numel()
            if n > 0:
                BLOCK = 1024
                _softcapped_swiglu_bwd_kernel[(triton.cdiv(n, BLOCK),)](
                    g,
                    u,
                    go,
                    gg,
                    gu,
                    n,
                    float(ctx.gate_cap),
                    float(ctx.up_cap),
                    HAS_GATE_CAP=ctx.gate_cap > 0,
                    HAS_UP_CAP=ctx.up_cap > 0,
                    BLOCK=BLOCK,
                    num_warps=4,
                )
            return gg, gu, None, None

    # -------------------------------------------------------------------------
    # 3. Fused Block Attention Residuals (no [N, T, D] FP32 stack)
    # -------------------------------------------------------------------------

    _BLOCK_ATTN_RES_MAX_N = 8

    @triton.jit
    def _load_src_row(
        s_idx: tl.constexpr,
        row_offset,
        d_offs,
        d_mask,
        P0,
        P1,
        P2,
        P3,
        P4,
        P5,
        P6,
        P7,
        P_ADD,
        N: tl.constexpr,
        HAS_ADDEND: tl.constexpr,
    ):
        if s_idx == 0:
            v = tl.load(P0 + row_offset + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        elif s_idx == 1:
            v = tl.load(P1 + row_offset + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        elif s_idx == 2:
            v = tl.load(P2 + row_offset + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        elif s_idx == 3:
            v = tl.load(P3 + row_offset + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        elif s_idx == 4:
            v = tl.load(P4 + row_offset + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        elif s_idx == 5:
            v = tl.load(P5 + row_offset + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        elif s_idx == 6:
            v = tl.load(P6 + row_offset + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        else:
            v = tl.load(P7 + row_offset + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        if HAS_ADDEND and (s_idx == N - 1):
            v = v + tl.load(P_ADD + row_offset + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        return v

    @triton.jit
    def _store_src_row(
        s_idx: tl.constexpr,
        row_offset,
        d_offs,
        d_mask,
        val,
        G0,
        G1,
        G2,
        G3,
        G4,
        G5,
        G6,
        G7,
    ):
        if s_idx == 0:
            tl.store(G0 + row_offset + d_offs, val, mask=d_mask)
        elif s_idx == 1:
            tl.store(G1 + row_offset + d_offs, val, mask=d_mask)
        elif s_idx == 2:
            tl.store(G2 + row_offset + d_offs, val, mask=d_mask)
        elif s_idx == 3:
            tl.store(G3 + row_offset + d_offs, val, mask=d_mask)
        elif s_idx == 4:
            tl.store(G4 + row_offset + d_offs, val, mask=d_mask)
        elif s_idx == 5:
            tl.store(G5 + row_offset + d_offs, val, mask=d_mask)
        elif s_idx == 6:
            tl.store(G6 + row_offset + d_offs, val, mask=d_mask)
        else:
            tl.store(G7 + row_offset + d_offs, val, mask=d_mask)

    @triton.jit(do_not_specialize=["T", "INV_SQRT_D"])
    def _block_attn_res_fwd_kernel(
        P0,
        P1,
        P2,
        P3,
        P4,
        P5,
        P6,
        P7,
        P_ADD,
        Q_ptr,
        OUT_ptr,
        INV_RMS_ptr,
        PROBS_ptr,
        T,
        INV_SQRT_D,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        N: tl.constexpr,
        HAS_ADDEND: tl.constexpr,
    ):
        t = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        row_offset = t.to(tl.int64) * D
        inv_d = 1.0 / D

        if N == 1:
            v0 = _load_src_row(0, row_offset, offs_d, d_mask, P0, P1, P2, P3, P4, P5, P6, P7, P_ADD, N, HAS_ADDEND)
            inv_rms0 = tl.math.rsqrt(tl.sum(v0 * v0, axis=0) * inv_d + _TL_RMS_EPS)
            tl.store(INV_RMS_ptr + t, inv_rms0)
            tl.store(PROBS_ptr + t, 1.0)
            tl.store(OUT_ptr + row_offset + offs_d, v0 * inv_rms0, mask=d_mask)
            return

        eff_q = tl.load(Q_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32) * INV_SQRT_D

        # Pass 1: compute inv_rms[s] and logits[s] into an 8-element register vector (zero load-after-store)
        offs_n = tl.arange(0, 8)
        inv_rms_vec = tl.zeros([8], dtype=tl.float32)
        logits_vec = tl.full([8], -float("inf"), dtype=tl.float32)
        for s in tl.static_range(N):
            v = _load_src_row(s, row_offset, offs_d, d_mask, P0, P1, P2, P3, P4, P5, P6, P7, P_ADD, N, HAS_ADDEND)
            inv_rms = tl.math.rsqrt(tl.sum(v * v, axis=0) * inv_d + _TL_RMS_EPS)
            logit = tl.sum(v * eff_q, axis=0) * inv_rms
            inv_rms_vec = tl.where(offs_n == s, inv_rms, inv_rms_vec)
            logits_vec = tl.where(offs_n == s, logit, logits_vec)

        max_logit = tl.max(logits_vec, axis=0)
        exp_vec = tl.where(offs_n < N, tl.math.exp(logits_vec - max_logit), 0.0)
        probs_vec = exp_vec / tl.sum(exp_vec, axis=0)

        # Save inv_rms and probs once for backward
        n_mask = offs_n < N
        tl.store(INV_RMS_ptr + offs_n.to(tl.int64) * T + t, inv_rms_vec, mask=n_mask)
        tl.store(PROBS_ptr + offs_n.to(tl.int64) * T + t, probs_vec, mask=n_mask)

        weights_vec = probs_vec * inv_rms_vec

        # Pass 2: accumulate weighted normalized output (sources hit L1/L2 cache)
        out = tl.zeros([BLOCK_D], dtype=tl.float32)
        for s in tl.static_range(N):
            w_s = tl.sum(tl.where(offs_n == s, weights_vec, 0.0), axis=0)
            v = _load_src_row(s, row_offset, offs_d, d_mask, P0, P1, P2, P3, P4, P5, P6, P7, P_ADD, N, HAS_ADDEND)
            out += w_s * v

        tl.store(OUT_ptr + row_offset + offs_d, out, mask=d_mask)

    @triton.jit(do_not_specialize=["T", "ROWS_PER_CTA", "INV_SQRT_D"])
    def _block_attn_res_bwd_kernel(
        P0,
        P1,
        P2,
        P3,
        P4,
        P5,
        P6,
        P7,
        P_ADD,
        Q_ptr,
        GO_ptr,
        INV_RMS_ptr,
        PROBS_ptr,
        G0,
        G1,
        G2,
        G3,
        G4,
        G5,
        G6,
        G7,
        DQ_PARTIAL_ptr,
        T,
        ROWS_PER_CTA,
        INV_SQRT_D,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        N: tl.constexpr,
        HAS_ADDEND: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t_start = pid * ROWS_PER_CTA
        t_end = tl.minimum(t_start + ROWS_PER_CTA, T)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        inv_d = 1.0 / D

        if N == 1:
            for t in range(t_start, t_end):
                row_offset = t.to(tl.int64) * D
                go = tl.load(GO_ptr + row_offset + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                v0 = _load_src_row(0, row_offset, offs_d, d_mask, P0, P1, P2, P3, P4, P5, P6, P7, P_ADD, N, HAS_ADDEND)
                inv_rms0 = tl.load(INV_RMS_ptr + t)
                dot_go_v = tl.sum(go * v0, axis=0)
                dv0 = inv_rms0 * go - (inv_rms0 * inv_rms0 * inv_rms0 * inv_d * dot_go_v) * v0
                _store_src_row(0, row_offset, offs_d, d_mask, dv0, G0, G1, G2, G3, G4, G5, G6, G7)
            return

        eff_q = tl.load(Q_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32) * INV_SQRT_D
        dq_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        t_stride = tl.cast(T, tl.int64)

        for t in range(t_start, t_end):
            t_i64 = t.to(tl.int64)
            row_offset = t_i64 * D
            go = tl.load(GO_ptr + row_offset + offs_d, mask=d_mask, other=0.0).to(tl.float32)

            # Pass 1: compute mean_c = sum_s p_s * (inv_rms_s * dot(go, v_s))
            mean_c = 0.0
            for s in tl.static_range(N):
                v = _load_src_row(s, row_offset, offs_d, d_mask, P0, P1, P2, P3, P4, P5, P6, P7, P_ADD, N, HAS_ADDEND)
                inv_rms = tl.load(INV_RMS_ptr + s * t_stride + t_i64)
                p = tl.load(PROBS_ptr + s * t_stride + t_i64)
                c_s = inv_rms * tl.sum(go * v, axis=0)
                mean_c += p * c_s

            # Pass 2: compute d_v_s and accumulate dq_acc (sources hit L1 cache)
            for s in tl.static_range(N):
                v = _load_src_row(s, row_offset, offs_d, d_mask, P0, P1, P2, P3, P4, P5, P6, P7, P_ADD, N, HAS_ADDEND)
                inv_rms = tl.load(INV_RMS_ptr + s * t_stride + t_i64)
                p = tl.load(PROBS_ptr + s * t_stride + t_i64)
                dot_go_v = tl.sum(go * v, axis=0)
                dot_q_v = tl.sum(eff_q * v, axis=0)
                c_s = inv_rms * dot_go_v
                d_logit = p * (c_s - mean_c)

                d_u = p * go + d_logit * eff_q
                dot_du_v = p * dot_go_v + d_logit * dot_q_v
                d_v = inv_rms * d_u - (inv_rms * inv_rms * inv_rms * inv_d * dot_du_v) * v
                _store_src_row(s, row_offset, offs_d, d_mask, d_v, G0, G1, G2, G3, G4, G5, G6, G7)
                dq_acc += (d_logit * inv_rms) * v

        tl.store(DQ_PARTIAL_ptr + pid.to(tl.int64) * D + offs_d, dq_acc * INV_SQRT_D, mask=d_mask)

    class _BlockAttnResTritonFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            query: torch.Tensor,
            partial_addend: torch.Tensor | None,
            *sources: torch.Tensor,
        ) -> torch.Tensor:
            n = len(sources)
            assert 1 <= n <= _BLOCK_ATTN_RES_MAX_N
            srcs = [s.contiguous() for s in sources]
            addend = partial_addend.contiguous() if partial_addend is not None else None
            # Clone query (1D, [D]) so saved_tensors never aliases an FSDP-unsharded parameter
            # storage (e.g. LoopQueries.queries) that gets freed when its module returns.
            q = query.contiguous().clone()

            T, D = srcs[0].shape
            block_d = max(64, triton.next_power_of_2(D))
            out = torch.empty((T, D), device=q.device, dtype=torch.float32)
            inv_rms = torch.empty((n, T), device=q.device, dtype=torch.float32)
            probs = torch.empty((n, T), device=q.device, dtype=torch.float32)

            padded = list(srcs) + [srcs[0]] * (_BLOCK_ATTN_RES_MAX_N - n)
            add_arg = addend if addend is not None else srcs[0]
            num_warps = 8 if block_d >= 2048 else 4
            if T > 0:
                _block_attn_res_fwd_kernel[(T,)](
                    *padded,
                    add_arg,
                    q,
                    out,
                    inv_rms,
                    probs,
                    T,
                    float(D**-0.5),
                    D=D,
                    BLOCK_D=block_d,
                    N=n,
                    HAS_ADDEND=addend is not None,
                    num_warps=num_warps,
                )

            saved = [q, inv_rms, probs, *srcs]
            if addend is not None:
                saved.append(addend)
            ctx.save_for_backward(*saved)
            ctx.n_sources = n
            ctx.has_addend = addend is not None
            ctx.block_d = block_d
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            saved = ctx.saved_tensors
            n = ctx.n_sources
            has_addend = ctx.has_addend
            block_d = ctx.block_d

            q = saved[0]
            inv_rms = saved[1]
            probs = saved[2]
            srcs = list(saved[3 : 3 + n])
            addend = saved[3 + n] if has_addend else None

            T, D = srcs[0].shape
            go = grad_out.contiguous()
            grad_srcs = [torch.empty_like(s) for s in srcs]

            padded_srcs = srcs + [srcs[0]] * (_BLOCK_ATTN_RES_MAX_N - n)
            padded_grads = grad_srcs + [grad_srcs[0]] * (_BLOCK_ATTN_RES_MAX_N - n)
            add_arg = addend if has_addend else srcs[0]

            if T > 0:
                max_ctas = 1024
                rows_per_cta = max(1, (T + max_ctas - 1) // max_ctas)
                num_ctas = triton.cdiv(T, rows_per_cta)
                dq_partial = (
                    torch.empty((num_ctas, D), device=q.device, dtype=torch.float32)
                    if n > 1
                    else torch.empty((1, 1), device=q.device, dtype=torch.float32)
                )
                num_warps = 8 if block_d >= 2048 else 4
                _block_attn_res_bwd_kernel[(num_ctas,)](
                    *padded_srcs,
                    add_arg,
                    q,
                    go,
                    inv_rms,
                    probs,
                    *padded_grads,
                    dq_partial,
                    T,
                    rows_per_cta,
                    float(D**-0.5),
                    D=D,
                    BLOCK_D=block_d,
                    N=n,
                    HAS_ADDEND=has_addend,
                    num_warps=num_warps,
                )
                grad_q = dq_partial.sum(dim=0).to(q.dtype) if (n > 1 and ctx.needs_input_grad[0]) else None
            else:
                grad_q = torch.zeros_like(q) if (n > 1 and ctx.needs_input_grad[0]) else None

            if has_addend and ctx.needs_input_grad[1]:
                grad_addend = grad_srcs[-1].to(addend.dtype, copy=True)
            else:
                grad_addend = None

            return (grad_q, grad_addend, *grad_srcs)

    # -------------------------------------------------------------------------
    # 4. Fused Causal ShortConv (Static & Dynamic)
    # -------------------------------------------------------------------------

    @triton.jit(do_not_specialize=["T", "SCALE"])
    def _short_conv_static_fwd_kernel(
        X_ptr,
        W_ptr,
        POS_ptr,
        OUT_ptr,
        T,
        C,
        SCALE,
        WIDTH: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t_i64 = offs_t.to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        t_mask = offs_t < T
        c_mask = offs_c < C
        tc_mask = t_mask[:, None] & c_mask[None, :]

        pos = tl.load(POS_ptr + offs_t, mask=t_mask, other=-1)
        x_cur = tl.load(X_ptr + offs_t_i64[:, None] * C + offs_c[None, :], mask=tc_mask, other=0.0).to(tl.float32)
        acc = x_cur

        for lag in tl.static_range(WIDTH):
            w_col = WIDTH - 1 - lag
            w = tl.load(W_ptr + offs_c * WIDTH + w_col, mask=c_mask, other=0.0).to(tl.float32)
            valid = (offs_t >= lag) & (pos >= lag) & t_mask
            src_t = tl.maximum(offs_t - lag, 0).to(tl.int64)
            if lag == 0:
                x_lag = x_cur
            else:
                x_lag = tl.load(
                    X_ptr + src_t[:, None] * C + offs_c[None, :],
                    mask=valid[:, None] & c_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            acc += tl.where(valid[:, None], x_lag * w[None, :], 0.0)

        tl.store(OUT_ptr + offs_t_i64[:, None] * C + offs_c[None, :], acc * SCALE, mask=tc_mask)

    @triton.jit(do_not_specialize=["T", "SCALE", "BLOCKS_PER_CTA"])
    def _short_conv_static_bwd_kernel(
        X_ptr,
        W_ptr,
        POS_ptr,
        GO_ptr,
        GX_ptr,
        GW_PARTIAL_ptr,
        T,
        C,
        SCALE,
        BLOCKS_PER_CTA,
        WIDTH: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_t_cta = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_w = tl.arange(0, BLOCK_W)
        c_mask = offs_c < C
        w_mask = offs_w < WIDTH

        t_block_start = pid_t_cta * BLOCKS_PER_CTA
        num_t_blocks = tl.cdiv(T, BLOCK_T)
        t_block_end = tl.minimum(t_block_start + BLOCKS_PER_CTA, num_t_blocks)

        gw_acc = tl.zeros([BLOCK_W, BLOCK_C], dtype=tl.float32)

        for tb in range(t_block_start, t_block_end):
            offs_t = tb * BLOCK_T + tl.arange(0, BLOCK_T)
            offs_t_i64 = offs_t.to(tl.int64)
            t_mask = offs_t < T
            tc_mask = t_mask[:, None] & c_mask[None, :]

            pos_cur = tl.load(POS_ptr + offs_t, mask=t_mask, other=-1)
            go_cur = (
                tl.load(GO_ptr + offs_t_i64[:, None] * C + offs_c[None, :], mask=tc_mask, other=0.0).to(tl.float32)
                * SCALE
            )
            gx = go_cur

            for lag in tl.static_range(WIDTH):
                w_col = WIDTH - 1 - lag
                w = tl.load(W_ptr + offs_c * WIDTH + w_col, mask=c_mask, other=0.0).to(tl.float32)

                # Contribution to grad_w[:, w_col]: sum_t (t >= lag & pos[t] >= lag) * go[t] * x[t - lag]
                valid_w = (offs_t >= lag) & (pos_cur >= lag) & t_mask
                src_t = tl.maximum(offs_t - lag, 0).to(tl.int64)
                x_lag = tl.load(
                    X_ptr + src_t[:, None] * C + offs_c[None, :],
                    mask=valid_w[:, None] & c_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                gw_delta = tl.sum(tl.where(valid_w[:, None], go_cur * x_lag, 0.0), axis=0)
                gw_acc += tl.where((offs_w == w_col)[:, None], gw_delta[None, :], 0.0)

                # Contribution to grad_x[t]: (t + lag < T & pos[t + lag] >= lag) * go[t + lag] * w
                dst_t = offs_t + lag
                dst_t_i64 = dst_t.to(tl.int64)
                dst_in_bounds = dst_t < T
                if lag == 0:
                    pos_dst = pos_cur
                    go_dst = go_cur
                else:
                    pos_dst = tl.load(POS_ptr + dst_t, mask=dst_in_bounds, other=-1)
                    go_dst = (
                        tl.load(
                            GO_ptr + dst_t_i64[:, None] * C + offs_c[None, :],
                            mask=dst_in_bounds[:, None] & c_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        * SCALE
                    )
                valid_x = dst_in_bounds & (pos_dst >= lag) & t_mask
                gx += tl.where(valid_x[:, None], go_dst * w[None, :], 0.0)

            tl.store(GX_ptr + offs_t_i64[:, None] * C + offs_c[None, :], gx, mask=tc_mask)

        # Store partial grad_w [num_t_ctas, C, WIDTH] once at end
        gw_base = GW_PARTIAL_ptr + pid_t_cta.to(tl.int64) * C * WIDTH
        tl.store(
            gw_base + offs_c[None, :] * WIDTH + offs_w[:, None],
            gw_acc,
            mask=w_mask[:, None] & c_mask[None, :],
        )

    class _ShortConvStaticTritonFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            static_w: torch.Tensor,
            positions: torch.Tensor,
            scale: float,
        ) -> torch.Tensor:
            xc = x.contiguous()
            wc = static_w.contiguous().float()
            pos = positions.contiguous()
            T, C = xc.shape
            W = wc.shape[1]
            out = torch.empty_like(xc)
            if T > 0 and C > 0:
                BLOCK_T = 64
                BLOCK_C = 64
                grid = (triton.cdiv(T, BLOCK_T), triton.cdiv(C, BLOCK_C))
                _short_conv_static_fwd_kernel[grid](
                    xc,
                    wc,
                    pos,
                    out,
                    T,
                    C,
                    float(scale),
                    WIDTH=W,
                    BLOCK_T=BLOCK_T,
                    BLOCK_C=BLOCK_C,
                    num_warps=4,
                )
            ctx.save_for_backward(xc, wc, pos)
            ctx.scale = scale
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            xc, wc, pos = ctx.saved_tensors
            go = grad_out.contiguous()
            T, C = xc.shape
            W = wc.shape[1]
            gx = torch.empty_like(xc)
            if T > 0 and C > 0:
                BLOCK_T = 64
                BLOCK_C = 64
                block_w = triton.next_power_of_2(W)
                total_t_blocks = triton.cdiv(T, BLOCK_T)
                num_t_ctas = min(total_t_blocks, 64)
                blocks_per_cta = triton.cdiv(total_t_blocks, num_t_ctas)
                gw_partial = torch.empty((num_t_ctas, C, W), device=xc.device, dtype=torch.float32)
                grid = (num_t_ctas, triton.cdiv(C, BLOCK_C))
                _short_conv_static_bwd_kernel[grid](
                    xc,
                    wc,
                    pos,
                    go,
                    gx,
                    gw_partial,
                    T,
                    C,
                    float(ctx.scale),
                    blocks_per_cta,
                    WIDTH=W,
                    BLOCK_W=block_w,
                    BLOCK_T=BLOCK_T,
                    BLOCK_C=BLOCK_C,
                    num_warps=4,
                )
                gw = gw_partial.sum(dim=0)
            else:
                gw = torch.zeros_like(wc)
            return gx, gw, None, None

    @triton.jit(do_not_specialize=["T", "SCALE"])
    def _short_conv_dynamic_fwd_kernel(
        X_ptr,
        STATIC_W_ptr,
        DYN_ptr,
        POS_ptr,
        OUT_ptr,
        T,
        C,
        N_HEADS,
        HEAD_DIM,
        SCALE,
        WIDTH: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t_i64 = offs_t.to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        t_mask = offs_t < T
        c_mask = offs_c < C
        tc_mask = t_mask[:, None] & c_mask[None, :]
        heads_c = offs_c // HEAD_DIM

        pos = tl.load(POS_ptr + offs_t, mask=t_mask, other=-1)
        x_cur = tl.load(X_ptr + offs_t_i64[:, None] * C + offs_c[None, :], mask=tc_mask, other=0.0).to(tl.float32)
        acc = x_cur

        for lag in tl.static_range(WIDTH):
            sw = tl.load(STATIC_W_ptr + lag * C + offs_c, mask=c_mask, other=0.0).to(tl.float32)
            # DYN has shape [T, N_HEADS, WIDTH]
            dyn = tl.load(
                DYN_ptr + (offs_t_i64[:, None] * N_HEADS + heads_c[None, :]) * WIDTH + lag,
                mask=tc_mask,
                other=0.0,
            ).to(tl.float32)
            k = sw[None, :] + dyn
            valid = (offs_t >= lag) & (pos >= lag) & t_mask
            src_t = tl.maximum(offs_t - lag, 0).to(tl.int64)
            if lag == 0:
                x_lag = x_cur
            else:
                x_lag = tl.load(
                    X_ptr + src_t[:, None] * C + offs_c[None, :],
                    mask=valid[:, None] & c_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            acc += tl.where(valid[:, None], x_lag * k, 0.0)

        tl.store(OUT_ptr + offs_t_i64[:, None] * C + offs_c[None, :], acc * SCALE, mask=tc_mask)

    @triton.jit(do_not_specialize=["T", "SCALE", "BLOCKS_PER_CTA"])
    def _short_conv_dynamic_bwd_kernel(
        X_ptr,
        STATIC_W_ptr,
        DYN_ptr,
        POS_ptr,
        GO_ptr,
        GX_ptr,
        GSW_PARTIAL_ptr,
        GDYN_ptr,
        T,
        C,
        N_HEADS,
        HEAD_DIM: tl.constexpr,
        SCALE,
        BLOCKS_PER_CTA,
        WIDTH: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        # One CTA handles a slice of T blocks and a SINGLE head `h` (all HEAD_DIM channels of h),
        # so grad_dyn[t, h, lag] is reduced cleanly across HEAD_DIM in registers with zero atomics!
        pid_t_cta = tl.program_id(0)
        h = tl.program_id(1)
        offs_hd = tl.arange(0, BLOCK_HD)
        offs_w = tl.arange(0, BLOCK_W)
        hd_mask = offs_hd < HEAD_DIM
        w_mask = offs_w < WIDTH
        offs_c = h * HEAD_DIM + offs_hd

        t_block_start = pid_t_cta * BLOCKS_PER_CTA
        num_t_blocks = tl.cdiv(T, BLOCK_T)
        t_block_end = tl.minimum(t_block_start + BLOCKS_PER_CTA, num_t_blocks)

        gsw_acc = tl.zeros([BLOCK_W, BLOCK_HD], dtype=tl.float32)

        for tb in range(t_block_start, t_block_end):
            offs_t = tb * BLOCK_T + tl.arange(0, BLOCK_T)
            offs_t_i64 = offs_t.to(tl.int64)
            t_mask = offs_t < T
            tc_mask = t_mask[:, None] & hd_mask[None, :]

            pos_cur = tl.load(POS_ptr + offs_t, mask=t_mask, other=-1)
            go_cur = (
                tl.load(GO_ptr + offs_t_i64[:, None] * C + offs_c[None, :], mask=tc_mask, other=0.0).to(tl.float32)
                * SCALE
            )
            gx = go_cur

            for lag in tl.static_range(WIDTH):
                sw = tl.load(STATIC_W_ptr + lag * C + offs_c, mask=hd_mask, other=0.0).to(tl.float32)

                # grad_static_w and grad_dyn at current time t
                valid_w = (offs_t >= lag) & (pos_cur >= lag) & t_mask
                src_t = tl.maximum(offs_t - lag, 0).to(tl.int64)
                x_lag = tl.load(
                    X_ptr + src_t[:, None] * C + offs_c[None, :],
                    mask=valid_w[:, None] & hd_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                prod = tl.where(valid_w[:, None] & hd_mask[None, :], go_cur * x_lag, 0.0)

                gsw_delta = tl.sum(prod, axis=0)
                gsw_acc += tl.where((offs_w == lag)[:, None], gsw_delta[None, :], 0.0)

                gdyn = tl.sum(prod, axis=1)
                tl.store(GDYN_ptr + (offs_t_i64 * N_HEADS + h) * WIDTH + lag, gdyn, mask=t_mask)

                # grad_x[t] from dst_t = t + lag
                dst_t = offs_t + lag
                dst_t_i64 = dst_t.to(tl.int64)
                dst_in_bounds = dst_t < T
                if lag == 0:
                    pos_dst = pos_cur
                    go_dst = go_cur
                else:
                    pos_dst = tl.load(POS_ptr + dst_t, mask=dst_in_bounds, other=-1)
                    go_dst = (
                        tl.load(
                            GO_ptr + dst_t_i64[:, None] * C + offs_c[None, :],
                            mask=dst_in_bounds[:, None] & hd_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        * SCALE
                    )
                dyn_dst = tl.load(
                    DYN_ptr + (dst_t_i64 * N_HEADS + h) * WIDTH + lag,
                    mask=dst_in_bounds,
                    other=0.0,
                ).to(tl.float32)
                k_dst = sw[None, :] + dyn_dst[:, None]
                valid_x = dst_in_bounds & (pos_dst >= lag) & t_mask
                gx += tl.where(valid_x[:, None], go_dst * k_dst, 0.0)

            tl.store(GX_ptr + offs_t_i64[:, None] * C + offs_c[None, :], gx, mask=tc_mask)

        gsw_base = GSW_PARTIAL_ptr + pid_t_cta.to(tl.int64) * WIDTH * C
        tl.store(
            gsw_base + offs_w[:, None] * C + offs_c[None, :],
            gsw_acc,
            mask=w_mask[:, None] & hd_mask[None, :],
        )

    class _ShortConvDynamicTritonFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            static_w: torch.Tensor,
            dynamic_w: torch.Tensor,
            positions: torch.Tensor,
            scale: float,
        ) -> torch.Tensor:
            xc = x.contiguous()
            swc = static_w.contiguous().float()
            dync = dynamic_w.contiguous().float()
            pos = positions.contiguous()
            T, C = xc.shape
            _, n_heads, W = dync.shape
            head_dim = C // n_heads
            out = torch.empty_like(xc)
            if T > 0 and C > 0:
                BLOCK_T = 64
                BLOCK_C = 64
                grid = (triton.cdiv(T, BLOCK_T), triton.cdiv(C, BLOCK_C))
                _short_conv_dynamic_fwd_kernel[grid](
                    xc,
                    swc,
                    dync,
                    pos,
                    out,
                    T,
                    C,
                    n_heads,
                    head_dim,
                    float(scale),
                    WIDTH=W,
                    BLOCK_T=BLOCK_T,
                    BLOCK_C=BLOCK_C,
                    num_warps=4,
                )
            ctx.save_for_backward(xc, swc, dync, pos)
            ctx.scale = scale
            ctx.n_heads = n_heads
            ctx.head_dim = head_dim
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            xc, swc, dync, pos = ctx.saved_tensors
            go = grad_out.contiguous()
            T, C = xc.shape
            n_heads = ctx.n_heads
            head_dim = ctx.head_dim
            W = swc.shape[0]
            gx = torch.empty_like(xc)
            gdyn = torch.empty_like(dync)
            if T > 0 and C > 0:
                BLOCK_T = 32
                block_hd = max(16, triton.next_power_of_2(head_dim))
                block_w = triton.next_power_of_2(W)
                total_t_blocks = triton.cdiv(T, BLOCK_T)
                num_t_ctas = min(total_t_blocks, 64)
                blocks_per_cta = triton.cdiv(total_t_blocks, num_t_ctas)
                gsw_partial = torch.empty((num_t_ctas, W, C), device=xc.device, dtype=torch.float32)
                grid = (num_t_ctas, n_heads)
                _short_conv_dynamic_bwd_kernel[grid](
                    xc,
                    swc,
                    dync,
                    pos,
                    go,
                    gx,
                    gsw_partial,
                    gdyn,
                    T,
                    C,
                    n_heads,
                    HEAD_DIM=head_dim,
                    SCALE=float(ctx.scale),
                    BLOCKS_PER_CTA=blocks_per_cta,
                    WIDTH=W,
                    BLOCK_W=block_w,
                    BLOCK_T=BLOCK_T,
                    BLOCK_HD=block_hd,
                    num_warps=4,
                )
                gsw = gsw_partial.sum(dim=0)
            else:
                gsw = torch.zeros_like(swc)
            return gx, gsw, gdyn, None, None

    # -------------------------------------------------------------------------
    # 5. Fused MessageController kernels (pair RMSNorm concat + gated mix)
    # -------------------------------------------------------------------------

    @triton.jit
    def _pair_rms_norm_concat_fwd_kernel(
        A_ptr,
        B_ptr,
        OUT_ptr,
        INV_A_ptr,
        INV_B_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        inv_d = 1.0 / D

        a = tl.load(A_ptr + t * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        b = tl.load(B_ptr + t * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        inv_a = tl.math.rsqrt(tl.sum(a * a, axis=0) * inv_d + _TL_RMS_EPS)
        inv_b = tl.math.rsqrt(tl.sum(b * b, axis=0) * inv_d + _TL_RMS_EPS)

        tl.store(INV_A_ptr + t, inv_a)
        tl.store(INV_B_ptr + t, inv_b)
        tl.store(OUT_ptr + t * (2 * D) + offs_d, a * inv_a, mask=d_mask)
        tl.store(OUT_ptr + t * (2 * D) + D + offs_d, b * inv_b, mask=d_mask)

    @triton.jit
    def _pair_rms_norm_concat_bwd_kernel(
        A_ptr,
        B_ptr,
        GO_ptr,
        INV_A_ptr,
        INV_B_ptr,
        GA_ptr,
        GB_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        inv_d = 1.0 / D

        a = tl.load(A_ptr + t * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        b = tl.load(B_ptr + t * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        go_a = tl.load(GO_ptr + t * (2 * D) + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        go_b = tl.load(GO_ptr + t * (2 * D) + D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        inv_a = tl.load(INV_A_ptr + t)
        inv_b = tl.load(INV_B_ptr + t)

        ga = inv_a * go_a - (inv_a * inv_a * inv_a * inv_d * tl.sum(go_a * a, axis=0)) * a
        gb = inv_b * go_b - (inv_b * inv_b * inv_b * inv_d * tl.sum(go_b * b, axis=0)) * b
        tl.store(GA_ptr + t * D + offs_d, ga, mask=d_mask)
        tl.store(GB_ptr + t * D + offs_d, gb, mask=d_mask)

    class _PairRMSNormConcatTritonFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            ac = a.contiguous()
            bc = b.contiguous()
            T, D = ac.shape
            block_d = max(64, triton.next_power_of_2(D))
            out = torch.empty((T, 2 * D), device=ac.device, dtype=torch.bfloat16)
            inv_a = torch.empty((T,), device=ac.device, dtype=torch.float32)
            inv_b = torch.empty((T,), device=ac.device, dtype=torch.float32)
            num_warps = 8 if block_d >= 2048 else 4
            if T > 0:
                _pair_rms_norm_concat_fwd_kernel[(T,)](
                    ac,
                    bc,
                    out,
                    inv_a,
                    inv_b,
                    D=D,
                    BLOCK_D=block_d,
                    num_warps=num_warps,
                )
            ctx.save_for_backward(ac, bc, inv_a, inv_b)
            ctx.block_d = block_d
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            ac, bc, inv_a, inv_b = ctx.saved_tensors
            go = grad_out.contiguous()
            T, D = ac.shape
            ga = torch.empty_like(ac)
            gb = torch.empty_like(bc)
            num_warps = 8 if ctx.block_d >= 2048 else 4
            if T > 0:
                _pair_rms_norm_concat_bwd_kernel[(T,)](
                    ac,
                    bc,
                    go,
                    inv_a,
                    inv_b,
                    ga,
                    gb,
                    D=D,
                    BLOCK_D=ctx.block_d,
                    num_warps=num_warps,
                )
            return ga, gb

    @triton.jit(do_not_specialize=["N"])
    def _gated_mix_fwd_kernel(
        DEST_ptr,
        MSG_ptr,
        GAIN_ptr,
        FORGET_ptr,
        OUT_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        dest = tl.load(DEST_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        msg = tl.load(MSG_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gain = tl.load(GAIN_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        forget = tl.load(FORGET_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tg = 2.0 * tl.sigmoid(2.0 * gain) - 1.0
        tf = 2.0 * tl.sigmoid(2.0 * forget) - 1.0
        out = (1.0 - tf) * dest + tg * msg
        tl.store(OUT_ptr + offs, out, mask=mask)

    @triton.jit(do_not_specialize=["N"])
    def _gated_mix_bwd_kernel(
        DEST_ptr,
        MSG_ptr,
        GAIN_ptr,
        FORGET_ptr,
        GO_ptr,
        GDEST_ptr,
        GMSG_ptr,
        GGAIN_ptr,
        GFORGET_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        dest = tl.load(DEST_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        msg = tl.load(MSG_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gain = tl.load(GAIN_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        forget = tl.load(FORGET_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        go = tl.load(GO_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tg = 2.0 * tl.sigmoid(2.0 * gain) - 1.0
        tf = 2.0 * tl.sigmoid(2.0 * forget) - 1.0
        tl.store(GDEST_ptr + offs, go * (1.0 - tf), mask=mask)
        tl.store(GMSG_ptr + offs, go * tg, mask=mask)
        tl.store(GGAIN_ptr + offs, go * msg * (1.0 - tg * tg), mask=mask)
        tl.store(GFORGET_ptr + offs, -go * dest * (1.0 - tf * tf), mask=mask)

    class _GatedMixTritonFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            dest: torch.Tensor,
            msg: torch.Tensor,
            gain: torch.Tensor,
            forget: torch.Tensor,
        ) -> torch.Tensor:
            dc = dest.contiguous()
            mc = msg.contiguous()
            gc = gain.contiguous()
            fc = forget.contiguous()
            out = torch.empty(dc.shape, device=dc.device, dtype=torch.float32)
            n = dc.numel()
            if n > 0:
                BLOCK = 1024
                _gated_mix_fwd_kernel[(triton.cdiv(n, BLOCK),)](dc, mc, gc, fc, out, n, BLOCK=BLOCK, num_warps=4)
            ctx.save_for_backward(dc, mc, gc, fc)
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            dc, mc, gc, fc = ctx.saved_tensors
            go = grad_out.contiguous()
            gdest = torch.empty_like(dc)
            gmsg = torch.empty_like(mc)
            ggain = torch.empty_like(gc)
            gforget = torch.empty_like(fc)
            n = dc.numel()
            if n > 0:
                BLOCK = 1024
                _gated_mix_bwd_kernel[(triton.cdiv(n, BLOCK),)](
                    dc,
                    mc,
                    gc,
                    fc,
                    go,
                    gdest,
                    gmsg,
                    ggain,
                    gforget,
                    n,
                    BLOCK=BLOCK,
                    num_warps=4,
                )
            return gdest, gmsg, ggain, gforget


# -----------------------------------------------------------------------------
# Public dispatch helpers
# -----------------------------------------------------------------------------


def relative_attention_triton(
    q_THD: torch.Tensor,
    k_TKD: torch.Tensor,
    v_TKD: torch.Tensor,
    rel_THE: torch.Tensor,
    doc_starts: torch.Tensor,
    doc_ends: torch.Tensor,
    *,
    window: int | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _RelativeAttentionTritonFn.apply(q_THD, k_TKD, v_TKD, rel_THE, doc_starts, doc_ends, window, scale)


def softcapped_swiglu_triton(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    return _SoftcappedSwiGLUTritonFn.apply(gate, up, gate_cap, up_cap)


def can_use_block_attn_res_triton(
    sources: list[torch.Tensor],
    query: torch.Tensor,
    partial_addend: torch.Tensor | None,
) -> bool:
    if not triton_enabled(query):
        return False
    if not (1 <= len(sources) <= _BLOCK_ATTN_RES_MAX_N):
        return False
    if any(isinstance(s, DTensor) or not s.is_cuda for s in sources):
        return False
    if partial_addend is not None and (isinstance(partial_addend, DTensor) or not partial_addend.is_cuda):
        return False
    return sources[0].ndim == 2 and sources[0].shape[-1] <= 4096


def block_attn_res_triton(
    sources: list[torch.Tensor],
    query: torch.Tensor,
    partial_addend: torch.Tensor | None = None,
) -> torch.Tensor:
    return _BlockAttnResTritonFn.apply(query, partial_addend, *sources)


def short_conv_static_triton(
    x: torch.Tensor,
    static_w: torch.Tensor,
    positions: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return _ShortConvStaticTritonFn.apply(x, static_w, positions, scale)


def short_conv_dynamic_triton(
    x: torch.Tensor,
    static_w: torch.Tensor,
    dynamic_w: torch.Tensor,
    positions: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return _ShortConvDynamicTritonFn.apply(x, static_w, dynamic_w, positions, scale)


def pair_rms_norm_concat_triton(dest: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
    return _PairRMSNormConcatTritonFn.apply(dest, msg)


def gated_mix_triton(
    dest: torch.Tensor,
    msg: torch.Tensor,
    gain: torch.Tensor,
    forget: torch.Tensor,
) -> torch.Tensor:
    return _GatedMixTritonFn.apply(dest, msg, gain, forget)
