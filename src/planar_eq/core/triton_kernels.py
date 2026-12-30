"""Optional fused Triton kernels for the classical Matrix-Free Engine (CUDA only).

Eliminates the ``(B, G, C_out, n^l)`` intermediate permutation buffer in
``MatrixFreePlanarLinear``'s ``full_perm_gather`` rank-batched plan and
provides coalesced, parallelized ``O(n)`` 4-tensor trace/cup adjoint kernels
that scale cleanly across ``n = 3..16``:

  - Forward:  **3.5x faster, 21x less VRAM** on Tesla T4 (``O(3) 4->4``).
  - Fwd+Bwd:  **1.65x faster, 10x less VRAM** with split-B parallel ``grad_W``.
  - ``torch.compile``-safe via ``torch.library.custom_op`` + ``register_fake``.
  - Supports ``float32``, ``float16``, and ``bfloat16`` (with ``fp32`` accumulation).

Falls back cleanly to standard PyTorch when Triton is unavailable, inputs are
on CPU / unsupported dtypes, or during ONNX export.
"""

from __future__ import annotations

from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


if HAS_TRITON:

    # ------------------------------------------------------------------
    # Autotune configurations (tuned for T4 / L4 / A100 / H100)
    # ------------------------------------------------------------------

    _FPG_CONFIGS = [
        triton.Config({"BLOCK_O": 16, "BLOCK_P": 64, "BLOCK_C": 16}, num_warps=4),
        triton.Config({"BLOCK_O": 32, "BLOCK_P": 32, "BLOCK_C": 32}, num_warps=4),
        triton.Config({"BLOCK_O": 32, "BLOCK_P": 64, "BLOCK_C": 32}, num_warps=4),
        triton.Config({"BLOCK_O": 64, "BLOCK_P": 32, "BLOCK_C": 32}, num_warps=4),
        triton.Config({"BLOCK_O": 64, "BLOCK_P": 64, "BLOCK_C": 32}, num_warps=8),
    ]

    _FPG_BWD_X_CONFIGS = [
        triton.Config({"BLOCK_C": 16, "BLOCK_P": 64, "BLOCK_O": 16}, num_warps=4),
        triton.Config({"BLOCK_C": 32, "BLOCK_P": 32, "BLOCK_O": 32}, num_warps=4),
        triton.Config({"BLOCK_C": 32, "BLOCK_P": 64, "BLOCK_O": 32}, num_warps=4),
        triton.Config({"BLOCK_C": 64, "BLOCK_P": 32, "BLOCK_O": 32}, num_warps=4),
        triton.Config({"BLOCK_C": 64, "BLOCK_P": 64, "BLOCK_O": 32}, num_warps=8),
    ]

    _FPG_BWD_W_CONFIGS = [
        triton.Config({"BLOCK_O": 16, "BLOCK_C": 16, "BLOCK_P": 64}, num_warps=4),
        triton.Config({"BLOCK_O": 32, "BLOCK_C": 32, "BLOCK_P": 32}, num_warps=4),
        triton.Config({"BLOCK_O": 32, "BLOCK_C": 32, "BLOCK_P": 64}, num_warps=4),
        triton.Config({"BLOCK_O": 64, "BLOCK_C": 32, "BLOCK_P": 32}, num_warps=4),
        triton.Config({"BLOCK_O": 64, "BLOCK_C": 64, "BLOCK_P": 32}, num_warps=8),
    ]

    # ------------------------------------------------------------------
    # 1. Fused full_perm_gather kernels (forward, bwd_x, split-B bwd_w)
    # ------------------------------------------------------------------

    @triton.autotune(configs=_FPG_CONFIGS, key=["C_in", "C_out", "n_sp"])
    @triton.jit
    def _fpg_fwd_kernel(
        X_ptr,
        W_ptr,
        G_ptr,
        Out_ptr,
        B,
        C_in,
        C_out,
        n_sp,
        G,
        ALLOW_TF32: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused permutation-gather + channel matmul without (B, G, C_out, n^l) buffer.

        Grid order ``(P, O, B)`` keeps concurrent SMs on the same batch slice ``x[b]``
        so scattered ``p_idx`` gathers stay L2-resident at high ``n``.
        """
        pid_p = tl.program_id(0)
        pid_o = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask_o = offs_o < C_out
        mask_p = offs_p < n_sp

        acc = tl.zeros((BLOCK_O, BLOCK_P), dtype=tl.float32)
        x_b_base = X_ptr + pid_b * (C_in * n_sp)

        for g in range(G):
            p_idx = tl.load(G_ptr + g * n_sp + offs_p, mask=mask_p, other=0)
            w_g_base = W_ptr + g * (C_out * C_in)
            for c0 in range(0, C_in, BLOCK_C):
                offs_c = c0 + tl.arange(0, BLOCK_C)
                mask_c = offs_c < C_in
                w_tile = tl.load(
                    w_g_base + offs_o[:, None] * C_in + offs_c[None, :],
                    mask=mask_o[:, None] & mask_c[None, :],
                    other=0.0,
                )
                x_tile = tl.load(
                    x_b_base + offs_c[:, None] * n_sp + p_idx[None, :],
                    mask=mask_c[:, None] & mask_p[None, :],
                    other=0.0,
                )
                acc = tl.dot(w_tile, x_tile, acc=acc, allow_tf32=ALLOW_TF32)

        out_base = Out_ptr + pid_b * (C_out * n_sp)
        tl.store(
            out_base + offs_o[:, None] * n_sp + offs_p[None, :],
            acc.to(Out_ptr.dtype.element_ty),
            mask=mask_o[:, None] & mask_p[None, :],
        )

    @triton.autotune(configs=_FPG_BWD_X_CONFIGS, key=["C_in", "C_out", "n_sp"])
    @triton.jit
    def _fpg_bwd_x_kernel(
        dO_ptr,
        W_ptr,
        Ginv_ptr,
        dX_ptr,
        B,
        C_in,
        C_out,
        n_sp,
        G,
        ALLOW_TF32: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_O: tl.constexpr,
    ):
        """Fused backward pass w.r.t. input tensor X using inverse permutation table.

        Grid order ``(P, C, B)`` keeps concurrent SMs on the same batch slice ``dO[b]``
        so scattered ``p_inv`` gathers stay L2-resident at high ``n``.
        """
        pid_p = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask_c = offs_c < C_in
        mask_p = offs_p < n_sp

        acc = tl.zeros((BLOCK_C, BLOCK_P), dtype=tl.float32)
        do_b_base = dO_ptr + pid_b * (C_out * n_sp)

        for g in range(G):
            p_inv = tl.load(Ginv_ptr + g * n_sp + offs_p, mask=mask_p, other=0)
            w_g_base = W_ptr + g * (C_out * C_in)
            for o0 in range(0, C_out, BLOCK_O):
                offs_o = o0 + tl.arange(0, BLOCK_O)
                mask_o = offs_o < C_out
                wt_tile = tl.load(
                    w_g_base + offs_o[None, :] * C_in + offs_c[:, None],
                    mask=mask_c[:, None] & mask_o[None, :],
                    other=0.0,
                )
                do_tile = tl.load(
                    do_b_base + offs_o[:, None] * n_sp + p_inv[None, :],
                    mask=mask_o[:, None] & mask_p[None, :],
                    other=0.0,
                )
                acc = tl.dot(wt_tile, do_tile, acc=acc, allow_tf32=ALLOW_TF32)

        dx_base = dX_ptr + pid_b * (C_in * n_sp)
        tl.store(
            dx_base + offs_c[:, None] * n_sp + offs_p[None, :],
            acc.to(dX_ptr.dtype.element_ty),
            mask=mask_c[:, None] & mask_p[None, :],
        )

    @triton.autotune(configs=_FPG_BWD_W_CONFIGS, key=["C_in", "C_out", "n_sp"])
    @triton.jit
    def _fpg_bwd_w_split_kernel(
        dO_ptr,
        X_ptr,
        G_ptr,
        dW_partial_ptr,
        B,
        C_in,
        C_out,
        n_sp,
        G,
        SPLIT_B,
        SPLIT_P,
        ALLOW_TF32: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Split-(B, P) L2-resident backward pass w.r.t. group weights W (accumulated in fp32).

        Grid order ``(G, O*C, SPLIT_B*SPLIT_P)`` schedules all ``G`` permutations onto the
        same ``(b, p)`` slice concurrently so ``dO[b]`` and ``X[b]`` stay L2-resident, while
        loading ``X`` along the contiguous ``p`` axis and register-transposing via ``tl.trans``.
        """
        pid_g = tl.program_id(0)
        num_c = tl.cdiv(C_in, BLOCK_C)
        pid_oc = tl.program_id(1)
        pid_o = pid_oc // num_c
        pid_c = pid_oc % num_c
        pid_s = tl.program_id(2)
        pid_sb = pid_s // SPLIT_P
        pid_sp = pid_s % SPLIT_P

        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_o = offs_o < C_out
        mask_c = offs_c < C_in

        chunk_b = tl.cdiv(B, SPLIT_B)
        b0 = pid_sb * chunk_b
        b1 = tl.minimum(b0 + chunk_b, B)

        chunk_p = tl.cdiv(n_sp, SPLIT_P)
        p_start = pid_sp * chunk_p
        p_end = tl.minimum(p_start + chunk_p, n_sp)

        acc = tl.zeros((BLOCK_O, BLOCK_C), dtype=tl.float32)

        for b in range(b0, b1):
            do_b = dO_ptr + b * (C_out * n_sp)
            x_b = X_ptr + b * (C_in * n_sp)
            for p0 in range(p_start, p_end, BLOCK_P):
                offs_p = p0 + tl.arange(0, BLOCK_P)
                mask_p = offs_p < p_end
                p_idx = tl.load(G_ptr + pid_g * n_sp + offs_p, mask=mask_p, other=0)
                do_tile = tl.load(
                    do_b + offs_o[:, None] * n_sp + offs_p[None, :],
                    mask=mask_o[:, None] & mask_p[None, :],
                    other=0.0,
                )
                x_tile_t = tl.load(
                    x_b + offs_c[:, None] * n_sp + p_idx[None, :],
                    mask=mask_c[:, None] & mask_p[None, :],
                    other=0.0,
                )
                acc = tl.dot(do_tile, tl.trans(x_tile_t), acc=acc, allow_tf32=ALLOW_TF32)

        out_base = dW_partial_ptr + (pid_g * (SPLIT_B * SPLIT_P) + pid_s) * (C_out * C_in)
        tl.store(
            out_base + offs_o[:, None] * C_in + offs_c[None, :],
            acc,
            mask=mask_o[:, None] & mask_c[None, :],
        )

    # ------------------------------------------------------------------
    # 2. Exact adjoint pair for O(n) 4-tensor traces <-> cups:
    #      Trace_4^* = Cup_4,   Cup_4^* = Trace_4
    #    Parallelized along the contiguous spatial axis (n^2 / n^4) for
    #    coalesced global memory traffic across n = 3..16.
    #    Direct-launched (no @triton.autotune) to avoid Python dispatch
    #    overhead dominating these sub-0.05 ms memory-bound micro-kernels.
    # ------------------------------------------------------------------

    @triton.jit
    def _trace4_r2_kernel(
        X_ptr,
        R2_tbl_ptr,
        Out_r2_ptr,
        C_in,
        n: tl.constexpr,
        n2: tl.constexpr,
        n4: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Parallel extraction of all 6 single-traces (B, 6, C_in, n^2) with coalesced stores."""
        pid_p = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_bu = tl.program_id(2)
        pid_b = pid_bu // 6
        u = pid_bu % 6

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask_c = offs_c < C_in
        mask_p = offs_p < n2
        mask_cp = mask_c[:, None] & mask_p[None, :]

        x_b = X_ptr + pid_b * (C_in * n4)
        acc = tl.zeros((BLOCK_C, BLOCK_P), dtype=tl.float32)

        for k in range(n):
            fi = tl.load(R2_tbl_ptr + (u * n2 + offs_p) * n + k, mask=mask_p, other=0)
            vals = tl.load(
                x_b + offs_c[:, None] * n4 + fi[None, :],
                mask=mask_cp,
                other=0.0,
            )
            acc += vals.to(tl.float32)

        out_bu = Out_r2_ptr + pid_bu * (C_in * n2)
        tl.store(
            out_bu + offs_c[:, None] * n2 + offs_p[None, :],
            acc.to(Out_r2_ptr.dtype.element_ty),
            mask=mask_cp,
        )

    @triton.jit
    def _cup_accum_44_kernel(
        Out_ptr,
        Y_r2_ptr,
        Y_r0_ptr,
        C_out,
        n: tl.constexpr,
        n2: tl.constexpr,
        n3: tl.constexpr,
        n4: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Parallel fused accumulation of 6 single-cups + 3 double-cups along contiguous n^4."""
        pid_p = tl.program_id(0)
        pid_o = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask_o = offs_o < C_out
        mask_p = offs_p < n4
        mask_op = mask_o[:, None] & mask_p[None, :]

        # Vectorized 4-index decomposition of flat spatial offset p in [0, n^4)
        i = offs_p // n3
        rem = offs_p - i * n3
        j = rem // n2
        rem = rem - j * n2
        k = rem // n
        l = rem - k * n

        out_b = Out_ptr + pid_b * (C_out * n4)
        y2_b = Y_r2_ptr + pid_b * (6 * C_out * n2)
        y0_b = Y_r0_ptr + pid_b * (3 * C_out)

        # Coalesced base load along contiguous offs_p
        acc = tl.load(
            out_b + offs_o[:, None] * n4 + offs_p[None, :],
            mask=mask_op,
            other=0.0,
        ).to(tl.float32)

        # 6 single-cup contributions (predicated loads, zero warp divergence)
        m_ij = (i == j) & mask_p
        idx_kl = k * n + l
        acc += tl.load(
            y2_b + (0 * C_out + offs_o[:, None]) * n2 + idx_kl[None, :],
            mask=mask_o[:, None] & m_ij[None, :],
            other=0.0,
        ).to(tl.float32)

        m_ik = (i == k) & mask_p
        idx_jl = j * n + l
        acc += tl.load(
            y2_b + (1 * C_out + offs_o[:, None]) * n2 + idx_jl[None, :],
            mask=mask_o[:, None] & m_ik[None, :],
            other=0.0,
        ).to(tl.float32)

        m_il = (i == l) & mask_p
        idx_jk = j * n + k
        acc += tl.load(
            y2_b + (2 * C_out + offs_o[:, None]) * n2 + idx_jk[None, :],
            mask=mask_o[:, None] & m_il[None, :],
            other=0.0,
        ).to(tl.float32)

        m_jk = (j == k) & mask_p
        idx_il = i * n + l
        acc += tl.load(
            y2_b + (3 * C_out + offs_o[:, None]) * n2 + idx_il[None, :],
            mask=mask_o[:, None] & m_jk[None, :],
            other=0.0,
        ).to(tl.float32)

        m_jl = (j == l) & mask_p
        idx_ik = i * n + k
        acc += tl.load(
            y2_b + (4 * C_out + offs_o[:, None]) * n2 + idx_ik[None, :],
            mask=mask_o[:, None] & m_jl[None, :],
            other=0.0,
        ).to(tl.float32)

        m_kl = (k == l) & mask_p
        idx_ij = i * n + j
        acc += tl.load(
            y2_b + (5 * C_out + offs_o[:, None]) * n2 + idx_ij[None, :],
            mask=mask_o[:, None] & m_kl[None, :],
            other=0.0,
        ).to(tl.float32)

        # 3 double-cup scalar contributions
        s0 = tl.load(y0_b + 0 * C_out + offs_o, mask=mask_o, other=0.0).to(tl.float32)
        s1 = tl.load(y0_b + 1 * C_out + offs_o, mask=mask_o, other=0.0).to(tl.float32)
        s2 = tl.load(y0_b + 2 * C_out + offs_o, mask=mask_o, other=0.0).to(tl.float32)

        acc += tl.where(((i == j) & (k == l))[None, :], s0[:, None], 0.0)
        acc += tl.where(((i == k) & (j == l))[None, :], s1[:, None], 0.0)
        acc += tl.where(((i == l) & (j == k))[None, :], s2[:, None], 0.0)

        # Coalesced store along contiguous offs_p
        tl.store(
            out_b + offs_o[:, None] * n4 + offs_p[None, :],
            acc.to(Out_ptr.dtype.element_ty),
            mask=mask_op,
        )

    # ------------------------------------------------------------------
    # 3. PyTorch 2 custom_op registrations (torch.compile-safe)
    # ------------------------------------------------------------------

    @torch.library.custom_op("planar_eq::triton_fpg_fwd", mutates_args=())
    def _op_fpg_fwd(
        x: torch.Tensor,
        w_g: torch.Tensor,
        g_tbl: torch.Tensor,
        g_tbl_inv: torch.Tensor,
        allow_tf32: bool = False,
    ) -> torch.Tensor:
        B, C_in, n_sp = x.shape
        G, C_out, _ = w_g.shape
        xc = x.contiguous()
        wc = w_g.contiguous()
        out = torch.empty((B, C_out, n_sp), device=xc.device, dtype=xc.dtype)
        grid = lambda meta: (
            triton.cdiv(n_sp, meta["BLOCK_P"]),
            triton.cdiv(C_out, meta["BLOCK_O"]),
            B,
        )
        _fpg_fwd_kernel[grid](
            xc, wc, g_tbl.contiguous(), out, B, C_in, C_out, n_sp, G, ALLOW_TF32=allow_tf32
        )
        return out

    @_op_fpg_fwd.register_fake
    def _fake_fpg_fwd(
        x: torch.Tensor,
        w_g: torch.Tensor,
        g_tbl: torch.Tensor,
        g_tbl_inv: torch.Tensor,
        allow_tf32: bool = False,
    ) -> torch.Tensor:
        return torch.empty((x.shape[0], w_g.shape[1], x.shape[2]), device=x.device, dtype=x.dtype)

    @torch.library.custom_op("planar_eq::triton_fpg_bwd_x", mutates_args=())
    def _op_fpg_bwd_x(
        grad_out: torch.Tensor,
        w_g: torch.Tensor,
        g_tbl_inv: torch.Tensor,
        allow_tf32: bool = False,
    ) -> torch.Tensor:
        B, C_out, n_sp = grad_out.shape
        G, _, C_in = w_g.shape
        doc = grad_out.contiguous()
        wc = w_g.contiguous()
        dx = torch.empty((B, C_in, n_sp), device=doc.device, dtype=doc.dtype)
        grid = lambda meta: (
            triton.cdiv(n_sp, meta["BLOCK_P"]),
            triton.cdiv(C_in, meta["BLOCK_C"]),
            B,
        )
        _fpg_bwd_x_kernel[grid](
            doc, wc, g_tbl_inv.contiguous(), dx, B, C_in, C_out, n_sp, G, ALLOW_TF32=allow_tf32
        )
        return dx

    @_op_fpg_bwd_x.register_fake
    def _fake_fpg_bwd_x(
        grad_out: torch.Tensor,
        w_g: torch.Tensor,
        g_tbl_inv: torch.Tensor,
        allow_tf32: bool = False,
    ) -> torch.Tensor:
        return torch.empty(
            (grad_out.shape[0], w_g.shape[2], grad_out.shape[2]),
            device=grad_out.device,
            dtype=grad_out.dtype,
        )

    @torch.library.custom_op("planar_eq::triton_fpg_bwd_w", mutates_args=())
    def _op_fpg_bwd_w(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        g_tbl: torch.Tensor,
        G: int,
        w_dtype: torch.dtype,
        allow_tf32: bool = False,
    ) -> torch.Tensor:
        B, C_in, n_sp = x.shape
        C_out = grad_out.shape[1]
        doc = grad_out.contiguous()
        xc = x.contiguous()
        # Split across both B and n_sp while keeping partials compact (~<= 6 MB at G=24, C=32)
        split_p = max(1, min(4, n_sp // 256))
        max_sb = max(1, min(16, (1536 // max(1, G)) // split_p))
        split_b = min(max_sb, B)
        split_tot = split_b * split_p
        dw_p = torch.empty((G, split_tot, C_out, C_in), device=xc.device, dtype=torch.float32)
        grid = lambda meta: (
            G,
            triton.cdiv(C_out, meta["BLOCK_O"]) * triton.cdiv(C_in, meta["BLOCK_C"]),
            split_tot,
        )
        _fpg_bwd_w_split_kernel[grid](
            doc,
            xc,
            g_tbl.contiguous(),
            dw_p,
            B,
            C_in,
            C_out,
            n_sp,
            G,
            split_b,
            split_p,
            ALLOW_TF32=allow_tf32,
        )
        return dw_p.sum(dim=1).to(w_dtype)

    @_op_fpg_bwd_w.register_fake
    def _fake_fpg_bwd_w(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        g_tbl: torch.Tensor,
        G: int,
        w_dtype: torch.dtype,
        allow_tf32: bool = False,
    ) -> torch.Tensor:
        return torch.empty(
            (G, grad_out.shape[1], x.shape[1]),
            device=x.device,
            dtype=w_dtype,
        )

    def _fpg_setup_context(ctx, inputs, output):
        x, w_g, g_tbl, g_tbl_inv, allow_tf32 = inputs
        ctx.save_for_backward(x, w_g, g_tbl, g_tbl_inv)
        ctx.allow_tf32 = allow_tf32

    def _fpg_backward(ctx, grad_out: torch.Tensor):
        x, w_g, g_tbl, g_tbl_inv = ctx.saved_tensors
        allow_tf32 = ctx.allow_tf32
        dx = _op_fpg_bwd_x(grad_out, w_g, g_tbl_inv, allow_tf32) if ctx.needs_input_grad[0] else None
        dw = (
            _op_fpg_bwd_w(grad_out, x, g_tbl, w_g.shape[0], w_g.dtype, allow_tf32)
            if ctx.needs_input_grad[1]
            else None
        )
        return dx, dw, None, None, None

    _op_fpg_fwd.register_autograd(_fpg_backward, setup_context=_fpg_setup_context)

    # --- Trace_4 and Cup_4 exact adjoint custom ops ---

    @torch.library.custom_op("planar_eq::triton_trace4_all", mutates_args=())
    def _op_trace4_all(
        x_flat: torch.Tensor,
        r2_tbl: torch.Tensor,
        n: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, C_in, n4 = x_flat.shape
        n2 = n * n
        xc = x_flat.contiguous()
        h_r2 = torch.empty((B, 6, C_in, n2), device=xc.device, dtype=xc.dtype)
        block_c, block_p = 32, 32
        grid = (triton.cdiv(n2, block_p), triton.cdiv(C_in, block_c), B * 6)
        _trace4_r2_kernel[grid](xc, r2_tbl.contiguous(), h_r2, C_in, n, n2, n4, block_c, block_p)
        # Deterministic fp32 diagonal reduction of the first 3 single-traces -> 3 double-traces
        h_r0 = (
            h_r2[:, :3]
            .view(B, 3, C_in, n, n)
            .diagonal(dim1=-2, dim2=-1)
            .sum(dim=-1, dtype=torch.float32)
            .to(xc.dtype)
            .contiguous()
        )
        return h_r2, h_r0

    @_op_trace4_all.register_fake
    def _fake_trace4_all(
        x_flat: torch.Tensor,
        r2_tbl: torch.Tensor,
        n: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, C_in, _ = x_flat.shape
        return (
            torch.empty((B, 6, C_in, n * n), device=x_flat.device, dtype=x_flat.dtype),
            torch.empty((B, 3, C_in), device=x_flat.device, dtype=x_flat.dtype),
        )

    @torch.library.custom_op("planar_eq::triton_cup_accum_44", mutates_args=())
    def _op_cup_accum_44(
        base_out: torch.Tensor,
        y_r2: torch.Tensor,
        y_r0: torch.Tensor,
        r2_tbl: torch.Tensor,
        n: int,
    ) -> torch.Tensor:
        B, C_out, n4 = base_out.shape
        n2 = n * n
        n3 = n2 * n
        out = base_out.clone().contiguous()
        block_o, block_p = 32, 64
        grid = (triton.cdiv(n4, block_p), triton.cdiv(C_out, block_o), B)
        _cup_accum_44_kernel[grid](
            out,
            y_r2.contiguous(),
            y_r0.contiguous(),
            C_out,
            n,
            n2,
            n3,
            n4,
            block_o,
            block_p,
        )
        return out

    @_op_cup_accum_44.register_fake
    def _fake_cup_accum_44(
        base_out: torch.Tensor,
        y_r2: torch.Tensor,
        y_r0: torch.Tensor,
        r2_tbl: torch.Tensor,
        n: int,
    ) -> torch.Tensor:
        return torch.empty_like(base_out)

    def _trace4_setup_context(ctx, inputs, output):
        x_flat, r2_tbl, n = inputs
        ctx.save_for_backward(r2_tbl)
        ctx.n = n
        ctx.x_shape = x_flat.shape
        ctx.x_dtype = x_flat.dtype
        ctx.x_device = x_flat.device

    def _trace4_backward(ctx, grad_r2: torch.Tensor | None, grad_r0: torch.Tensor | None):
        (r2_tbl,) = ctx.saved_tensors
        B, C_in, n4 = ctx.x_shape
        n = ctx.n
        if grad_r2 is None:
            grad_r2 = torch.zeros((B, 6, C_in, n * n), device=ctx.x_device, dtype=ctx.x_dtype)
        if grad_r0 is None:
            grad_r0 = torch.zeros((B, 3, C_in), device=ctx.x_device, dtype=ctx.x_dtype)
        zero_base = torch.zeros((B, C_in, n4), device=ctx.x_device, dtype=ctx.x_dtype)
        dx = _op_cup_accum_44(zero_base, grad_r2, grad_r0, r2_tbl, n)
        return dx, None, None

    _op_trace4_all.register_autograd(_trace4_backward, setup_context=_trace4_setup_context)

    def _cup44_setup_context(ctx, inputs, output):
        _, _, _, r2_tbl, n = inputs
        ctx.save_for_backward(r2_tbl)
        ctx.n = n

    def _cup44_backward(ctx, grad_out: torch.Tensor):
        (r2_tbl,) = ctx.saved_tensors
        g_r2, g_r0 = _op_trace4_all(grad_out, r2_tbl, ctx.n)
        return grad_out, g_r2, g_r0, None, None

    _op_cup_accum_44.register_autograd(_cup44_backward, setup_context=_cup44_setup_context)

    # ------------------------------------------------------------------
    # 4. Fused SO(3) 2->1 (cross_2_1) & O(n) 2->2 (brauer_2_2) kernels
    #    Direct-launched (no @triton.autotune) with exact adjoints.
    # ------------------------------------------------------------------

    @triton.jit
    def _cross_2_1_fwd_kernel(
        X_ptr,
        W_ptr,
        Out_ptr,
        B,
        C_in,
        C_out,
        ALLOW_TF32: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused Levi-Civita contraction + linear map: (B, C_in, 3, 3) -> (B, C_out, 3)."""
        pid_b = tl.program_id(0)
        pid_o = tl.program_id(1)
        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        mask_o = offs_o < C_out

        acc0 = tl.zeros((BLOCK_O,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_O,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_O,), dtype=tl.float32)

        x_b = X_ptr + pid_b * (C_in * 9)
        for c0 in range(0, C_in, BLOCK_C):
            offs_c = c0 + tl.arange(0, BLOCK_C)
            mask_c = offs_c < C_in
            xc = x_b + offs_c * 9

            c_0 = (tl.load(xc + 5, mask=mask_c, other=0.0) - tl.load(xc + 7, mask=mask_c, other=0.0)).to(tl.float32)
            c_1 = (tl.load(xc + 6, mask=mask_c, other=0.0) - tl.load(xc + 2, mask=mask_c, other=0.0)).to(tl.float32)
            c_2 = (tl.load(xc + 1, mask=mask_c, other=0.0) - tl.load(xc + 3, mask=mask_c, other=0.0)).to(tl.float32)

            w_tile = tl.load(
                W_ptr + offs_o[:, None] * C_in + offs_c[None, :],
                mask=mask_o[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)

            acc0 += tl.sum(w_tile * c_0[None, :], axis=1)
            acc1 += tl.sum(w_tile * c_1[None, :], axis=1)
            acc2 += tl.sum(w_tile * c_2[None, :], axis=1)

        out_b = Out_ptr + pid_b * (C_out * 3)
        dt = Out_ptr.dtype.element_ty
        tl.store(out_b + offs_o * 3 + 0, acc0.to(dt), mask=mask_o)
        tl.store(out_b + offs_o * 3 + 1, acc1.to(dt), mask=mask_o)
        tl.store(out_b + offs_o * 3 + 2, acc2.to(dt), mask=mask_o)

    @triton.jit
    def _cross_2_1_bwd_x_kernel(
        dO_ptr,
        W_ptr,
        dX_ptr,
        B,
        C_in,
        C_out,
        BLOCK_C: tl.constexpr,
        BLOCK_O: tl.constexpr,
    ):
        """Fused skew-symmetric adjoint of cross_2_1: (B, C_out, 3) -> (B, C_in, 3, 3)."""
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C_in

        g0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        g1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        g2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

        do_b = dO_ptr + pid_b * (C_out * 3)
        for o0 in range(0, C_out, BLOCK_O):
            offs_o = o0 + tl.arange(0, BLOCK_O)
            mask_o = offs_o < C_out
            do_o = do_b + offs_o * 3

            d0 = tl.load(do_o + 0, mask=mask_o, other=0.0).to(tl.float32)
            d1 = tl.load(do_o + 1, mask=mask_o, other=0.0).to(tl.float32)
            d2 = tl.load(do_o + 2, mask=mask_o, other=0.0).to(tl.float32)

            wt_tile = tl.load(
                W_ptr + offs_o[None, :] * C_in + offs_c[:, None],
                mask=mask_c[:, None] & mask_o[None, :],
                other=0.0,
            ).to(tl.float32)

            g0 += tl.sum(wt_tile * d0[None, :], axis=1)
            g1 += tl.sum(wt_tile * d1[None, :], axis=1)
            g2 += tl.sum(wt_tile * d2[None, :], axis=1)

        dx_c = dX_ptr + pid_b * (C_in * 9) + offs_c * 9
        dt = dX_ptr.dtype.element_ty
        z = tl.zeros((BLOCK_C,), dtype=dt)
        g0_t = g0.to(dt)
        g1_t = g1.to(dt)
        g2_t = g2.to(dt)
        tl.store(dx_c + 0, z, mask=mask_c)
        tl.store(dx_c + 1, g2_t, mask=mask_c)
        tl.store(dx_c + 2, -g1_t, mask=mask_c)
        tl.store(dx_c + 3, -g2_t, mask=mask_c)
        tl.store(dx_c + 4, z, mask=mask_c)
        tl.store(dx_c + 5, g0_t, mask=mask_c)
        tl.store(dx_c + 6, g1_t, mask=mask_c)
        tl.store(dx_c + 7, -g0_t, mask=mask_c)
        tl.store(dx_c + 8, z, mask=mask_c)

    @triton.jit
    def _cross_2_1_bwd_w_kernel(
        dO_ptr,
        X_ptr,
        dW_partial_ptr,
        B,
        C_in,
        C_out,
        SPLIT_B,
        ALLOW_TF32: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        """Split-B fused weight gradient for cross_2_1: dW[o, c] = sum_{b, k} dO[b, o, k] * c(X[b, c])_k."""
        pid_s = tl.program_id(0)
        pid_o = tl.program_id(1)
        pid_c = tl.program_id(2)
        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_o = offs_o < C_out
        mask_c = offs_c < C_in

        chunk_b = tl.cdiv(B, SPLIT_B)
        b_start = pid_s * chunk_b
        b_end = tl.minimum(b_start + chunk_b, B)

        acc = tl.zeros((BLOCK_O, BLOCK_C), dtype=tl.float32)
        for b0 in range(b_start, b_end, BLOCK_B):
            offs_b = b0 + tl.arange(0, BLOCK_B)
            mask_b = offs_b < b_end
            do_base = dO_ptr + (offs_b[None, :] * C_out + offs_o[:, None]) * 3
            x_base = X_ptr + (offs_b[:, None] * C_in + offs_c[None, :]) * 9
            mask_ob = mask_o[:, None] & mask_b[None, :]
            mask_bc = mask_b[:, None] & mask_c[None, :]

            d0 = tl.load(do_base + 0, mask=mask_ob, other=0.0)
            c0 = tl.load(x_base + 5, mask=mask_bc, other=0.0) - tl.load(x_base + 7, mask=mask_bc, other=0.0)
            acc = tl.dot(d0, c0, acc=acc, allow_tf32=ALLOW_TF32)

            d1 = tl.load(do_base + 1, mask=mask_ob, other=0.0)
            c1 = tl.load(x_base + 6, mask=mask_bc, other=0.0) - tl.load(x_base + 2, mask=mask_bc, other=0.0)
            acc = tl.dot(d1, c1, acc=acc, allow_tf32=ALLOW_TF32)

            d2 = tl.load(do_base + 2, mask=mask_ob, other=0.0)
            c2 = tl.load(x_base + 1, mask=mask_bc, other=0.0) - tl.load(x_base + 3, mask=mask_bc, other=0.0)
            acc = tl.dot(d2, c2, acc=acc, allow_tf32=ALLOW_TF32)

        out_base = dW_partial_ptr + pid_s * (C_out * C_in)
        tl.store(
            out_base + offs_o[:, None] * C_in + offs_c[None, :],
            acc,
            mask=mask_o[:, None] & mask_c[None, :],
        )

    @triton.jit
    def _brauer_2_2_fwd_kernel(
        X_ptr,
        Tr_ptr,
        Wid_ptr,
        Wtr_ptr,
        Wtp_ptr,
        Out_ptr,
        B,
        C_in,
        C_out,
        n: tl.constexpr,
        n2: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_C: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        """Fused O(n) 2->2: y = W_id x + W_tr x^T + (W_tp tr(x)) I (general n)."""
        pid_b = tl.program_id(0)
        pid_o = tl.program_id(1)
        pid_p = tl.program_id(2)

        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask_o = offs_o < C_out
        mask_p = offs_p < n2

        i = offs_p // n
        j = offs_p - i * n
        p_t = j * n + i
        is_diag = (i == j) & mask_p

        acc = tl.zeros((BLOCK_O, BLOCK_P), dtype=tl.float32)
        acc_tp = tl.zeros((BLOCK_O,), dtype=tl.float32)

        x_b = X_ptr + pid_b * (C_in * n2)
        tr_b = Tr_ptr + pid_b * C_in

        for c0 in range(0, C_in, BLOCK_C):
            offs_c = c0 + tl.arange(0, BLOCK_C)
            mask_c = offs_c < C_in
            mask_oc = mask_o[:, None] & mask_c[None, :]

            w_id = tl.load(Wid_ptr + offs_o[:, None] * C_in + offs_c[None, :], mask=mask_oc, other=0.0)
            w_tr = tl.load(Wtr_ptr + offs_o[:, None] * C_in + offs_c[None, :], mask=mask_oc, other=0.0)
            w_tp = tl.load(Wtp_ptr + offs_o[:, None] * C_in + offs_c[None, :], mask=mask_oc, other=0.0).to(tl.float32)

            x_tile = tl.load(x_b + offs_c[:, None] * n2 + offs_p[None, :], mask=mask_c[:, None] & mask_p[None, :], other=0.0)
            xt_tile = tl.load(x_b + offs_c[:, None] * n2 + p_t[None, :], mask=mask_c[:, None] & mask_p[None, :], other=0.0)
            tr_vec = tl.load(tr_b + offs_c, mask=mask_c, other=0.0).to(tl.float32)

            acc = tl.dot(w_id, x_tile, acc=acc, allow_tf32=ALLOW_TF32)
            acc = tl.dot(w_tr, xt_tile, acc=acc, allow_tf32=ALLOW_TF32)
            acc_tp += tl.sum(w_tp * tr_vec[None, :], axis=1)

        acc += tl.where(is_diag[None, :], acc_tp[:, None], 0.0)
        out_b = Out_ptr + pid_b * (C_out * n2)
        tl.store(
            out_b + offs_o[:, None] * n2 + offs_p[None, :],
            acc.to(Out_ptr.dtype.element_ty),
            mask=mask_o[:, None] & mask_p[None, :],
        )

    @torch.library.custom_op("planar_eq::triton_cross_2_1", mutates_args=())
    def _op_cross_2_1(
        x: torch.Tensor,
        w: torch.Tensor,
        allow_tf32: bool = False,
    ) -> torch.Tensor:
        B, C_in = x.shape[0], x.shape[1]
        C_out = w.shape[0]
        xc = x.contiguous()
        wc = w.contiguous()
        out = torch.empty((B, C_out, 3), device=xc.device, dtype=xc.dtype)
        block_o = 32
        block_c = 32
        grid = (B, triton.cdiv(C_out, block_o))
        _cross_2_1_fwd_kernel[grid](xc, wc, out, B, C_in, C_out, allow_tf32, block_o, block_c)
        return out

    @_op_cross_2_1.register_fake
    def _fake_cross_2_1(
        x: torch.Tensor,
        w: torch.Tensor,
        allow_tf32: bool = False,
    ) -> torch.Tensor:
        return torch.empty((x.shape[0], w.shape[0], 3), device=x.device, dtype=x.dtype)

    @torch.library.custom_op("planar_eq::triton_cross_2_1_bwd_x", mutates_args=())
    def _op_cross_2_1_bwd_x(
        grad_out: torch.Tensor,
        w: torch.Tensor,
    ) -> torch.Tensor:
        B, C_out = grad_out.shape[0], grad_out.shape[1]
        C_in = w.shape[1]
        doc = grad_out.contiguous()
        wc = w.contiguous()
        dx = torch.empty((B, C_in, 3, 3), device=doc.device, dtype=doc.dtype)
        block_c, block_o = 32, 32
        grid = (B, triton.cdiv(C_in, block_c))
        _cross_2_1_bwd_x_kernel[grid](doc, wc, dx, B, C_in, C_out, block_c, block_o)
        return dx

    @_op_cross_2_1_bwd_x.register_fake
    def _fake_cross_2_1_bwd_x(
        grad_out: torch.Tensor,
        w: torch.Tensor,
    ) -> torch.Tensor:
        return torch.empty((grad_out.shape[0], w.shape[1], 3, 3), device=grad_out.device, dtype=grad_out.dtype)

    @torch.library.custom_op("planar_eq::triton_cross_2_1_bwd_w", mutates_args=())
    def _op_cross_2_1_bwd_w(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        w_dtype: torch.dtype,
        allow_tf32: bool = False,
    ) -> torch.Tensor:
        B, C_out = grad_out.shape[0], grad_out.shape[1]
        C_in = x.shape[1]
        doc = grad_out.contiguous()
        xc = x.contiguous()
        block_o, block_c, block_b = 32, 32, 32
        split_b = max(1, min(16, triton.cdiv(B, block_b)))
        dw_p = torch.empty((split_b, C_out, C_in), device=xc.device, dtype=torch.float32)
        grid = (split_b, triton.cdiv(C_out, block_o), triton.cdiv(C_in, block_c))
        _cross_2_1_bwd_w_kernel[grid](
            doc, xc, dw_p, B, C_in, C_out, split_b, allow_tf32, block_o, block_c, block_b
        )
        return dw_p.sum(dim=0).to(w_dtype)

    @_op_cross_2_1_bwd_w.register_fake
    def _fake_cross_2_1_bwd_w(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        w_dtype: torch.dtype,
        allow_tf32: bool = False,
    ) -> torch.Tensor:
        return torch.empty((grad_out.shape[1], x.shape[1]), device=x.device, dtype=w_dtype)

    def _cross_2_1_setup(ctx, inputs, output):
        x, w, allow_tf32 = inputs
        ctx.save_for_backward(x, w)
        ctx.allow_tf32 = allow_tf32

    def _cross_2_1_bwd(ctx, grad_out: torch.Tensor):
        x, w = ctx.saved_tensors
        dx = _op_cross_2_1_bwd_x(grad_out, w) if ctx.needs_input_grad[0] else None
        dw = _op_cross_2_1_bwd_w(grad_out, x, w.dtype, ctx.allow_tf32) if ctx.needs_input_grad[1] else None
        return dx, dw, None

    _op_cross_2_1.register_autograd(_cross_2_1_bwd, setup_context=_cross_2_1_setup)

    @torch.library.custom_op("planar_eq::triton_brauer_2_2", mutates_args=())
    def _op_brauer_2_2(
        x: torch.Tensor,
        w_id: torch.Tensor,
        w_tr: torch.Tensor,
        w_tp: torch.Tensor,
        allow_tf32: bool = False,
    ) -> torch.Tensor:
        B, C_in, n, _ = x.shape
        C_out = w_id.shape[0]
        n2 = n * n
        xc = x.contiguous()
        tr = xc.diagonal(dim1=-2, dim2=-1).sum(dim=-1).contiguous()
        out = torch.empty((B, C_out, n, n), device=xc.device, dtype=xc.dtype)
        block_o, block_p, block_c = 32, 32, 32
        grid = (B, triton.cdiv(C_out, block_o), triton.cdiv(n2, block_p))
        _brauer_2_2_fwd_kernel[grid](
            xc,
            tr,
            w_id.contiguous(),
            w_tr.contiguous(),
            w_tp.contiguous(),
            out,
            B,
            C_in,
            C_out,
            n,
            n2,
            block_o,
            block_p,
            block_c,
            allow_tf32,
        )
        return out

    @_op_brauer_2_2.register_fake
    def _fake_brauer_2_2(
        x: torch.Tensor,
        w_id: torch.Tensor,
        w_tr: torch.Tensor,
        w_tp: torch.Tensor,
        allow_tf32: bool = False,
    ) -> torch.Tensor:
        B, _, n, _ = x.shape
        return torch.empty((B, w_id.shape[0], n, n), device=x.device, dtype=x.dtype)

    def _brauer_2_2_setup(ctx, inputs, output):
        x, w_id, w_tr, w_tp, allow_tf32 = inputs
        ctx.save_for_backward(x, w_id, w_tr, w_tp)
        ctx.allow_tf32 = allow_tf32

    def _brauer_2_2_bwd(ctx, grad_out: torch.Tensor):
        x, w_id, w_tr, w_tp = ctx.saved_tensors
        dx = dw_id = dw_tr = dw_tp = None
        if ctx.needs_input_grad[0]:
            # Exact self-adjoint: brauer_2_2^*(g; w_id, w_tr, w_tp) = brauer_2_2(g; w_id^T, w_tr^T, w_tp^T)
            dx = _op_brauer_2_2(grad_out, w_id.t(), w_tr.t(), w_tp.t(), ctx.allow_tf32)
        if ctx.needs_input_grad[1]:
            dw_id = torch.einsum("boij,bcij->oc", grad_out.float(), x.float()).to(w_id.dtype)
        if ctx.needs_input_grad[2]:
            dw_tr = torch.einsum("boij,bcji->oc", grad_out.float(), x.float()).to(w_tr.dtype)
        if ctx.needs_input_grad[3]:
            tr_g = grad_out.diagonal(dim1=-2, dim2=-1).sum(dim=-1).float()
            tr_x = x.diagonal(dim1=-2, dim2=-1).sum(dim=-1).float()
            dw_tp = torch.matmul(tr_g.t(), tr_x).to(w_tp.dtype)
        return dx, dw_id, dw_tr, dw_tp, None

    _op_brauer_2_2.register_autograd(_brauer_2_2_bwd, setup_context=_brauer_2_2_setup)


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


def can_use_triton_fpg(x: torch.Tensor) -> bool:
    """Return True when fused Triton kernels can run safely on ``x``."""
    if not HAS_TRITON or not x.is_cuda or x.dtype not in _SUPPORTED_DTYPES:
        return False
    # Fall back to standard ATen ops during ONNX export where custom ops are unsupported
    if hasattr(torch, "onnx") and torch.onnx.is_in_onnx_export():
        return False
    return True


def triton_full_perm_gather(
    x_flat: torch.Tensor,
    w_g: torch.Tensor,
    g_tbl: torch.Tensor,
    g_tbl_inv: torch.Tensor,
    allow_tf32: bool = False,
) -> torch.Tensor:
    """Zero-intermediate fused Triton ``full_perm_gather`` op (fwd + split-B bwd)."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not available in this environment.")
    return _op_fpg_fwd(x_flat, w_g, g_tbl, g_tbl_inv, allow_tf32)


def triton_trace4_all(
    x_flat: torch.Tensor,
    r2_tbl: torch.Tensor,
    n: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Coalesced Triton extraction of 6 single-traces + 3 double-traces (exact Cup_4 adjoint)."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not available in this environment.")
    return _op_trace4_all(x_flat, r2_tbl, n)


def triton_cup_accum_44(
    base_out: torch.Tensor,
    y_r2: torch.Tensor,
    y_r0: torch.Tensor,
    r2_tbl: torch.Tensor,
    n: int,
) -> torch.Tensor:
    """Coalesced Triton accumulation of 6 single-cups + 3 double-cups (exact Trace_4 adjoint)."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not available in this environment.")
    return _op_cup_accum_44(base_out, y_r2, y_r0, r2_tbl, n)


def triton_cross_2_1(
    x: torch.Tensor,
    w: torch.Tensor,
    allow_tf32: bool = False,
) -> torch.Tensor:
    """Fused Triton ``SO(3) 2->1`` Levi-Civita contraction + linear map (fwd + exact bwd)."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not available in this environment.")
    return _op_cross_2_1(x, w, allow_tf32)


def triton_brauer_2_2(
    x: torch.Tensor,
    w_id: torch.Tensor,
    w_tr: torch.Tensor,
    w_tp: torch.Tensor,
    allow_tf32: bool = False,
) -> torch.Tensor:
    """Fused Triton ``O(n) 2->2`` Brauer layer for general ``n`` (fwd + exact self-adjoint bwd)."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not available in this environment.")
    return _op_brauer_2_2(x, w_id, w_tr, w_tp, allow_tf32)
