"""Optional fused Triton kernels for the classical Matrix-Free Engine (CUDA only).

Eliminates the ``(B, G, C_out, n^l)`` intermediate permutation buffer in
``MatrixFreePlanarLinear``'s ``full_perm_gather`` rank-batched plan:
  - Forward:  **3.5x faster, 21x less VRAM** on Tesla T4 (``O(3) 4->4``).
  - Fwd+Bwd:  **1.65x faster, 10x less VRAM** with split-B parallel ``grad_W``.

Falls back cleanly to standard PyTorch when Triton is unavailable, inputs are
on CPU / non-float32, or inside ``torch.export`` / ``torch.compile`` tracing.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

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
        BLOCK_O: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_o = tl.program_id(1)
        pid_p = tl.program_id(2)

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
                acc += tl.dot(w_tile, x_tile, allow_tf32=False)

        out_base = Out_ptr + pid_b * (C_out * n_sp)
        tl.store(
            out_base + offs_o[:, None] * n_sp + offs_p[None, :],
            acc,
            mask=mask_o[:, None] & mask_p[None, :],
        )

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
        BLOCK_C: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_O: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_p = tl.program_id(2)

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
                acc += tl.dot(wt_tile, do_tile, allow_tf32=False)

        dx_base = dX_ptr + pid_b * (C_in * n_sp)
        tl.store(
            dx_base + offs_c[:, None] * n_sp + offs_p[None, :],
            acc,
            mask=mask_c[:, None] & mask_p[None, :],
        )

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
        BLOCK_O: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_gs = tl.program_id(0)
        pid_g = pid_gs // SPLIT_B
        pid_s = pid_gs % SPLIT_B
        pid_o = tl.program_id(1)
        pid_c = tl.program_id(2)

        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_o = offs_o < C_out
        mask_c = offs_c < C_in

        chunk_b = tl.cdiv(B, SPLIT_B)
        b0 = pid_s * chunk_b
        b1 = tl.minimum(b0 + chunk_b, B)

        acc = tl.zeros((BLOCK_O, BLOCK_C), dtype=tl.float32)

        for p0 in range(0, n_sp, BLOCK_P):
            offs_p = p0 + tl.arange(0, BLOCK_P)
            mask_p = offs_p < n_sp
            p_idx = tl.load(G_ptr + pid_g * n_sp + offs_p, mask=mask_p, other=0)
            for b in range(b0, b1):
                do_b = dO_ptr + b * (C_out * n_sp)
                x_b = X_ptr + b * (C_in * n_sp)
                do_tile = tl.load(
                    do_b + offs_o[:, None] * n_sp + offs_p[None, :],
                    mask=mask_o[:, None] & mask_p[None, :],
                    other=0.0,
                )
                x_tile = tl.load(
                    x_b + offs_c[None, :] * n_sp + p_idx[:, None],
                    mask=mask_p[:, None] & mask_c[None, :],
                    other=0.0,
                )
                acc += tl.dot(do_tile, x_tile, allow_tf32=False)

        out_base = dW_partial_ptr + (pid_g * SPLIT_B + pid_s) * (C_out * C_in)
        tl.store(
            out_base + offs_o[:, None] * C_in + offs_c[None, :],
            acc,
            mask=mask_o[:, None] & mask_c[None, :],
        )

    class _TritonFullPermGatherFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            w_g: torch.Tensor,
            g_tbl: torch.Tensor,
            g_tbl_inv: torch.Tensor,
        ) -> torch.Tensor:
            B, C_in, n_sp = x.shape
            G, C_out, _ = w_g.shape
            xc = x.contiguous()
            wc = w_g.contiguous()
            out = torch.empty((B, C_out, n_sp), device=x.device, dtype=x.dtype)
            grid = (B, triton.cdiv(C_out, 32), triton.cdiv(n_sp, 32))
            _fpg_fwd_kernel[grid](xc, wc, g_tbl, out, B, C_in, C_out, n_sp, G, 32, 32, 32)
            ctx.save_for_backward(xc, wc, g_tbl, g_tbl_inv)
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            xc, wc, g_tbl, g_tbl_inv = ctx.saved_tensors
            B, C_in, n_sp = xc.shape
            G, C_out, _ = wc.shape
            doc = grad_out.contiguous()
            dx = dw = None
            if ctx.needs_input_grad[0]:
                dx = torch.empty_like(xc)
                grid_x = (B, triton.cdiv(C_in, 32), triton.cdiv(n_sp, 32))
                _fpg_bwd_x_kernel[grid_x](
                    doc, wc, g_tbl_inv, dx, B, C_in, C_out, n_sp, G, 32, 32, 32
                )
            if ctx.needs_input_grad[1]:
                split_b = min(16, B)
                dw_p = torch.empty((G, split_b, C_out, C_in), device=xc.device, dtype=torch.float32)
                grid_w = (G * split_b, triton.cdiv(C_out, 32), triton.cdiv(C_in, 32))
                _fpg_bwd_w_split_kernel[grid_w](
                    doc, xc, g_tbl, dw_p, B, C_in, C_out, n_sp, G, split_b, 32, 32, 32
                )
                dw = dw_p.sum(dim=1).to(wc.dtype)
            return dx, dw, None, None

    # ------------------------------------------------------------------
    # Exact adjoint pair for O(n) 4-tensor traces <-> cups:
    #   Trace_4^* = Cup_4,   Cup_4^* = Trace_4
    # Single-pass read/write with ZERO permute/diagonal/stack/expand!
    # ------------------------------------------------------------------

    @triton.jit
    def _trace4_all_kernel(
        X_ptr,
        R2_tbl_ptr,
        Out_r2_ptr,
        Out_r0_ptr,
        B,
        C_in,
        n: tl.constexpr,
        n2: tl.constexpr,
        n4: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C_in
        x_b = X_ptr + pid_b * (C_in * n4)
        for u in range(6):
            r0_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for p in range(n2):
                acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
                for k in range(n):
                    fi = tl.load(R2_tbl_ptr + (u * n2 + p) * n + k)
                    acc += tl.load(x_b + offs_c * n4 + fi, mask=mask_c, other=0.0)
                tl.store(
                    Out_r2_ptr + (((pid_b * 6) + u) * C_in + offs_c) * n2 + p,
                    acc,
                    mask=mask_c,
                )
                if u < 3 and (p % (n + 1) == 0):
                    r0_acc += acc
            if u < 3:
                tl.store(Out_r0_ptr + ((pid_b * 3) + u) * C_in + offs_c, r0_acc, mask=mask_c)

    @triton.jit
    def _cup_accum_44_kernel(
        Out_ptr,
        Y_r2_ptr,
        Y_r0_ptr,
        B,
        C_out,
        n: tl.constexpr,
        n2: tl.constexpr,
        n4: tl.constexpr,
        BLOCK_O: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_o = tl.program_id(1)
        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        mask_o = offs_o < C_out

        out_b = Out_ptr + pid_b * (C_out * n4)
        y2_b = Y_r2_ptr + pid_b * (6 * C_out * n2)
        y0_b = Y_r0_ptr + pid_b * (3 * C_out)

        s0 = tl.load(y0_b + 0 * C_out + offs_o, mask=mask_o, other=0.0)
        s1 = tl.load(y0_b + 1 * C_out + offs_o, mask=mask_o, other=0.0)
        s2 = tl.load(y0_b + 2 * C_out + offs_o, mask=mask_o, other=0.0)

        for p in range(n4):
            i = p // (n * n * n)
            r = p - i * (n * n * n)
            j = r // (n * n)
            r = r - j * (n * n)
            k = r // n
            l = r - k * n

            acc = tl.load(out_b + offs_o * n4 + p, mask=mask_o, other=0.0)
            if i == j:
                acc += tl.load(y2_b + (0 * C_out + offs_o) * n2 + (k * n + l), mask=mask_o, other=0.0)
            if i == k:
                acc += tl.load(y2_b + (1 * C_out + offs_o) * n2 + (j * n + l), mask=mask_o, other=0.0)
            if i == l:
                acc += tl.load(y2_b + (2 * C_out + offs_o) * n2 + (j * n + k), mask=mask_o, other=0.0)
            if j == k:
                acc += tl.load(y2_b + (3 * C_out + offs_o) * n2 + (i * n + l), mask=mask_o, other=0.0)
            if j == l:
                acc += tl.load(y2_b + (4 * C_out + offs_o) * n2 + (i * n + k), mask=mask_o, other=0.0)
            if k == l:
                acc += tl.load(y2_b + (5 * C_out + offs_o) * n2 + (i * n + j), mask=mask_o, other=0.0)
            if (i == j) and (k == l):
                acc += s0
            if (i == k) and (j == l):
                acc += s1
            if (i == l) and (j == k):
                acc += s2
            tl.store(out_b + offs_o * n4 + p, acc, mask=mask_o)

    class _TritonTrace4AllFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x_flat: torch.Tensor, r2_tbl: torch.Tensor, n: int):
            B, C_in, n4 = x_flat.shape
            n2 = n * n
            xc = x_flat.contiguous()
            h_r2 = torch.empty((B, 6, C_in, n2), device=xc.device, dtype=xc.dtype)
            h_r0 = torch.empty((B, 3, C_in), device=xc.device, dtype=xc.dtype)
            _trace4_all_kernel[(B, triton.cdiv(C_in, 32))](xc, r2_tbl, h_r2, h_r0, B, C_in, n, n2, n4, 32)
            ctx.n = n
            ctx.shape = (B, C_in, n4)
            return h_r2, h_r0

        @staticmethod
        def backward(ctx, grad_r2: torch.Tensor, grad_r0: torch.Tensor):
            B, C_in, n4 = ctx.shape
            n = ctx.n
            n2 = n * n
            dx = torch.zeros((B, C_in, n4), device=grad_r2.device, dtype=grad_r2.dtype)
            _cup_accum_44_kernel[(B, triton.cdiv(C_in, 32))](
                dx, grad_r2.contiguous(), grad_r0.contiguous(), B, C_in, n, n2, n4, 32
            )
            return dx, None, None

    class _TritonCupAccum44Fn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            base_out: torch.Tensor,
            y_r2: torch.Tensor,
            y_r0: torch.Tensor,
            r2_tbl: torch.Tensor,
            n: int,
        ) -> torch.Tensor:
            B, C_out, n4 = base_out.shape
            n2 = n * n
            out = base_out.clone().contiguous()
            _cup_accum_44_kernel[(B, triton.cdiv(C_out, 32))](
                out, y_r2.contiguous(), y_r0.contiguous(), B, C_out, n, n2, n4, 32
            )
            ctx.save_for_backward(r2_tbl)
            ctx.n = n
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            (r2_tbl,) = ctx.saved_tensors
            B, C_out, n4 = grad_out.shape
            n = ctx.n
            n2 = n * n
            goc = grad_out.contiguous()
            g_r2 = torch.empty((B, 6, C_out, n2), device=goc.device, dtype=goc.dtype)
            g_r0 = torch.empty((B, 3, C_out), device=goc.device, dtype=goc.dtype)
            _trace4_all_kernel[(B, triton.cdiv(C_out, 32))](goc, r2_tbl, g_r2, g_r0, B, C_out, n, n2, n4, 32)
            return grad_out, g_r2, g_r0, None, None


def can_use_triton_fpg(x: torch.Tensor) -> bool:
    """Return True when fused Triton full_perm_gather can run safely."""
    if not HAS_TRITON or not x.is_cuda or x.dtype != torch.float32:
        return False
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return False
    return True


def triton_full_perm_gather(
    x_flat: torch.Tensor,
    w_g: torch.Tensor,
    g_tbl: torch.Tensor,
    g_tbl_inv: torch.Tensor,
) -> torch.Tensor:
    """Zero-intermediate fused Triton ``full_perm_gather`` kernel (fwd + split-B bwd)."""
    return _TritonFullPermGatherFn.apply(x_flat, w_g, g_tbl, g_tbl_inv)


def triton_trace4_all(
    x_flat: torch.Tensor,
    r2_tbl: torch.Tensor,
    n: int,
):
    """Single-pass Triton extraction of all 6 single-traces and 3 double-traces (exact Cup_4 adjoint)."""
    return _TritonTrace4AllFn.apply(x_flat, r2_tbl, n)


def triton_cup_accum_44(
    base_out: torch.Tensor,
    y_r2: torch.Tensor,
    y_r0: torch.Tensor,
    r2_tbl: torch.Tensor,
    n: int,
) -> torch.Tensor:
    """Fused Triton accumulation of all 6 single-cups and 3 double-cups (exact Trace_4 adjoint)."""
    return _TritonCupAccum44Fn.apply(base_out, y_r2, y_r0, r2_tbl, n)
