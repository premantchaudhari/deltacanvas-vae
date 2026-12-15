"""Fused Triton kernels for DeltaCanvas-VAE.

Key kernels:
  - ``dense_rmsnorm_silu_kernel``: Fused pixel-local WanRMS_norm (FP32 in registers) + SiLU.
    Eliminates multi-gigabyte FP32 temporary HBM allocations at 480p/720p.
  - ``sparse_rmsnorm_silu_scatter_kernel``: Fuses active-block gather + WanRMS_norm + SiLU
    + scatter directly into the (2 + T, H, W, C) causal history buffer.
  - ``gather_tiles_kernel`` / ``scatter_tiles_kernel``: Halo-aware tile pack/unpack for
    native cuDNN ``channels_last_3d`` ``F.conv3d(padding=0)``.
  - ``scatter_add_identity_kernel``: Fuses conv2 tile scatter with identity residual addition.
  - ``fill_from_anchor_kernel`` / ``copy_active_to_buf_kernel``: Low-VRAM canvas updates.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def dense_rmsnorm_silu_kernel(
    x_ptr,          # (N_pix, C) BF16/FP16
    gamma_ptr,      # (C,) FP32
    bias_ptr,       # (C,) FP32 (dummy if HAS_BIAS=False)
    y_ptr,          # (N_pix, C) BF16/FP16
    scale,          # float32 (sqrt(C))
    N_pix,
    C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= N_pix:
        return
    offs_c = tl.arange(0, BLOCK_C)
    valid_c = offs_c < C
    off = pid * C + offs_c

    x = tl.load(x_ptr + off, mask=valid_c, other=0.0).to(tl.float32)
    norm_sq = tl.sum(x * x, axis=0)
    inv_norm = scale / tl.maximum(tl.sqrt(norm_sq), 1e-12)
    g = tl.load(gamma_ptr + offs_c, mask=valid_c, other=0.0)
    y = x * inv_norm * g
    if HAS_BIAS:
        b = tl.load(bias_ptr + offs_c, mask=valid_c, other=0.0)
        y = y + b
    y = y * tl.sigmoid(y)
    tl.store(y_ptr + off, y.to(y_ptr.dtype.element_ty), mask=valid_c)


@triton.jit
def sparse_rmsnorm_silu_scatter_kernel(
    x_ptr,          # (T, H, W, C)
    gamma_ptr,      # (C,) FP32
    bias_ptr,       # (C,) FP32
    dst_ptr,        # (2 + T, H, W, C) writes into dst[2 : 2+T]
    blk_h_ptr,
    blk_w_ptr,
    scale,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    BLK_S: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid0 = tl.program_id(0)
    lw = tl.program_id(1)
    lh = pid0 % BLK_S
    tmp = pid0 // BLK_S
    t = tmp % T
    act_idx = tmp // T

    bh = tl.load(blk_h_ptr + act_idx)
    bw = tl.load(blk_w_ptr + act_idx)
    h = bh * BLK_S + lh
    w = bw * BLK_S + lw
    if (h >= H) | (w >= W):
        return

    offs_c = tl.arange(0, BLOCK_C)
    valid_c = offs_c < C
    src_off = t * (H * W * C) + h * (W * C) + w * C + offs_c
    dst_off = (2 + t) * (H * W * C) + h * (W * C) + w * C + offs_c

    x = tl.load(x_ptr + src_off, mask=valid_c, other=0.0).to(tl.float32)
    norm_sq = tl.sum(x * x, axis=0)
    inv_norm = scale / tl.maximum(tl.sqrt(norm_sq), 1e-12)
    g = tl.load(gamma_ptr + offs_c, mask=valid_c, other=0.0)
    y = x * inv_norm * g
    if HAS_BIAS:
        b = tl.load(bias_ptr + offs_c, mask=valid_c, other=0.0)
        y = y + b
    y = y * tl.sigmoid(y)
    tl.store(dst_ptr + dst_off, y.to(dst_ptr.dtype.element_ty), mask=valid_c)


@triton.jit
def gather_tiles_kernel(
    x_ptr,
    tiles_ptr,
    blk_h_ptr,
    blk_w_ptr,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    BLK_S: tl.constexpr,
    HALO: tl.constexpr,
    P: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pw = tl.program_id(1)
    ph = pid0 % P
    tmp = pid0 // P
    t = tmp % T
    act_idx = tmp // T

    bh = tl.load(blk_h_ptr + act_idx)
    bw = tl.load(blk_w_ptr + act_idx)
    in_h = bh * BLK_S + ph - HALO
    in_w = bw * BLK_S + pw - HALO
    in_ok = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)

    offs_c = tl.arange(0, BLOCK_C)
    valid_c = offs_c < C
    src_off = t * (H * W * C) + in_h * (W * C) + in_w * C + offs_c
    dst_off = (((act_idx * T + t) * P + ph) * P + pw) * C + offs_c
    val = tl.load(x_ptr + src_off, mask=in_ok & valid_c, other=0.0)
    tl.store(tiles_ptr + dst_off, val, mask=valid_c)


@triton.jit
def scatter_tiles_kernel(
    tiles_ptr,
    y_ptr,
    blk_h_ptr,
    blk_w_ptr,
    T_offset: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    BLK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid0 = tl.program_id(0)
    lw = tl.program_id(1)
    lh = pid0 % BLK_S
    tmp = pid0 // BLK_S
    t = tmp % T
    act_idx = tmp // T

    bh = tl.load(blk_h_ptr + act_idx)
    bw = tl.load(blk_w_ptr + act_idx)
    out_h = bh * BLK_S + lh
    out_w = bw * BLK_S + lw
    if (out_h >= H) | (out_w >= W):
        return

    offs_c = tl.arange(0, BLOCK_C)
    valid_c = offs_c < C
    src_off = (((act_idx * T + t) * BLK_S + lh) * BLK_S + lw) * C + offs_c
    dst_off = (T_offset + t) * (H * W * C) + out_h * (W * C) + out_w * C + offs_c
    val = tl.load(tiles_ptr + src_off, mask=valid_c, other=0.0)
    tl.store(y_ptr + dst_off, val, mask=valid_c)


@triton.jit
def scatter_add_identity_kernel(
    tiles_ptr,      # (N_act, T, BLK_S, BLK_S, C)
    skip_ptr,       # (T, H, W, C)
    y_ptr,          # (T, H, W, C)
    blk_h_ptr,
    blk_w_ptr,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    BLK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid0 = tl.program_id(0)
    lw = tl.program_id(1)
    lh = pid0 % BLK_S
    tmp = pid0 // BLK_S
    t = tmp % T
    act_idx = tmp // T

    bh = tl.load(blk_h_ptr + act_idx)
    bw = tl.load(blk_w_ptr + act_idx)
    out_h = bh * BLK_S + lh
    out_w = bw * BLK_S + lw
    if (out_h >= H) | (out_w >= W):
        return

    offs_c = tl.arange(0, BLOCK_C)
    valid_c = offs_c < C
    t_off = (((act_idx * T + t) * BLK_S + lh) * BLK_S + lw) * C + offs_c
    g_off = t * (H * W * C) + out_h * (W * C) + out_w * C + offs_c
    v_conv = tl.load(tiles_ptr + t_off, mask=valid_c, other=0.0).to(tl.float32)
    v_skip = tl.load(skip_ptr + g_off, mask=valid_c, other=0.0).to(tl.float32)
    tl.store(y_ptr + g_off, (v_conv + v_skip).to(y_ptr.dtype.element_ty), mask=valid_c)


@triton.jit
def copy_active_to_buf_kernel(
    x_ptr,
    dst_ptr,
    blk_h_ptr,
    blk_w_ptr,
    T_offset: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    BLK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid0 = tl.program_id(0)
    lw = tl.program_id(1)
    lh = pid0 % BLK_S
    tmp = pid0 // BLK_S
    t = tmp % T
    act_idx = tmp // T

    bh = tl.load(blk_h_ptr + act_idx)
    bw = tl.load(blk_w_ptr + act_idx)
    h = bh * BLK_S + lh
    w = bw * BLK_S + lw
    if (h >= H) | (w >= W):
        return

    offs_c = tl.arange(0, BLOCK_C)
    valid_c = offs_c < C
    src_off = t * (H * W * C) + h * (W * C) + w * C + offs_c
    dst_off = (T_offset + t) * (H * W * C) + h * (W * C) + w * C + offs_c
    val = tl.load(x_ptr + src_off, mask=valid_c, other=0.0)
    tl.store(dst_ptr + dst_off, val, mask=valid_c)


@triton.jit
def fill_from_anchor_kernel(
    anchor_ptr,     # (1, H, W, C)
    dst_ptr,        # (T_dst, H, W, C)
    T_offset: tl.constexpr,
    T_fill: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= H * W:
        return
    offs_c = tl.arange(0, BLOCK_C)
    valid_c = offs_c < C
    val = tl.load(anchor_ptr + pid * C + offs_c, mask=valid_c, other=0.0)
    stride_t = H * W * C
    for t in tl.static_range(0, T_fill):
        tl.store(dst_ptr + (T_offset + t) * stride_t + pid * C + offs_c, val, mask=valid_c)


def gather_tiles(
    x_ndhwc: torch.Tensor,
    blk_h: torch.Tensor,
    blk_w: torch.Tensor,
    blk_s: int,
    halo: int,
) -> torch.Tensor:
    T, H, W, C = x_ndhwc.shape
    n_act = blk_h.shape[0]
    P = blk_s + 2 * halo
    tiles = torch.empty((n_act, T, P, P, C), device=x_ndhwc.device, dtype=x_ndhwc.dtype)
    BLOCK_C = triton.next_power_of_2(C)
    gather_tiles_kernel[(n_act * T * P, P)](
        x_ndhwc,
        tiles,
        blk_h,
        blk_w,
        T=T,
        H=H,
        W=W,
        C=C,
        BLK_S=blk_s,
        HALO=halo,
        P=P,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return tiles


def scatter_tiles(
    tiles_ndhwc: torch.Tensor,
    y_ndhwc: torch.Tensor,
    blk_h: torch.Tensor,
    blk_w: torch.Tensor,
    blk_s: int,
    t_offset: int = 0,
) -> None:
    n_act, T, _, _, C = tiles_ndhwc.shape
    _, H, W, _ = y_ndhwc.shape
    BLOCK_C = triton.next_power_of_2(C)
    scatter_tiles_kernel[(n_act * T * blk_s, blk_s)](
        tiles_ndhwc,
        y_ndhwc,
        blk_h,
        blk_w,
        T_offset=t_offset,
        T=T,
        H=H,
        W=W,
        C=C,
        BLK_S=blk_s,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )


def dense_rmsnorm_silu(
    x_ndhwc: torch.Tensor,
    gamma_f32: torch.Tensor,
    bias_f32: torch.Tensor | None,
    scale: float,
    dst_ndhwc: torch.Tensor,
) -> None:
    T, H, W, C = x_ndhwc.shape
    n_pix = T * H * W
    BLOCK_C = triton.next_power_of_2(C)
    has_bias = bias_f32 is not None
    b_ptr = bias_f32 if has_bias else gamma_f32
    dense_rmsnorm_silu_kernel[(n_pix,)](
        x_ndhwc,
        gamma_f32,
        b_ptr,
        dst_ndhwc,
        scale,
        n_pix,
        C=C,
        HAS_BIAS=has_bias,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )


def sparse_rmsnorm_silu_scatter(
    x_ndhwc: torch.Tensor,
    gamma_f32: torch.Tensor,
    bias_f32: torch.Tensor | None,
    scale: float,
    dst_buf: torch.Tensor,
    blk_h: torch.Tensor,
    blk_w: torch.Tensor,
    blk_s: int,
) -> None:
    T, H, W, C = x_ndhwc.shape
    n_act = blk_h.shape[0]
    BLOCK_C = triton.next_power_of_2(C)
    has_bias = bias_f32 is not None
    b_ptr = bias_f32 if has_bias else gamma_f32
    sparse_rmsnorm_silu_scatter_kernel[(n_act * T * blk_s, blk_s)](
        x_ndhwc,
        gamma_f32,
        b_ptr,
        dst_buf,
        blk_h,
        blk_w,
        scale,
        T=T,
        H=H,
        W=W,
        C=C,
        BLK_S=blk_s,
        HAS_BIAS=has_bias,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
