"""Core DeltaCanvas-VAE decoder engine for Wan 2.1 and Wan 2.2 (AutoencoderKLWan)."""

from __future__ import annotations

import inspect
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton

from .config import DeltaCanvasConfig
from .kernels import (
    copy_active_to_buf_kernel,
    dense_rmsnorm_silu,
    fill_from_anchor_kernel,
    gather_tiles,
    scatter_add_identity_kernel,
    scatter_tiles,
    sparse_rmsnorm_silu_scatter,
)


def _get_upsampler(ub: nn.Module, ub_idx: int) -> Tuple[Optional[nn.Module], Optional[str]]:
    """Support both Wan 2.1 (`ub.upsamplers[0]`) and Wan 2.2 (`ub.upsampler`)."""
    upsamplers = getattr(ub, "upsamplers", None)
    if upsamplers is not None and len(upsamplers) > 0:
        return upsamplers[0], f"up_blocks.{ub_idx}.upsamplers.0"
    upsampler = getattr(ub, "upsampler", None)
    if upsampler is not None:
        return upsampler, f"up_blocks.{ub_idx}.upsampler"
    return None, None


def _call_avg_shortcut(mod: nn.Module, x: torch.Tensor, first_chunk: bool) -> torch.Tensor:
    """Invoke Wan 2.2 `DupUp3D` avg_shortcut, forwarding `first_chunk` if accepted."""
    params = inspect.signature(mod.forward).parameters
    if "first_chunk" in params:
        return mod(x, first_chunk=first_chunk)
    return mod(x)


def _unpatchify_if_needed(out: torch.Tensor, vae: nn.Module) -> torch.Tensor:
    """Apply Wan 2.2 `unpatchify` when `patch_size > 1` (e.g. TI2V-5B 48-ch VAE)."""
    patch_size = getattr(getattr(vae, "config", None), "patch_size", None)
    if patch_size is not None and patch_size > 1:
        from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

        return unpatchify(out, patch_size)
    return out


class DeltaCanvasWanDecoder:
    """Training-free shared-canvas block-sparse 3D Causal Conv VAE decoder.

    Supports both Wan 2.1 (`WanUpBlock`, 16-ch) and Wan 2.2 (`WanResidualUpBlock`
    with `DupUp3D` + `patch_size=2`, 48-ch) ``diffusers.AutoencoderKLWan`` models.
    """

    def __init__(self, vae_model: nn.Module, config: Optional[DeltaCanvasConfig] = None) -> None:
        self.vae = vae_model
        self.dec = vae_model.decoder
        self.config = config or DeltaCanvasConfig()
        self.w_cl3d: Dict[str, torch.Tensor] = {}
        self.w_cl2d: Dict[str, torch.Tensor] = {}
        self.norm_params: Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor], float]] = {}
        self._cached_device: Optional[torch.device] = None
        self._cached_dtype: Optional[torch.dtype] = None
        self.refresh_weights()

    def refresh_weights(self) -> None:
        """Cache channels_last_3d / channels_last weight views and FP32 RMSNorm params."""
        self.w_cl3d.clear()
        self.w_cl2d.clear()
        self.norm_params.clear()
        self._cached_device = None
        self._cached_dtype = None
        for name, mod in self.dec.named_modules():
            if isinstance(mod, nn.Conv3d):
                self.w_cl3d[name] = mod.weight.detach().to(memory_format=torch.channels_last_3d)
            elif isinstance(mod, nn.Conv2d):
                self.w_cl2d[name] = mod.weight.detach().to(memory_format=torch.channels_last)
            elif hasattr(mod, "gamma") and hasattr(mod, "scale"):
                g = mod.gamma.detach().float().reshape(-1).contiguous()
                raw_bias = getattr(mod, "bias", None)
                b = (
                    raw_bias.detach().float().reshape(-1).contiguous()
                    if isinstance(raw_bias, torch.Tensor)
                    else None
                )
                self.norm_params[name] = (g, b, float(mod.scale))
        if self.w_cl3d:
            sample_w = next(iter(self.w_cl3d.values()))
            self._cached_device = sample_w.device
            self._cached_dtype = sample_w.dtype

    def _ensure_weights_synced(self, device: torch.device, dtype: torch.dtype) -> None:
        if self._cached_device != device or self._cached_dtype != dtype:
            self.refresh_weights()

    @staticmethod
    def _get_scratch(
        state: dict,
        name: str,
        shape: Tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        buf = state["scratch"].get(name)
        if buf is None or buf.shape != shape or buf.dtype != dtype or buf.device != device:
            buf = torch.empty(shape, device=device, dtype=dtype)
            state["scratch"][name] = buf
        return buf

    def _run_causal_conv3d(
        self,
        key: str,
        x_in_ndhwc: torch.Tensor,
        norm_key: Optional[str],
        conv_mod: nn.Conv3d,
        w_cl3d: torch.Tensor,
        blk_s: int,
        is_sparse: bool,
        blk_h: Optional[torch.Tensor],
        blk_w: Optional[torch.Tensor],
        state: dict,
        is_time_conv: bool = False,
        fuse_identity_skip: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        T, H, W, C_in = x_in_ndhwc.shape
        C_out = conv_mod.out_channels
        halo = 0 if is_time_conv else 1

        in_buf = self._get_scratch(
            state, f"in_{T}_{H}_{W}_{C_in}", (2 + T, H, W, C_in), x_in_ndhwc.device, x_in_ndhwc.dtype
        )
        hist = state["hist_2f"][key]
        in_buf[0:2].copy_(hist)

        if not is_sparse:
            if norm_key is not None:
                g, b, sc = self.norm_params[norm_key]
                dense_rmsnorm_silu(x_in_ndhwc, g, b, sc, in_buf[2:])
            else:
                in_buf[2:].copy_(x_in_ndhwc)
            hist.copy_(in_buf[-2:])

            inp_cl3d = in_buf.permute(3, 0, 1, 2).unsqueeze(0)
            y_cl3d = F.conv3d(inp_cl3d, w_cl3d, conv_mod.bias, stride=1, padding=(0, halo, halo))
            y_nd = y_cl3d[0].permute(1, 2, 3, 0)
            if not y_nd.is_contiguous():
                y_nd = y_nd.contiguous()
            if fuse_identity_skip is not None:
                y_nd = y_nd.add_(fuse_identity_skip)
            state["out_1f"][key].copy_(y_nd[-1:])
            return y_nd

        BLOCK_C_IN = triton.next_power_of_2(C_in)
        fill_from_anchor_kernel[(H * W,)](
            hist[1:2],
            in_buf,
            T_offset=2,
            T_fill=T,
            H=H,
            W=W,
            C=C_in,
            BLOCK_C=BLOCK_C_IN,
            num_warps=4,
        )
        if blk_h is not None and blk_h.shape[0] > 0:
            if norm_key is not None:
                g, b, sc = self.norm_params[norm_key]
                sparse_rmsnorm_silu_scatter(x_in_ndhwc, g, b, sc, in_buf, blk_h, blk_w, blk_s)
            else:
                copy_active_to_buf_kernel[(blk_h.shape[0] * T * blk_s, blk_s)](
                    x_in_ndhwc,
                    in_buf,
                    blk_h,
                    blk_w,
                    T_offset=2,
                    T=T,
                    H=H,
                    W=W,
                    C=C_in,
                    BLK_S=blk_s,
                    BLOCK_C=BLOCK_C_IN,
                    num_warps=4,
                )
        hist.copy_(in_buf[-2:])

        y_out = self._get_scratch(
            state, f"out_{T}_{H}_{W}_{C_out}", (T, H, W, C_out), x_in_ndhwc.device, x_in_ndhwc.dtype
        )
        out_anchor = state["out_1f"][key]
        BLOCK_C_OUT = triton.next_power_of_2(C_out)
        fill_from_anchor_kernel[(H * W,)](
            out_anchor,
            y_out,
            T_offset=0,
            T_fill=T,
            H=H,
            W=W,
            C=C_out,
            BLOCK_C=BLOCK_C_OUT,
            num_warps=4,
        )

        if blk_h is not None and blk_h.shape[0] > 0:
            tiles_in = gather_tiles(in_buf, blk_h, blk_w, blk_s, halo=halo)
            y_tiles = F.conv3d(tiles_in.permute(0, 4, 1, 2, 3), w_cl3d, conv_mod.bias, stride=1, padding=0)
            del tiles_in
            y_tiles_ndhwc = y_tiles.permute(0, 2, 3, 4, 1)
            if not y_tiles_ndhwc.is_contiguous():
                y_tiles_ndhwc = y_tiles_ndhwc.contiguous()
            del y_tiles

            if fuse_identity_skip is not None:
                scatter_add_identity_kernel[(blk_h.shape[0] * T * blk_s, blk_s)](
                    y_tiles_ndhwc,
                    fuse_identity_skip,
                    y_out,
                    blk_h,
                    blk_w,
                    T=T,
                    H=H,
                    W=W,
                    C=C_out,
                    BLK_S=blk_s,
                    BLOCK_C=BLOCK_C_OUT,
                    num_warps=4,
                )
            else:
                scatter_tiles(y_tiles_ndhwc, y_out, blk_h, blk_w, blk_s, t_offset=0)
            del y_tiles_ndhwc

        out_anchor.copy_(y_out[-1:])
        return y_out

    @torch.no_grad()
    def decode(
        self,
        z: torch.Tensor,
        tau: Optional[float] = None,
        gamma: Optional[float] = None,
        pan_bypass_ratio: Optional[float] = None,
        return_stats: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, List[float]]:
        """Decode latent tensor ``z`` of shape ``(B, C, T_lat, H_lat, W_lat)``."""
        if z.ndim != 5:
            raise ValueError(f"Expected 5D latent tensor (B, C, T, H, W), got shape {tuple(z.shape)}")
        if not z.is_cuda:
            raise ValueError("DeltaCanvasWanDecoder requires a CUDA tensor.")
        self._ensure_weights_synced(z.device, z.dtype)

        tau_val = self.config.tau if tau is None else tau
        gamma_val = self.config.gamma if gamma is None else gamma
        bypass_val = self.config.pan_bypass_ratio if pan_bypass_ratio is None else pan_bypass_ratio

        if z.shape[0] == 1:
            out, ratios = self._decode_single(z, tau_val, gamma_val, bypass_val)
            return (out, ratios) if return_stats else out

        batch_outs: List[torch.Tensor] = []
        all_ratios: List[float] = []
        for b_idx in range(z.shape[0]):
            out_b, ratios_b = self._decode_single(z[b_idx : b_idx + 1], tau_val, gamma_val, bypass_val)
            batch_outs.append(out_b)
            all_ratios.extend(ratios_b)
        out = torch.cat(batch_outs, dim=0)
        return (out, all_ratios) if return_stats else out

    def _decode_single(
        self,
        z: torch.Tensor,
        tau: float,
        gamma: float,
        pan_bypass_ratio: float,
    ) -> Tuple[torch.Tensor, List[float]]:
        self.vae.clear_cache()
        x_all = self.vae.post_quant_conv(z)
        T_lat = x_all.shape[2]
        patch_size = getattr(getattr(self.vae, "config", None), "patch_size", 1) or 1
        blk_lat = max(1, self.config.block_size // patch_size) if patch_size > 1 else self.config.block_size

        state: Dict[str, dict] = {"hist_2f": {}, "out_1f": {}, "scratch": {}}
        active_ratios: List[float] = []
        outputs: List[torch.Tensor] = []

        x0 = x_all[:, :, 0:1, :, :]
        h_l, w_l = x0.shape[3], x0.shape[4]
        hb = math.ceil(h_l / blk_lat)
        wb = math.ceil(w_l / blk_lat)
        pad_h = hb * blk_lat - h_l
        pad_w = wb * blk_lat - w_l

        anchor = x0.detach().float().clone()
        energy = torch.zeros(1, 1, 1, hb, wb, device=z.device)
        active_ratios.append(1.0)

        def run_dense_prefix(x_chunk: torch.Tensor, first_chunk: bool) -> torch.Tensor:
            feat_cache = self.vae._feat_map
            feat_idx = self.vae._conv_idx
            feat_idx[0] = 0
            idx = feat_idx[0]
            cache_x = x_chunk[:, :, -2:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat([feat_cache[idx][:, :, -1:, :, :], cache_x], dim=2)
            h_cur = self.dec.conv_in(x_chunk, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
            h_cur = self.dec.mid_block(h_cur, feat_cache=feat_cache, feat_idx=feat_idx)
            h_cur = self.dec.up_blocks[0](
                h_cur, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk
            )
            return h_cur

        # Chunk 0 (first_chunk=True, T=1): exact dense initialization of causal state
        h = run_dense_prefix(x0, first_chunk=True)
        for ub_idx in range(1, len(self.dec.up_blocks)):
            ub = self.dec.up_blocks[ub_idx]
            avg_sc = getattr(ub, "avg_shortcut", None)
            ub_in_0 = h.clone() if avg_sc is not None else None

            for r_idx, res in enumerate(ub.resnets):
                prefix = f"up{ub_idx}.r{r_idx}"
                has_sc = isinstance(res.conv_shortcut, nn.Conv3d)
                shortcut = res.conv_shortcut(h)

                x1 = res.nonlinearity(res.norm1(h))
                x1_nd = x1[0].permute(1, 2, 3, 0).contiguous()
                state["hist_2f"][f"{prefix}.c1"] = torch.cat([torch.zeros_like(x1_nd), x1_nd], dim=0)
                x1 = res.conv1(x1, None)
                state["out_1f"][f"{prefix}.c1"] = x1[0].permute(1, 2, 3, 0).contiguous()

                x2 = res.nonlinearity(res.norm2(x1))
                x2_nd = x2[0].permute(1, 2, 3, 0).contiguous()
                state["hist_2f"][f"{prefix}.c2"] = torch.cat([torch.zeros_like(x2_nd), x2_nd], dim=0)
                x2 = res.conv2(x2, None)
                h = x2 + shortcut
                if not has_sc:
                    state["out_1f"][f"{prefix}.c2"] = h[0].permute(1, 2, 3, 0).contiguous()
                else:
                    state["out_1f"][f"{prefix}.c2"] = x2[0].permute(1, 2, 3, 0).contiguous()
                    state["out_1f"][f"{prefix}.res"] = h[0].permute(1, 2, 3, 0).contiguous()

            up, _ = _get_upsampler(ub, ub_idx)
            if up is not None:
                if getattr(up, "time_conv", None) is not None:
                    _, cc, _, hh, ww = h.shape
                    state["hist_2f"][f"up{ub_idx}.tc"] = torch.zeros(
                        (2, hh, ww, cc), device=z.device, dtype=z.dtype
                    )
                    state["out_1f"][f"up{ub_idx}.tc"] = torch.zeros(
                        (1, hh, ww, cc * 2), device=z.device, dtype=z.dtype
                    )
                b, c, t, hh, ww = h.shape
                h2d = up.resample(h.permute(0, 2, 1, 3, 4).reshape(b * t, c, hh, ww))
                h = h2d.view(b, t, h2d.shape[1], h2d.shape[2], h2d.shape[3]).permute(0, 2, 1, 3, 4)

            if avg_sc is not None and ub_in_0 is not None:
                h = h + _call_avg_shortcut(avg_sc, ub_in_0, first_chunk=True)

            if up is not None:
                state["out_1f"][f"up{ub_idx}.up2d"] = h[0].permute(1, 2, 3, 0).contiguous()

        h_norm = self.dec.nonlinearity(self.dec.norm_out(h))
        hn_nd = h_norm[0].permute(1, 2, 3, 0).contiguous()
        state["hist_2f"]["conv_out"] = torch.cat([torch.zeros_like(hn_nd), hn_nd], dim=0)
        out0 = self.dec.conv_out(h_norm, None)
        state["out_1f"]["conv_out"] = out0[0].permute(1, 2, 3, 0).contiguous()
        outputs.append(out0.clone())
        del h, h_norm, hn_nd, out0

        # Chunks 1 .. T_lat - 1
        for c_idx in range(1, T_lat):
            x_chunk = x_all[:, :, c_idx : c_idx + 1, :, :]
            if tau < 0:
                mask = torch.ones((hb, wb), dtype=torch.bool, device=z.device)
                active_frac = 1.0
                is_sparse = True
            else:
                cur = x_chunk.detach().float()
                delta = (cur - anchor).abs().mean(dim=1, keepdim=True)
                scale = cur.abs().mean().clamp(min=1e-4)
                delta_norm = delta / scale
                if pad_h > 0 or pad_w > 0:
                    delta_norm = F.pad(delta_norm, (0, pad_w, 0, pad_h), mode="replicate")
                blk_delta = F.avg_pool2d(
                    delta_norm.squeeze(2), kernel_size=blk_lat, stride=blk_lat
                ).unsqueeze(2)
                energy = torch.maximum(blk_delta, gamma * energy)
                mask_5d = energy > tau
                active_frac = mask_5d.float().mean().item()
                if active_frac >= pan_bypass_ratio:
                    mask = torch.ones((hb, wb), dtype=torch.bool, device=z.device)
                    active_frac = 1.0
                    is_sparse = False
                else:
                    mask = mask_5d[0, 0, 0]
                    is_sparse = True
                mask_px = F.interpolate(
                    mask.float()[None, None], size=(hb * blk_lat, wb * blk_lat), mode="nearest"
                )
                mask_px = mask_px[:, :, :h_l, :w_l].unsqueeze(2).bool()
                anchor = torch.where(mask_px, cur, anchor)

            active_ratios.append(active_frac)
            if is_sparse:
                act_coords = mask.nonzero(as_tuple=False)
                blk_h = act_coords[:, 0].to(torch.int32).contiguous()
                blk_w = act_coords[:, 1].to(torch.int32).contiguous()
            else:
                blk_h = blk_w = None

            h_ndhwc = run_dense_prefix(x_chunk, first_chunk=False)[0].permute(1, 2, 3, 0).contiguous()
            # Spatial scale factor from latent to up_blocks[1] (always 2x when up_blocks[0] has upsampler)
            blk_s = blk_lat * (h_ndhwc.shape[1] // h_l)

            for ub_idx in range(1, len(self.dec.up_blocks)):
                ub = self.dec.up_blocks[ub_idx]
                avg_sc = getattr(ub, "avg_shortcut", None)
                ub_in_ncthw = h_ndhwc.permute(3, 0, 1, 2).unsqueeze(0).clone() if avg_sc is not None else None

                for r_idx, res in enumerate(ub.resnets):
                    prefix = f"up{ub_idx}.r{r_idx}"
                    has_sc = isinstance(res.conv_shortcut, nn.Conv3d)

                    if is_sparse:
                        h_skip = self._get_scratch(
                            state, f"skip_{h_ndhwc.shape}", h_ndhwc.shape, h_ndhwc.device, h_ndhwc.dtype
                        )
                        h_skip.copy_(h_ndhwc)
                    else:
                        h_skip = h_ndhwc

                    x1 = self._run_causal_conv3d(
                        f"{prefix}.c1",
                        h_skip,
                        f"up_blocks.{ub_idx}.resnets.{r_idx}.norm1",
                        res.conv1,
                        self.w_cl3d[f"up_blocks.{ub_idx}.resnets.{r_idx}.conv1"],
                        blk_s,
                        is_sparse,
                        blk_h,
                        blk_w,
                        state,
                    )
                    if not has_sc:
                        h_ndhwc = self._run_causal_conv3d(
                            f"{prefix}.c2",
                            x1,
                            f"up_blocks.{ub_idx}.resnets.{r_idx}.norm2",
                            res.conv2,
                            self.w_cl3d[f"up_blocks.{ub_idx}.resnets.{r_idx}.conv2"],
                            blk_s,
                            is_sparse,
                            blk_h,
                            blk_w,
                            state,
                            fuse_identity_skip=h_skip,
                        )
                    else:
                        x2 = self._run_causal_conv3d(
                            f"{prefix}.c2",
                            x1,
                            f"up_blocks.{ub_idx}.resnets.{r_idx}.norm2",
                            res.conv2,
                            self.w_cl3d[f"up_blocks.{ub_idx}.resnets.{r_idx}.conv2"],
                            blk_s,
                            is_sparse,
                            blk_h,
                            blk_w,
                            state,
                        )
                        T_r, H_r, W_r, C_r = x2.shape
                        w_sc = self.w_cl3d[f"up_blocks.{ub_idx}.resnets.{r_idx}.conv_shortcut"]
                        if not is_sparse:
                            sc = F.conv3d(
                                h_skip.permute(3, 0, 1, 2).unsqueeze(0), w_sc, res.conv_shortcut.bias
                            )[0].permute(1, 2, 3, 0)
                            res_buf = x2.add_(sc)
                        else:
                            res_buf = self._get_scratch(
                                state, f"res_{T_r}_{H_r}_{W_r}_{C_r}", (T_r, H_r, W_r, C_r), x2.device, x2.dtype
                            )
                            fill_from_anchor_kernel[(H_r * W_r,)](
                                state["out_1f"][f"{prefix}.res"],
                                res_buf,
                                T_offset=0,
                                T_fill=T_r,
                                H=H_r,
                                W=W_r,
                                C=C_r,
                                BLOCK_C=triton.next_power_of_2(C_r),
                                num_warps=4,
                            )
                            if blk_h is not None and blk_h.shape[0] > 0:
                                t_x2 = gather_tiles(x2, blk_h, blk_w, blk_s, halo=0)
                                t_h = gather_tiles(h_skip, blk_h, blk_w, blk_s, halo=0)
                                t_sc = F.conv3d(
                                    t_h.permute(0, 4, 1, 2, 3), w_sc, res.conv_shortcut.bias
                                ).permute(0, 2, 3, 4, 1).contiguous()
                                del t_h
                                scatter_tiles((t_x2 + t_sc).contiguous(), res_buf, blk_h, blk_w, blk_s)
                                del t_x2, t_sc
                        state["out_1f"][f"{prefix}.res"].copy_(res_buf[-1:])
                        h_ndhwc = res_buf

                up, up_key = _get_upsampler(ub, ub_idx)
                if up is not None and up_key is not None:
                    if getattr(up, "time_conv", None) is not None:
                        tc_out = self._run_causal_conv3d(
                            f"up{ub_idx}.tc",
                            h_ndhwc,
                            None,
                            up.time_conv,
                            self.w_cl3d[f"{up_key}.time_conv"],
                            blk_s,
                            is_sparse,
                            blk_h,
                            blk_w,
                            state,
                            is_time_conv=True,
                        )
                        T_tc, H_tc, W_tc, C2 = tc_out.shape
                        C_half = C2 // 2
                        tc_ncthw = tc_out.permute(3, 0, 1, 2).reshape(2, C_half, T_tc, H_tc, W_tc)
                        h_ndhwc = (
                            torch.stack((tc_ncthw[0], tc_ncthw[1]), dim=2)
                            .reshape(C_half, T_tc * 2, H_tc, W_tc)
                            .permute(1, 2, 3, 0)
                            .contiguous()
                        )
                        del tc_ncthw

                    conv2d = up.resample[1]
                    w_2d = self.w_cl2d[f"{up_key}.resample.1"]
                    T_u, H_u, W_u, _ = h_ndhwc.shape
                    H_n, W_n, C_n = H_u * 2, W_u * 2, conv2d.out_channels
                    blk_s_next = blk_s * 2

                    sc_up_nd = None
                    if avg_sc is not None and ub_in_ncthw is not None:
                        sc_up_nd = _call_avg_shortcut(avg_sc, ub_in_ncthw, first_chunk=False)[0].permute(1, 2, 3, 0).contiguous()
                        del ub_in_ncthw

                    if not is_sparse:
                        h2d = h_ndhwc.permute(0, 3, 1, 2)
                        h2d_up = F.interpolate(h2d, scale_factor=(2.0, 2.0), mode="nearest-exact")
                        y2d = F.conv2d(
                            h2d_up.to(memory_format=torch.channels_last), w_2d, conv2d.bias, padding=1
                        )
                        u_buf = y2d.permute(0, 2, 3, 1)
                        if not u_buf.is_contiguous():
                            u_buf = u_buf.contiguous()
                        if sc_up_nd is not None:
                            u_buf = u_buf.add_(sc_up_nd)
                        del h2d, h2d_up, y2d
                    else:
                        u_buf = self._get_scratch(
                            state,
                            f"up2d_{T_u}_{H_n}_{W_n}_{C_n}",
                            (T_u, H_n, W_n, C_n),
                            h_ndhwc.device,
                            h_ndhwc.dtype,
                        )
                        fill_from_anchor_kernel[(H_n * W_n,)](
                            state["out_1f"][f"up{ub_idx}.up2d"],
                            u_buf,
                            T_offset=0,
                            T_fill=T_u,
                            H=H_n,
                            W=W_n,
                            C=C_n,
                            BLOCK_C=triton.next_power_of_2(C_n),
                            num_warps=4,
                        )
                        if blk_h is not None and blk_h.shape[0] > 0:
                            t_u = gather_tiles(h_ndhwc, blk_h, blk_w, blk_s, halo=1)
                            n_a, tt, pp, _, cc = t_u.shape
                            t_2d = t_u.reshape(n_a * tt, pp, pp, cc).permute(0, 3, 1, 2)
                            t_up = F.interpolate(t_2d, scale_factor=(2.0, 2.0), mode="nearest-exact")
                            t_up = t_up[:, :, 1:-1, 1:-1].contiguous(memory_format=torch.channels_last)
                            y_2d = F.conv2d(t_up, w_2d, conv2d.bias, padding=0)
                            y_nd = (
                                y_2d.permute(0, 2, 3, 1)
                                .reshape(n_a, tt, blk_s_next, blk_s_next, C_n)
                                .contiguous()
                            )
                            if sc_up_nd is not None:
                                scatter_add_identity_kernel[(n_a * tt * blk_s_next, blk_s_next)](
                                    y_nd,
                                    sc_up_nd,
                                    u_buf,
                                    blk_h,
                                    blk_w,
                                    T=tt,
                                    H=H_n,
                                    W=W_n,
                                    C=C_n,
                                    BLK_S=blk_s_next,
                                    BLOCK_C=triton.next_power_of_2(C_n),
                                    num_warps=4,
                                )
                            else:
                                scatter_tiles(y_nd, u_buf, blk_h, blk_w, blk_s_next)
                            del t_u, t_2d, t_up, y_2d, y_nd
                    if sc_up_nd is not None:
                        del sc_up_nd
                    state["out_1f"][f"up{ub_idx}.up2d"].copy_(u_buf[-1:])
                    h_ndhwc = u_buf
                    blk_s = blk_s_next

            out_ndhwc = self._run_causal_conv3d(
                "conv_out",
                h_ndhwc,
                "norm_out",
                self.dec.conv_out,
                self.w_cl3d["conv_out"],
                blk_s,
                is_sparse,
                blk_h,
                blk_w,
                state,
            )
            outputs.append(out_ndhwc.permute(3, 0, 1, 2).unsqueeze(0).clone())

        state["scratch"].clear()
        state["hist_2f"].clear()
        state["out_1f"].clear()
        self.vae.clear_cache()

        out_full = torch.cat(outputs, dim=2)
        out_full = _unpatchify_if_needed(out_full, self.vae)
        return out_full, active_ratios
