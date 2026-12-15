"""DeltaCanvas-Edit: Explicit-mask block-sparse 3D Causal Conv VAE decoder.

Supports both Wan 2.1 (`WanUpBlock`, 16-ch) and Wan 2.2 (`WanResidualUpBlock`
with `DupUp3D` + `patch_size=2`, 48-ch) ``diffusers.AutoencoderKLWan`` models.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton

from .decoder import _call_avg_shortcut, _get_upsampler, _unpatchify_if_needed
from .kernels import (
    copy_active_to_buf_kernel,
    gather_tiles,
    scatter_add_identity_kernel,
    scatter_tiles,
    sparse_rmsnorm_silu_scatter,
)


class DeltaCanvasEditDecoder:
    """Training-free masked sparse decoder for AutoencoderKLWan (Wan 2.1 / Wan 2.2)."""

    def __init__(self, vae_model: nn.Module, block_size_lat: int = 4) -> None:
        self.vae = vae_model
        self.dec = vae_model.decoder
        self.block_size_lat = block_size_lat
        self.w_cl3d: Dict[str, torch.Tensor] = {}
        self.w_cl2d: Dict[str, torch.Tensor] = {}
        self.norm_params: Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor], float]] = {}
        self._cached_device: Optional[torch.device] = None
        self._cached_dtype: Optional[torch.dtype] = None
        self.refresh_weights()

    def refresh_weights(self) -> None:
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
    def _get_zero_buf(
        state: dict,
        name: str,
        shape: Tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        buf = state["scratch"].get(name)
        if buf is None or buf.shape != shape or buf.dtype != dtype or buf.device != device:
            buf = torch.zeros(shape, device=device, dtype=dtype)
            state["scratch"][name] = buf
        else:
            buf.zero_()
        return buf

    def _run_masked_conv3d(
        self,
        key: str,
        x_in_ndhwc: torch.Tensor,
        norm_key: Optional[str],
        conv_mod: nn.Conv3d,
        w_cl3d: torch.Tensor,
        blk_s: int,
        blk_h: torch.Tensor,
        blk_w: torch.Tensor,
        state: dict,
        first_chunk: bool,
        is_time_conv: bool = False,
        fuse_identity_skip: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        T, H, W, C_in = x_in_ndhwc.shape
        C_out = conv_mod.out_channels
        halo = 0 if is_time_conv else 1
        n_act = blk_h.shape[0]

        in_buf = self._get_zero_buf(
            state, f"in_{T}_{H}_{W}_{C_in}", (2 + T, H, W, C_in), x_in_ndhwc.device, x_in_ndhwc.dtype
        )
        hist = state["hist_2f"].get(key)
        if first_chunk or hist is None:
            in_buf[0:2].zero_()
            hist = torch.zeros((2, H, W, C_in), device=x_in_ndhwc.device, dtype=x_in_ndhwc.dtype)
            state["hist_2f"][key] = hist
        else:
            in_buf[0:2].copy_(hist)

        BLOCK_C_IN = triton.next_power_of_2(C_in)
        if n_act > 0:
            if norm_key is not None:
                g, b, sc = self.norm_params[norm_key]
                sparse_rmsnorm_silu_scatter(x_in_ndhwc, g, b, sc, in_buf, blk_h, blk_w, blk_s)
            else:
                copy_active_to_buf_kernel[(n_act * T * blk_s, blk_s)](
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

        y_out = self._get_zero_buf(
            state, f"out_{T}_{H}_{W}_{C_out}", (T, H, W, C_out), x_in_ndhwc.device, x_in_ndhwc.dtype
        )
        if n_act > 0:
            tiles_in = gather_tiles(in_buf, blk_h, blk_w, blk_s, halo=halo)
            y_tiles = F.conv3d(tiles_in.permute(0, 4, 1, 2, 3), w_cl3d, conv_mod.bias, stride=1, padding=0)
            del tiles_in
            y_tiles_nd = y_tiles.permute(0, 2, 3, 4, 1)
            if not y_tiles_nd.is_contiguous():
                y_tiles_nd = y_tiles_nd.contiguous()
            del y_tiles

            if fuse_identity_skip is not None:
                scatter_add_identity_kernel[(n_act * T * blk_s, blk_s)](
                    y_tiles_nd,
                    fuse_identity_skip,
                    y_out,
                    blk_h,
                    blk_w,
                    T=T,
                    H=H,
                    W=W,
                    C=C_out,
                    BLK_S=blk_s,
                    BLOCK_C=triton.next_power_of_2(C_out),
                    num_warps=4,
                )
            else:
                scatter_tiles(y_tiles_nd, y_out, blk_h, blk_w, blk_s, t_offset=0)
            del y_tiles_nd
        return y_out

    @torch.no_grad()
    def decode_masked(
        self,
        z_edit: torch.Tensor,
        source_video: torch.Tensor,
        mask_lat: torch.Tensor,
        halo_blocks: int = 1,
        return_stats: bool = False,
        alpha_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, float]:
        if z_edit.ndim != 5:
            raise ValueError(f"Expected 5D z_edit (B, C, T, H, W), got {tuple(z_edit.shape)}")
        if not z_edit.is_cuda:
            raise ValueError("DeltaCanvasEditDecoder requires CUDA tensors.")
        self._ensure_weights_synced(z_edit.device, z_edit.dtype)

        if z_edit.shape[0] == 1:
            out, act_frac = self._decode_masked_single(
                z_edit, source_video, mask_lat, halo_blocks, alpha_mask=alpha_mask
            )
            return (out, act_frac) if return_stats else out

        outs: List[torch.Tensor] = []
        fracs: List[float] = []
        for b_idx in range(z_edit.shape[0]):
            am_b = alpha_mask[b_idx : b_idx + 1] if (alpha_mask is not None and alpha_mask.ndim == 5) else alpha_mask
            out_b, frac_b = self._decode_masked_single(
                z_edit[b_idx : b_idx + 1], source_video[b_idx : b_idx + 1], mask_lat, halo_blocks, alpha_mask=am_b
            )
            outs.append(out_b)
            fracs.append(frac_b)
        out = torch.cat(outs, dim=0)
        return (out, sum(fracs) / len(fracs)) if return_stats else out

    def _decode_masked_single(
        self,
        z_edit: torch.Tensor,
        source_video: torch.Tensor,
        mask_lat: torch.Tensor,
        halo_blocks: int,
        alpha_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        self.vae.clear_cache()
        x_all = self.vae.post_quant_conv(z_edit)
        T_lat = x_all.shape[2]
        patch_size = getattr(getattr(self.vae, "config", None), "patch_size", 1) or 1
        blk_lat = max(1, self.block_size_lat // patch_size) if patch_size > 1 else self.block_size_lat

        h_l, w_l = x_all.shape[3], x_all.shape[4]
        hb, wb = math.ceil(h_l / blk_lat), math.ceil(w_l / blk_lat)
        pad_h, pad_w = hb * blk_lat - h_l, wb * blk_lat - w_l

        mask_bool = mask_lat.to(device=z_edit.device) > 0.5
        if mask_bool.ndim == 2:
            mask_seq = mask_bool.unsqueeze(0).expand(T_lat, -1, -1)
        elif mask_bool.ndim == 3 and mask_bool.shape[0] == T_lat:
            mask_seq = mask_bool
        else:
            raise ValueError(
                f"mask_lat must have shape ({h_l}, {w_l}) or ({T_lat}, {h_l}, {w_l}), got {tuple(mask_lat.shape)}"
            )

        act_masks_blk: List[torch.Tensor] = []
        for c_idx in range(T_lat):
            m_union = mask_seq[c_idx]
            if c_idx + 1 < T_lat:
                m_union = m_union | mask_seq[c_idx + 1]
            m_f = m_union.float()[None, None]
            if pad_h > 0 or pad_w > 0:
                m_f = F.pad(m_f, (0, pad_w, 0, pad_h), value=0.0)
            m_blk = (F.max_pool2d(m_f, kernel_size=blk_lat, stride=blk_lat) > 0.5).float()
            if halo_blocks > 0:
                k = 2 * halo_blocks + 1
                m_act = F.max_pool2d(m_blk, kernel_size=k, stride=1, padding=halo_blocks)[0, 0] > 0.5
            else:
                m_act = m_blk[0, 0] > 0.5
            act_masks_blk.append(m_act)

        state: Dict[str, dict] = {"hist_2f": {}, "scratch": {}}
        outputs: List[torch.Tensor] = []
        active_fracs: List[float] = []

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

        for c_idx in range(T_lat):
            first_chunk = c_idx == 0
            m_act = act_masks_blk[c_idx]
            active_fracs.append(m_act.float().mean().item())
            act_coords = m_act.nonzero(as_tuple=False)
            blk_h = act_coords[:, 0].to(torch.int32).contiguous()
            blk_w = act_coords[:, 1].to(torch.int32).contiguous()

            x_chunk = x_all[:, :, c_idx : c_idx + 1, :, :]
            h_ndhwc = run_dense_prefix(x_chunk, first_chunk=first_chunk)[0].permute(1, 2, 3, 0).contiguous()
            blk_s = blk_lat * (h_ndhwc.shape[1] // h_l)

            for ub_idx in range(1, len(self.dec.up_blocks)):
                ub = self.dec.up_blocks[ub_idx]
                avg_sc = getattr(ub, "avg_shortcut", None)
                ub_in_ncthw = h_ndhwc.permute(3, 0, 1, 2).unsqueeze(0).clone() if avg_sc is not None else None

                for r_idx, res in enumerate(ub.resnets):
                    prefix = f"up{ub_idx}.r{r_idx}"
                    has_sc = isinstance(res.conv_shortcut, nn.Conv3d)

                    h_skip = self._get_zero_buf(
                        state, f"skip_{h_ndhwc.shape}", h_ndhwc.shape, h_ndhwc.device, h_ndhwc.dtype
                    )
                    h_skip.copy_(h_ndhwc)

                    x1 = self._run_masked_conv3d(
                        f"{prefix}.c1",
                        h_skip,
                        f"up_blocks.{ub_idx}.resnets.{r_idx}.norm1",
                        res.conv1,
                        self.w_cl3d[f"up_blocks.{ub_idx}.resnets.{r_idx}.conv1"],
                        blk_s,
                        blk_h,
                        blk_w,
                        state,
                        first_chunk=first_chunk,
                    )
                    if not has_sc:
                        h_ndhwc = self._run_masked_conv3d(
                            f"{prefix}.c2",
                            x1,
                            f"up_blocks.{ub_idx}.resnets.{r_idx}.norm2",
                            res.conv2,
                            self.w_cl3d[f"up_blocks.{ub_idx}.resnets.{r_idx}.conv2"],
                            blk_s,
                            blk_h,
                            blk_w,
                            state,
                            first_chunk=first_chunk,
                            fuse_identity_skip=h_skip,
                        )
                    else:
                        x2 = self._run_masked_conv3d(
                            f"{prefix}.c2",
                            x1,
                            f"up_blocks.{ub_idx}.resnets.{r_idx}.norm2",
                            res.conv2,
                            self.w_cl3d[f"up_blocks.{ub_idx}.resnets.{r_idx}.conv2"],
                            blk_s,
                            blk_h,
                            blk_w,
                            state,
                            first_chunk=first_chunk,
                        )
                        T_r, H_r, W_r, C_r = x2.shape
                        res_buf = self._get_zero_buf(
                            state, f"res_{T_r}_{H_r}_{W_r}_{C_r}", (T_r, H_r, W_r, C_r), x2.device, x2.dtype
                        )
                        w_sc = self.w_cl3d[f"up_blocks.{ub_idx}.resnets.{r_idx}.conv_shortcut"]
                        if blk_h.shape[0] > 0:
                            t_x2 = gather_tiles(x2, blk_h, blk_w, blk_s, halo=0)
                            t_h = gather_tiles(h_skip, blk_h, blk_w, blk_s, halo=0)
                            t_sc = F.conv3d(
                                t_h.permute(0, 4, 1, 2, 3), w_sc, res.conv_shortcut.bias
                            ).permute(0, 2, 3, 4, 1).contiguous()
                            scatter_tiles((t_x2 + t_sc).contiguous(), res_buf, blk_h, blk_w, blk_s)
                            del t_x2, t_h, t_sc
                        h_ndhwc = res_buf

                up, up_key = _get_upsampler(ub, ub_idx)
                if up is not None and up_key is not None:
                    if getattr(up, "time_conv", None) is not None and not first_chunk:
                        tc_out = self._run_masked_conv3d(
                            f"up{ub_idx}.tc",
                            h_ndhwc,
                            None,
                            up.time_conv,
                            self.w_cl3d[f"{up_key}.time_conv"],
                            blk_s,
                            blk_h,
                            blk_w,
                            state,
                            first_chunk=False,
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
                    elif getattr(up, "time_conv", None) is not None and first_chunk:
                        _, H_tc, W_tc, C_tc = h_ndhwc.shape
                        state["hist_2f"][f"up{ub_idx}.tc"] = torch.zeros(
                            (2, H_tc, W_tc, C_tc), device=z_edit.device, dtype=z_edit.dtype
                        )

                    conv2d = up.resample[1]
                    w_2d = self.w_cl2d[f"{up_key}.resample.1"]
                    T_u, H_u, W_u, _ = h_ndhwc.shape
                    H_n, W_n, C_n = H_u * 2, W_u * 2, conv2d.out_channels
                    blk_s_next = blk_s * 2
                    u_buf = self._get_zero_buf(
                        state,
                        f"up2d_{T_u}_{H_n}_{W_n}_{C_n}",
                        (T_u, H_n, W_n, C_n),
                        h_ndhwc.device,
                        h_ndhwc.dtype,
                    )

                    sc_up_nd = None
                    if avg_sc is not None and ub_in_ncthw is not None:
                        sc_up_nd = _call_avg_shortcut(avg_sc, ub_in_ncthw, first_chunk=first_chunk)[0].permute(1, 2, 3, 0).contiguous()
                        del ub_in_ncthw

                    if blk_h.shape[0] > 0:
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
                    h_ndhwc = u_buf
                    blk_s = blk_s_next

            out_ndhwc = self._run_masked_conv3d(
                "conv_out",
                h_ndhwc,
                "norm_out",
                self.dec.conv_out,
                self.w_cl3d["conv_out"],
                blk_s,
                blk_h,
                blk_w,
                state,
                first_chunk=first_chunk,
            )
            outputs.append(out_ndhwc.permute(3, 0, 1, 2).unsqueeze(0).clone())

        decoded_sparse = _unpatchify_if_needed(torch.cat(outputs, dim=2), self.vae)

        H_rgb, W_rgb = decoded_sparse.shape[3], decoded_sparse.shape[4]
        m_rgb_chunks = []
        for c_idx in range(T_lat):
            m_c = F.interpolate(mask_seq[c_idx].float()[None, None], size=(H_rgb, W_rgb), mode="nearest")[0, 0]
            reps = 1 if c_idx == 0 else 4
            m_rgb_chunks.append(m_c.unsqueeze(0).expand(reps, -1, -1))
        src_video = source_video.to(device=decoded_sparse.device, dtype=decoded_sparse.dtype)
        if alpha_mask is not None:
            a = alpha_mask.to(device=decoded_sparse.device, dtype=decoded_sparse.dtype).clamp(0.0, 1.0)
            while a.ndim < 5:
                a = a.unsqueeze(0)
            composited = decoded_sparse * a + src_video * (1.0 - a)
        else:
            mask_rgb_seq = torch.cat(m_rgb_chunks, dim=0)
            composited = torch.where(mask_rgb_seq[None, None] > 0.5, decoded_sparse, src_video)

        state["scratch"].clear()
        state["hist_2f"].clear()
        self.vae.clear_cache()
        return composited, sum(active_fracs) / max(len(active_fracs), 1)
