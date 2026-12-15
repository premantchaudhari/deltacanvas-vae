"""One-line diffusers APIs for DeltaCanvas-VAE (Temporal Delta + Masked Edit)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .config import DeltaCanvasConfig, resolve_config
from .decoder import DeltaCanvasWanDecoder
from .edit_decoder import DeltaCanvasEditDecoder


def enable_deltacanvas(
    vae: nn.Module,
    tau: Optional[float] = None,
    gamma: Optional[float] = None,
    pan_bypass_ratio: Optional[float] = None,
    block_size: Optional[int] = None,
    preset: Optional[str] = None,
) -> nn.Module:
    """Enable DeltaCanvas-VAE temporal sparse decoding on an ``AutoencoderKLWan`` instance."""
    cfg: DeltaCanvasConfig = resolve_config(
        preset=preset,
        tau=tau,
        gamma=gamma,
        pan_bypass_ratio=pan_bypass_ratio,
        block_size=block_size,
    )

    if not hasattr(vae, "_deltacanvas_orig_decode"):
        vae._deltacanvas_orig_decode = vae._decode  # type: ignore[attr-defined]

    engine = DeltaCanvasWanDecoder(vae, config=cfg)
    vae._deltacanvas_engine = engine  # type: ignore[attr-defined]
    vae._deltacanvas_config = cfg  # type: ignore[attr-defined]
    vae._deltacanvas_last_active_ratios = []  # type: ignore[attr-defined]

    def _patched_decode(z: torch.Tensor, return_dict: bool = True):
        if (
            not z.is_cuda
            or getattr(vae, "use_tiling", False)
            or z.ndim != 5
            or z.shape[3] < 4
            or z.shape[4] < 4
        ):
            return vae._deltacanvas_orig_decode(z, return_dict=return_dict)  # type: ignore[attr-defined]

        dec, ratios = engine.decode(z, return_stats=True)
        vae._deltacanvas_last_active_ratios = ratios  # type: ignore[attr-defined]
        if not return_dict:
            return (dec,)
        from diffusers.models.autoencoders.vae import DecoderOutput

        return DecoderOutput(sample=dec)

    vae._decode = _patched_decode  # type: ignore[method-assign]
    return vae


def disable_deltacanvas(vae: nn.Module) -> nn.Module:
    """Restore the original ``AutoencoderKLWan._decode`` method."""
    if hasattr(vae, "_deltacanvas_orig_decode"):
        vae._decode = vae._deltacanvas_orig_decode  # type: ignore[method-assign,attr-defined]
        delattr(vae, "_deltacanvas_orig_decode")
    if hasattr(vae, "_deltacanvas_engine"):
        delattr(vae, "_deltacanvas_engine")
    if hasattr(vae, "_deltacanvas_config"):
        delattr(vae, "_deltacanvas_config")
    return vae


def decode_masked(
    vae: nn.Module,
    z_edit: torch.Tensor,
    source_video: torch.Tensor,
    mask_lat: torch.Tensor,
    halo_blocks: int = 1,
    block_size: int = 4,
    alpha_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Decode only the masked region of ``z_edit`` and composite onto ``source_video``.

    Caches the ``DeltaCanvasEditDecoder`` on ``vae`` for zero-overhead repeated calls.
    Supports both static ``(H_lat, W_lat)`` and moving ``(T_lat, H_lat, W_lat)`` masks,
    plus an optional full-resolution feathered ``alpha_mask`` in ``[0, 1]``.
    """
    engine: Optional[DeltaCanvasEditDecoder] = getattr(vae, "_deltacanvas_edit_engine", None)
    if engine is None or engine.block_size_lat != block_size:
        engine = DeltaCanvasEditDecoder(vae, block_size_lat=block_size)
        vae._deltacanvas_edit_engine = engine  # type: ignore[attr-defined]
    return engine.decode_masked(
        z_edit, source_video, mask_lat, halo_blocks=halo_blocks, alpha_mask=alpha_mask
    )
