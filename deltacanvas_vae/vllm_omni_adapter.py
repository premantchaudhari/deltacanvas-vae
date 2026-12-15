"""Adapter for vLLM-Omni's Wan VAE Decoder Fast Path registry."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .config import DeltaCanvasConfig, resolve_config
from .decoder import DeltaCanvasWanDecoder
from .edit_decoder import DeltaCanvasEditDecoder


class DeltaCanvasWanFastPath:
    """Drop-in fast-path backend compatible with vLLM-Omni Wan VAE decoder hooks.

    Supports both:
      - ``decode(latents)``: Automatic temporal delta sparse decoding.
      - ``decode_masked(z_edit, source_video, mask_lat)``: Bit-exact masked sparse decoding
        for VACE, lip-sync, and video inpainting on any camera motion.
    """

    name: str = "deltacanvas_vae"

    def __init__(self, vae: nn.Module, config: Optional[DeltaCanvasConfig] = None) -> None:
        self.config = config or DeltaCanvasConfig()
        self.engine = DeltaCanvasWanDecoder(vae, config=self.config)
        self.edit_engine = DeltaCanvasEditDecoder(vae, block_size_lat=self.config.block_size)
        self.last_skip_ratio: float = 0.0

    @classmethod
    def from_vae(
        cls,
        vae: nn.Module,
        preset: str = "balanced",
        tau: Optional[float] = None,
        gamma: Optional[float] = None,
        pan_bypass_ratio: Optional[float] = None,
    ) -> "DeltaCanvasWanFastPath":
        cfg = resolve_config(
            preset=preset,
            tau=tau,
            gamma=gamma,
            pan_bypass_ratio=pan_bypass_ratio,
        )
        return cls(vae=vae, config=cfg)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode Wan 2.1 / Wan 2.2 latents (B, C, T, H, W) -> RGB video tensor."""
        out, active_ratios = self.engine.decode(latents, return_stats=True)
        self.last_skip_ratio = 1.0 - (sum(active_ratios) / max(len(active_ratios), 1))
        return out

    @torch.no_grad()
    def decode_masked(
        self,
        z_edit: torch.Tensor,
        source_video: torch.Tensor,
        mask_lat: torch.Tensor,
        halo_blocks: int = 1,
    ) -> torch.Tensor:
        """Decode only the masked region of ``z_edit`` and composite onto ``source_video``."""
        out, act_frac = self.edit_engine.decode_masked(
            z_edit, source_video, mask_lat, halo_blocks=halo_blocks, return_stats=True
        )
        self.last_skip_ratio = 1.0 - act_frac
        return out

    def __call__(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decode(latents)
