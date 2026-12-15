"""Configuration and quality/speed presets for DeltaCanvas-VAE."""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class DeltaCanvasConfig:
    """Configuration for DeltaCanvas-VAE sparse causal 3D decoding.

    Attributes:
        tau: Latent delta threshold for activating a spatial block.
            Lower values preserve more subtle motion; higher values skip more static blocks.
            Set ``tau < 0`` to force 0% skip (exact dense-equivalence verification mode).
        gamma: Temporal energy decay factor (leaky-max hysteresis) preventing flicker
            around slowly moving edges.
        pan_bypass_ratio: When the active block fraction for a chunk meets or exceeds
            this ratio (e.g. fast camera pans / cuts), the decoder switches cleanly to
            the fused dense path for that chunk with zero sparse gather/scatter overhead.
        block_size: Spatial block size in latent coordinates (4 latent pixels =
            32 output pixels after the 8x spatial upsampling of AutoencoderKLWan).
    """

    tau: float = 0.12
    gamma: float = 0.55
    pan_bypass_ratio: float = 0.75
    block_size: int = 4

    def __post_init__(self) -> None:
        if not (0.0 <= self.gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}")
        if not (0.0 < self.pan_bypass_ratio <= 1.0):
            raise ValueError(f"pan_bypass_ratio must be in (0, 1], got {self.pan_bypass_ratio}")
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")


PRESETS: Dict[str, DeltaCanvasConfig] = {
    "ultra": DeltaCanvasConfig(tau=0.10, gamma=0.55, pan_bypass_ratio=0.75, block_size=4),
    "balanced": DeltaCanvasConfig(tau=0.12, gamma=0.55, pan_bypass_ratio=0.75, block_size=4),
    "fast": DeltaCanvasConfig(tau=0.15, gamma=0.55, pan_bypass_ratio=0.75, block_size=4),
}


def resolve_config(
    preset: str | None = None,
    tau: float | None = None,
    gamma: float | None = None,
    pan_bypass_ratio: float | None = None,
    block_size: int | None = None,
) -> DeltaCanvasConfig:
    """Build a DeltaCanvasConfig from an optional preset plus explicit overrides."""
    base = PRESETS[preset.lower()] if preset is not None else PRESETS["balanced"]
    return DeltaCanvasConfig(
        tau=base.tau if tau is None else tau,
        gamma=base.gamma if gamma is None else gamma,
        pan_bypass_ratio=base.pan_bypass_ratio if pan_bypass_ratio is None else pan_bypass_ratio,
        block_size=base.block_size if block_size is None else block_size,
    )
