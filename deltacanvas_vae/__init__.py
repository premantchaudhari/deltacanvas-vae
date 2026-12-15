"""DeltaCanvas-VAE: Training-free block-sparse 3D Causal Conv VAE decoder for Wan 2.1/2.2."""

from .config import PRESETS, DeltaCanvasConfig, resolve_config
from .decoder import DeltaCanvasWanDecoder
from .edit_decoder import DeltaCanvasEditDecoder
from .patch import decode_masked, disable_deltacanvas, enable_deltacanvas

__version__ = "0.2.1"

__all__ = [
    "__version__",
    "PRESETS",
    "DeltaCanvasConfig",
    "DeltaCanvasWanDecoder",
    "DeltaCanvasEditDecoder",
    "resolve_config",
    "enable_deltacanvas",
    "disable_deltacanvas",
    "decode_masked",
]
