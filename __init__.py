"""Root ComfyUI custom_nodes entrypoint for DeltaCanvas-VAE."""

from .deltacanvas_vae.comfyui_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
