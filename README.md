# DeltaCanvas-VAE (`v0.2.2`)

**Training-free, block-sparse 3D Causal Conv VAE decoder for Wan 2.1 (16-ch) and Wan 2.2 TI2V-5B (48-ch) (`AutoencoderKLWan`).**

![DeltaCanvas-Edit vs Stock Wan 2.2 Speed Race](assets/deltacanvas_speed_race.gif)

DeltaCanvas-VAE ships two unified, zero-retraining modes using exact stock weights and fused Triton kernels:
1. **Temporal Delta Mode (`enable_deltacanvas`):** Accelerates T2V/I2V decoding by **up to 4.12× vs stock `diffusers`** and **up to 2.09× vs `torch.compile`** on talking-head and tripod scenes, while running **720p cleanly on 24 GB GPUs (`12.6–15.4 GB` VRAM, zero OOM)**.
2. **Masked Edit Mode (`decode_masked` / `DeltaCanvas-Edit`):** For lip-sync, video inpainting, AI dubbing, and `Wan-VACE`. Decodes only the edited mask (+ 32 px receptive-field halo) with **visually lossless BF16 parity (`54–63 dB` MaskPSNR, `49–61 dB` SeamPSNR)**—achieving **3.88×–6.67× vs stock `diffusers`** and **1.91×–2.65× vs `torch.compile`** **even on 100% moving cameras with gliding moving masks**.

## Quickstart

```bash
pip install git+https://github.com/premantchaudhari/deltacanvas-vae.git
```

### Mode 1: One-Line Temporal Sparse Decoding (T2V / I2V / 4-Step Streaming)

```python
import torch
from diffusers import WanPipeline
from deltacanvas_vae import enable_deltacanvas

pipe = WanPipeline.from_pretrained(
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",  # or Wan-AI/Wan2.2-TI2V-5B-Diffusers
    torch_dtype=torch.bfloat16,
).to("cuda")

# Presets: "ultra" (tau=0.10), "balanced" (tau=0.12), "fast" (tau=0.15)
enable_deltacanvas(pipe.vae, preset="balanced")

video = pipe("A closeup of coffee pouring into a white ceramic cup", num_frames=49).frames[0]
```

### Mode 2: Masked Sparse Decoding (`DeltaCanvas-Edit` — Lip-Sync / Inpainting / VACE)

```python
from deltacanvas_vae import decode_masked

# mask_lat: (H_lat, W_lat) static mask OR (T_lat, H_lat, W_lat) per-chunk moving mask
video = decode_masked(
    pipe.vae,
    z_edit=edited_latents,
    source_video=original_video,  # (1, 3, T_rgb, H_rgb, W_rgb) in [-1, 1]
    mask_lat=edit_mask,
    halo_blocks=1,                # 1-block (32 px) halo gives visually lossless BF16 parity (54-63 dB)
```

## Benchmarks (Real DiT Latents, 49 Frames, BF16)

All numbers below are real end-to-end GPU wall-clock timings compared against stock `diffusers` (`NCDHW`) and `torch.compile(vae.decoder, mode="default")` (`channels_last_3d`).

### Wan 2.2 TI2V-5B (48-ch `WanResidualUpBlock` + `DupUp3D` + `patch_size=2`, NVIDIA L4, 480p)

| Mode & Scene | Stock Wan 2.2 | `torch.compile` | DeltaCanvas (`v0.2.2`) | vs Stock / vs `compile` | PSNR |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0%-Skip Sanity Check (`tau=-1.0`) | 11,381 ms (4.3 FPS) | 7,011 ms (7.0 FPS) | dense sanity | — | **65.25 dB** |
| Temporal Mode — `talking_head_real` | 11,381 ms (4.3 FPS) | 7,011 ms (7.0 FPS) | **5,981 ms (8.2 FPS)** | **1.90× / 1.17×** | **49.57 dB** |
| Temporal Mode — `drone_pan_real` (dense bypass) | 11,304 ms (4.3 FPS) | 6,852 ms (7.2 FPS) | **7,682 ms (6.4 FPS)** | **1.47× / 0.89×** | **53.60 dB** |
| `DeltaCanvas-Edit` (15% mask, moving-camera `drone_pan`) | 11,304 ms (4.3 FPS) | 6,852 ms (7.2 FPS) | **2,917 ms (16.8 FPS)** | **3.88× / 2.35×** | **59.66 dB** |
| `DeltaCanvas-Edit` (10% mouth lip-sync, `talking_head`) | 11,000 ms (4.5 FPS) | — | **1,650 ms (29.7 FPS)** | **6.67×** vs stock | — |

### Wan 2.1 — Mode 2: `DeltaCanvas-Edit` Masked Sparse Decoding (NVIDIA L4, 480p, 49f)

| Stress-Test Scenario (1-Block = 32 px Halo) | Active Blocks | Time (ms) | FPS | vs Stock `diffusers` | vs `torch.compile` | Mask PSNR / 8 px Seam PSNR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `4_talking_head_lipsync_8pct` (8% mouth lip-sync) | 17.9% | **1712.6 ms** | **28.6 FPS** | **5.68×** | **2.65×** | **58.63 dB / 61.11 dB** |
| `2_drone_pan_moving_mask_edit` (100% moving camera + gliding mask) | 25.2% | **2099.2 ms** | **23.3 FPS** | **4.66×** | **2.16×** | **57.45 dB / 51.35 dB** |
| `1_talking_head_face_edit` (14% altered face motion) | 28.2% | **2252.3 ms** | **21.8 FPS** | **4.32×** | **2.01×** | **58.33 dB / 60.19 dB** |
| `3_tabletop_pour_motion_tweak` (18% reversed pour) | 30.0% | **2374.0 ms** | **20.6 FPS** | **4.14×** | **1.91×** | **53.99 dB / 49.48 dB** |

### Wan 2.1 — Mode 1: Temporal Delta Decoding — 480p (`480×832`, 49 frames)

| Scene | GPU | Stock `diffusers` | `torch.compile` | DeltaCanvas (`tau=0.12`) | DeltaCanvas (`tau=0.15`) | PSNR / SSIM (`0.12` / `0.15`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tabletop_pour` | A100 80GB | 2327 ms (21.1 FPS) | 1253 ms (39.1 FPS) | **670 ms (73.1 FPS, 3.47× / 1.87×)** | **599 ms (81.8 FPS, 3.89× / 2.09×)** | 42.0 / 39.1 dB (0.990 / 0.988) |
| `talking_head` | A100 80GB | 2319 ms (21.1 FPS) | 1254 ms (39.1 FPS) | **955 ms (51.3 FPS, 2.43× / 1.31×)** | **832 ms (58.9 FPS, 2.79× / 1.51×)** | 37.8 / 35.0 dB (0.979 / 0.961) |
| `drone_pan` (0% skip) | A100 80GB | 2338 ms (21.0 FPS) | 1255 ms (39.1 FPS) | **1431 ms (34.3 FPS, 1.63× / 0.88×)** | **1436 ms (34.1 FPS, 1.63× / 0.87×)** | 48.1 dB (0.9998) |
| `tabletop_pour` | NVIDIA L4 | 9797 ms (5.0 FPS) | 4483 ms (10.9 FPS) | **2605 ms (18.8 FPS, 3.76× / 1.72×)** | **2377 ms (20.6 FPS, 4.12× / 1.89×)** | 42.0 / 39.1 dB (0.990 / 0.988) |
| `talking_head` | NVIDIA L4 | 9760 ms (5.0 FPS) | 4463 ms (11.0 FPS) | **3519 ms (13.9 FPS, 2.77× / 1.27×)** | **3097 ms (15.8 FPS, 3.15× / 1.44×)** | 37.8 / 35.0 dB (0.979 / 0.961) |
| `drone_pan` (0% skip) | NVIDIA L4 | 9835 ms (5.0 FPS) | 4746 ms (10.3 FPS) | **5127 ms (9.6 FPS, 1.92× / 0.93×)** | **5127 ms (9.6 FPS, 1.92× / 0.93×)** | 47.9 dB (0.9998) |

### Wan 2.1 — Mode 1: 720p (`720×1280`, 49 frames, `tau=0.12`, Zero OOM on 24 GB L4)

| Scene | GPU | Stock `diffusers` | DeltaCanvas (`tau=0.12`) | Speedup | Peak VRAM | PSNR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tabletop_pour` | A100 80GB | 5486 ms (8.9 FPS) | **1586 ms (30.9 FPS)** | **3.46×** | — | 42.1 dB |
| `talking_head` | A100 80GB | 5515 ms (8.9 FPS) | **2201 ms (22.3 FPS)** | **2.51×** | — | 36.5 dB |
| `tabletop_pour` | NVIDIA L4 (24 GB) | 23079 ms (2.1 FPS) | **6006 ms (8.2 FPS)** | **3.84×** | **15.44 GB** | 42.1 dB |
| `talking_head` | NVIDIA L4 (24 GB) | 23122 ms (2.1 FPS) | **7967 ms (6.2 FPS)** | **2.90×** | **14.55 GB** | 36.5 dB |
| `drone_pan` | NVIDIA L4 (24 GB) | 23116 ms (2.1 FPS) | **12001 ms (4.1 FPS)** | **1.93×** | **12.62 GB** | 48.1 dB |

## Integrations

### ComfyUI Custom Nodes *(experimental)*
Clone into `ComfyUI/custom_nodes/` to expose both nodes (verified against `diffusers.AutoencoderKLWan`; ComfyUI native `WanVAE` wrapper compatibility is experimental):
- **Enable DeltaCanvas-VAE (Wan 2.1/2.2)** — drop between `Load VAE` and `VAE Decode`.
- **DeltaCanvas-Edit Masked VAE Decode (Wan-VACE/Lip-Sync)** — wire `vae`, `samples`, `source_images`, and `mask` for 3.8×–6.6× masked decoding on any camera motion.

### vLLM-Omni Fast-Path Adapter *(experimental)*
```python
from deltacanvas_vae.vllm_omni_adapter import DeltaCanvasWanFastPath

fast_path = DeltaCanvasWanFastPath.from_vae(vae, preset="balanced")
video = fast_path.decode(latents)                                  # Temporal mode
edited = fast_path.decode_masked(z_edit, source_video, mask_lat)   # Masked edit mode
```

## Current Scope & Honest Limitations
- **Full-frame camera pans in Mode 1 (unmasked T2V):** When >75% of blocks move without an edit mask, Mode 1 switches cleanly to its fused dense path (`0.88×–0.93×` of `torch.compile`, `1.47×–1.93×` faster than eager `diffusers`, `48–54 dB`). Mode 2 (`DeltaCanvas-Edit`) has **no camera-motion limitation**.
- **Tested scope:** Verified on `batch_size=1`, BF16, CUDA + Triton, and resolutions divisible by 32 px (`480×832`, `720×1280`). Automatically falls back to stock `_decode` on CPU or when `vae.use_tiling=True`.

## License & Custom Ports
Apache-2.0. Need custom Triton/CUDA sparse decoding for proprietary video VAEs, LTX-Video, HunyuanVideo, or production lip-sync/dubbing pipelines? Open an issue or reach out via GitHub/X.
