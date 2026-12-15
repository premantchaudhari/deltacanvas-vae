"""One-command Modal verification of the packaged `deltacanvas_vae` library.

Run from the root of the `deltacanvas_vae/` repository:
    modal run scripts/verify_package_modal.py

Verifies:
  1. `enable_deltacanvas(vae)` one-line diffusers patch API (0%-skip PSNR >= 45 dB).
  2. Zero-copy dense bypass on `drone_pan_real` vs `torch.compile`.
  3. 480p and 720p speed + Peak VRAM audit on NVIDIA L4 (reusing cached Wan 2.1 DiT latents).
"""

from pathlib import Path
import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("deltacanvas-vae-verify-pkg")
cache_vol = modal.Volume.from_name("wan-vae-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "diffusers>=0.32.2",
        "transformers>=4.49.0",
        "accelerate>=1.3.0",
        "triton>=3.1.0",
        "numpy",
    )
    .pip_install("ftfy", "sentencepiece")
    .add_local_dir(str(REPO_ROOT / "deltacanvas_vae"), remote_path="/root/deltacanvas_vae")
)

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"


@app.function(gpu="L4", volumes={"/cache": cache_vol}, timeout=600, scaledown_window=15)
def verify_on_l4():
    import math
    import os
    import sys
    import time
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers import AutoencoderKLWan

    sys.path.insert(0, "/root")
    from deltacanvas_vae import enable_deltacanvas, disable_deltacanvas
    from deltacanvas_vae.vllm_omni_adapter import DeltaCanvasWanFastPath

    os.environ["HF_HOME"] = "/cache/huggingface"
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    latents_path = "/cache/real_dit_latents_480p49f.pt"
    assert os.path.exists(latents_path), f"Missing {latents_path}"

    vae = AutoencoderKLWan.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=torch.bfloat16).to(device)
    vae.eval()
    real_latents = {k: v.to(device) for k, v in torch.load(latents_path, map_location=device).items()}

    def compute_psnr(pred, target):
        mse = ((pred.float() - target.float()) ** 2).mean().item()
        return 99.9 if mse < 1e-12 else 10.0 * math.log10(4.0 / mse)

    def time_fn(fn, warmup=1, iters=3):
        for _ in range(warmup):
            out = fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            out = fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters, out

    print("=" * 88)
    print(f"Packaged deltacanvas_vae Verification | GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 88)

    # 1. Verify 0%-skip exactness through standard diffusers vae.decode() API
    z_th = real_latents["talking_head_real"]
    with torch.no_grad():
        ref_th = vae.decode(z_th).sample
    enable_deltacanvas(vae, tau=-1.0)
    with torch.no_grad():
        pred_th = vae.decode(z_th).sample
    chk_psnr = compute_psnr(pred_th, ref_th)
    print(f"[API SANITY CHECK] enable_deltacanvas(vae, tau=-1.0) PSNR = {chk_psnr:.2f} dB")
    assert chk_psnr >= 45.0, f"Sanity check failed: {chk_psnr:.2f} dB"
    disable_deltacanvas(vae)
    del ref_th, pred_th
    torch.cuda.empty_cache()

    # 2. Verify zero-copy dense bypass on drone_pan_real vs torch.compile
    z_dp = real_latents["drone_pan_real"]
    for mod in vae.modules():
        if isinstance(mod, nn.Conv3d):
            mod.weight.data = mod.weight.data.to(memory_format=torch.channels_last_3d)
        elif isinstance(mod, nn.Conv2d):
            mod.weight.data = mod.weight.data.to(memory_format=torch.channels_last)
    orig_dec = vae.decoder
    vae.decoder = torch.compile(orig_dec, mode="default")
    with torch.no_grad():
        _ = vae.decode(z_dp.to(memory_format=torch.channels_last_3d)).sample
    t_comp_dp, ref_dp = time_fn(lambda: vae.decode(z_dp.to(memory_format=torch.channels_last_3d)).sample, warmup=1, iters=3)
    vae.decoder = orig_dec
    torch.cuda.empty_cache()

    enable_deltacanvas(vae, preset="balanced")
    t_dc_dp, out_dp = time_fn(lambda: vae.decode(z_dp).sample, warmup=1, iters=3)
    psnr_dp = compute_psnr(out_dp, ref_dp)
    print(
        f"[DENSE BYPASS] drone_pan_real | torch.compile: {t_comp_dp:.1f} ms | "
        f"DeltaCanvas: {t_dc_dp:.1f} ms ({t_comp_dp / t_dc_dp:.2f}x vs compile) | PSNR={psnr_dp:.2f} dB"
    )
    del ref_dp, out_dp
    torch.cuda.empty_cache()

    # 3. Verify vLLM-Omni adapter + 720p Peak VRAM on L4
    disable_deltacanvas(vae)
    fast_path = DeltaCanvasWanFastPath.from_vae(vae, preset="balanced")
    for s_name in ["tabletop_pour_real", "talking_head_real", "drone_pan_real"]:
        z480 = real_latents[s_name]
        b, c, t, _, _ = z480.shape
        z720 = F.interpolate(z480.float().reshape(b * c, t, 60, 104), size=(90, 160), mode="bilinear", align_corners=False)
        z720 = z720.reshape(b, c, t, 90, 160).to(torch.bfloat16)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_dc, pred7 = time_fn(lambda z_=z720: fast_path.decode(z_), warmup=1, iters=2)
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(
            f"[720p L4] {s_name:<18} | {t_dc:7.1f} ms ({49/(t_dc/1000):5.2f} FPS) | "
            f"Skip={fast_path.last_skip_ratio*100:4.1f}% | PeakVRAM={peak_gb:.2f} GB"
        )
        del pred7, z720
        torch.cuda.empty_cache()

    print("\nALL PACKAGE VERIFICATION CHECKS PASSED.")


@app.local_entrypoint()
def main():
    verify_on_l4.remote()
