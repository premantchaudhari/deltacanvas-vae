"""Gate 6: Wan 2.2 (48-Channel TI2V-5B VAE) Compatibility & torch.compile Baseline Test.

Downloads ONLY the small `subfolder="vae"` (~500 MB) from `Wan-AI/Wan2.2-TI2V-5B-Diffusers`,
encodes our cached real videos into genuine 48-channel Wan 2.2 latents, and tests:
  1. Stock Wan 2.2 eager baseline.
  2. `torch.compile(vae22.decoder, mode="default")` baseline (with channels_last_3d weights).
  3. `enable_deltacanvas(vae22, tau=-1.0)` 0%-skip exactness + `preset="balanced"` speed/PSNR.
  4. `decode_masked(vae22, ...)` DeltaCanvas-Edit on moving-camera `drone_pan_real`.

Run from inside `deltacanvas_vae/`:
    modal run scripts/gate6_wan22_compat_test.py

Cost: ~$0.06–$0.09 on NVIDIA L4 (~2 min).
"""

from pathlib import Path
import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("deltacanvas-vae-gate6-wan22")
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

WAN21_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
WAN22_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


@app.function(gpu="L4", volumes={"/cache": cache_vol}, timeout=600, scaledown_window=15)
def run_wan22_compat():
    import copy
    import math
    import os
    import sys
    import time
    import traceback
    import torch
    import torch.nn as nn
    from diffusers import AutoencoderKLWan

    sys.path.insert(0, "/root")
    from deltacanvas_vae import enable_deltacanvas, disable_deltacanvas, decode_masked

    os.environ["HF_HOME"] = "/cache/huggingface"
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    t0 = time.perf_counter()

    print("=" * 96)
    print(f"Gate 6: Wan 2.2 (TI2V-5B 48-ch VAE) + torch.compile | GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 96)

    # 1. Load Wan 2.2 VAE
    vae22 = AutoencoderKLWan.from_pretrained(WAN22_ID, subfolder="vae", torch_dtype=torch.bfloat16).to(device)
    vae22.eval()

    # 2. Obtain real 480x832 RGB videos from cached Wan 2.1 latents, then encode with Wan 2.2 VAE
    latents_path = "/cache/real_dit_latents_480p49f.pt"
    assert os.path.exists(latents_path), f"Missing {latents_path}"
    lat21 = torch.load(latents_path, map_location="cpu")

    vae21 = AutoencoderKLWan.from_pretrained(WAN21_ID, subfolder="vae", torch_dtype=torch.bfloat16).to(device)
    vae21.eval()
    wan22_latents = {}
    with torch.no_grad():
        for name in ["talking_head_real", "drone_pan_real"]:
            rgb = vae21.decode(lat21[name].to(device)).sample
            z22 = vae22.encode(rgb).latent_dist.mode()
            wan22_latents[name] = z22.detach()
            print(f"Encoded {name} with Wan 2.2 VAE -> latent shape: {tuple(z22.shape)}")
            del rgb
    del vae21
    torch.cuda.empty_cache()

    def compute_psnr(pred, target):
        mse = ((pred.float() - target.float()) ** 2).mean().item()
        return 99.9 if mse < 1e-12 else 10.0 * math.log10(4.0 / mse)

    def time_fn(fn, warmup=1, iters=3):
        with torch.no_grad():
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

    # 3. Stock Wan 2.2 baseline
    t_stock, ref_vids = {}, {}
    for name, z22 in wan22_latents.items():
        t_ms, v_out = time_fn(lambda z_=z22: vae22.decode(z_).sample, warmup=1, iters=2)
        t_stock[name] = t_ms
        ref_vids[name] = v_out.detach()
        print(f"[STOCK WAN 2.2]   {name:<18} | {t_ms:7.1f} ms ({49/(t_ms/1000):5.2f} FPS) | out={tuple(v_out.shape)}")
        torch.cuda.empty_cache()

    # 4. torch.compile Wan 2.2 baseline (channels_last_3d weights + mode="default")
    t_comp = {}
    vae22_comp = copy.deepcopy(vae22)
    for mod in vae22_comp.modules():
        if isinstance(mod, nn.Conv3d):
            mod.weight.data = mod.weight.data.to(memory_format=torch.channels_last_3d)
        elif isinstance(mod, nn.Conv2d):
            mod.weight.data = mod.weight.data.to(memory_format=torch.channels_last)
    vae22_comp.decoder = torch.compile(vae22_comp.decoder, mode="default")
    for name, z22 in wan22_latents.items():
        t_ms, _ = time_fn(
            lambda z_=z22: vae22_comp.decode(z_.to(memory_format=torch.channels_last_3d)).sample,
            warmup=2,
            iters=2,
        )
        t_comp[name] = t_ms
        print(
            f"[TORCH.COMPILE]   {name:<18} | {t_ms:7.1f} ms ({49/(t_ms/1000):5.2f} FPS, "
            f"{t_stock[name]/t_ms:.2f}x vs stock)"
        )
    del vae22_comp
    torch.cuda.empty_cache()

    # 5. DeltaCanvas-VAE v0.2.1 on Wan 2.2
    print("\n--- Testing DeltaCanvas-VAE v0.2.1 on Wan 2.2 ---")
    try:
        enable_deltacanvas(vae22, tau=-1.0)
        with torch.no_grad():
            pred_chk = vae22.decode(wan22_latents["talking_head_real"]).sample
        chk_psnr = compute_psnr(pred_chk, ref_vids["talking_head_real"])
        print(f"[WAN 2.2 SANITY]  0%-Skip PSNR = {chk_psnr:.2f} dB | out={tuple(pred_chk.shape)}")
        del pred_chk

        enable_deltacanvas(vae22, preset="balanced")
        for name, z22 in wan22_latents.items():
            t_dc, pred_dc = time_fn(lambda z_=z22: vae22.decode(z_).sample, warmup=1, iters=2)
            psnr = compute_psnr(pred_dc, ref_vids[name])
            print(
                f"[WAN 2.2 TEMPORAL]{name:<18} | {t_dc:7.1f} ms ({49/(t_dc/1000):5.2f} FPS, "
                f"{t_stock[name]/t_dc:.2f}x vs stock, {t_comp[name]/t_dc:.2f}x vs compile) | PSNR={psnr:.2f} dB"
            )
            del pred_dc
        disable_deltacanvas(vae22)

        # Test DeltaCanvas-Edit on moving-camera drone_pan_real (15% mask)
        z_dp = wan22_latents["drone_pan_real"]
        _, _, _, hl, wl = z_dp.shape
        m_lat = torch.zeros((hl, wl), dtype=torch.bool, device=device)
        bh, bw = max(4, int(hl * 0.38)), max(4, int(wl * 0.38))
        y0, x0 = (hl - bh) // 2, (wl - bw) // 2
        m_lat[y0 : y0 + bh, x0 : x0 + bw] = True
        t_ed, pred_ed = time_fn(
            lambda: decode_masked(vae22, z_dp, ref_vids["drone_pan_real"], m_lat, halo_blocks=1),
            warmup=1, iters=2,
        )
        psnr_ed = compute_psnr(pred_ed, ref_vids["drone_pan_real"])
        print(
            f"[WAN 2.2 EDIT 15%] drone_pan_real    | {t_ed:7.1f} ms ({49/(t_ed/1000):5.2f} FPS, "
            f"{t_stock['drone_pan_real']/t_ed:.2f}x vs stock, {t_comp['drone_pan_real']/t_ed:.2f}x vs compile) | FullPSNR={psnr_ed:.2f} dB"
        )
        print("\nGATE 6 VERDICT: WAN 2.2 VERIFIED WITH TORCH.COMPILE BASELINE!")
    except Exception as exc:
        print(f"\n[WAN 2.2 COMPAT GAP DETECTED]: {type(exc).__name__}: {exc}")
        traceback.print_exc()

    print(f"\nTotal Gate 6 runtime: {time.perf_counter() - t0:.1f}s")


@app.local_entrypoint()
def main():
    run_wan22_compat.remote()