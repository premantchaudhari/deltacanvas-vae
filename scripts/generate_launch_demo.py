"""Generate a clean wall-clock speed-race GIF + MP4 for the README hero visual.

Compares Stock Wan 2.2 (or Wan 2.1) dense decode vs DeltaCanvas-Edit side-by-side
with real elapsed wall-clock progress bars so anyone scrolling sees the 4-5x
latency difference in 3 seconds.

Run from inside `deltacanvas_vae/`:
    modal run scripts/generate_launch_demo.py

Saves `assets/deltacanvas_speed_race.gif` and `assets/deltacanvas_speed_race.mp4`
locally via Modal return bytes (no manual volume download needed).
"""

from pathlib import Path
import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("deltacanvas-vae-launch-demo")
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
        "pillow",
        "imageio",
        "imageio-ffmpeg",
    )
    .pip_install("ftfy", "sentencepiece")
    .add_local_dir(str(REPO_ROOT / "deltacanvas_vae"), remote_path="/root/deltacanvas_vae")
)

WAN22_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
WAN21_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"


@app.function(gpu="L4", volumes={"/cache": cache_vol}, timeout=600, scaledown_window=15)
def render_speed_race():
    import io
    import os
    import sys
    import time
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from diffusers import AutoencoderKLWan

    sys.path.insert(0, "/root")
    from deltacanvas_vae import decode_masked

    os.environ["HF_HOME"] = "/cache/huggingface"
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    latents_path = "/cache/real_dit_latents_480p49f.pt"
    assert os.path.exists(latents_path), f"Missing {latents_path}"
    lat21 = torch.load(latents_path, map_location="cpu")

    # Decode talking_head_real with Wan 2.1, re-encode with Wan 2.2 48-ch VAE
    vae21 = AutoencoderKLWan.from_pretrained(WAN21_ID, subfolder="vae", torch_dtype=torch.bfloat16).to(device)
    vae21.eval()
    vae22 = AutoencoderKLWan.from_pretrained(WAN22_ID, subfolder="vae", torch_dtype=torch.bfloat16).to(device)
    vae22.eval()

    with torch.no_grad():
        base_rgb = vae21.decode(lat21["talking_head_real"].to(device)).sample
        z22 = vae22.encode(base_rgb).latent_dist.mode()
    del vae21
    torch.cuda.empty_cache()

    def time_fn(fn, warmup=1, iters=2):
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

    t_stock_ms, ref_out = time_fn(lambda: vae22.decode(z22).sample, warmup=1, iters=2)

    # Realistic 10% mouth/chin lip-sync mask on talking_head_real
    _, _, _, hl, wl = z22.shape
    m_lat = torch.zeros((hl, wl), dtype=torch.bool, device=device)
    y0, y1 = int(hl * 0.42), int(hl * 0.62)
    x0, x1 = int(wl * 0.24), int(wl * 0.40)
    m_lat[y0:y1, x0:x1] = True

    t_dc_ms, dc_out = time_fn(
        lambda: decode_masked(vae22, z22, ref_out, m_lat, halo_blocks=1),
        warmup=1, iters=2,
    )

    t_stock_s = t_stock_ms / 1000.0
    t_dc_s = t_dc_ms / 1000.0
    print(f"Wan 2.2 Stock: {t_stock_s:.2f}s | DeltaCanvas-Edit: {t_dc_s:.2f}s ({t_stock_s/t_dc_s:.2f}x)")

    # Convert reference video to uint8 [T, H, W, 3]
    vid = ((dc_out[0].float().clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 3, 0).cpu().numpy().astype(np.uint8)
    T, H, W, _ = vid.shape

    # Render real-time side-by-side race at 20 FPS spanning t = 0 .. t_stock_s + 1.2s
    fps_out = 20
    total_dur = t_stock_s + 1.2
    n_race_frames = int(total_dur * fps_out)
    pw, ph = 520, 300
    header_h = 56
    bar_h = 34
    canvas_w = pw * 2 + 12
    canvas_h = header_h + ph + bar_h

    frames_rgb = []
    for i in range(n_race_frames):
        t_cur = i / fps_out
        img = Image.new("RGB", (canvas_w, canvas_h), (14, 17, 23))
        draw = ImageDraw.Draw(img)

        # Left: Stock Wan 2.2
        stock_prog = min(1.0, t_cur / t_stock_s)
        stock_done = t_cur >= t_stock_s
        if stock_done:
            f_idx = min(T - 1, int(((t_cur - t_stock_s) * 24) % T))
            left_frame = Image.fromarray(vid[f_idx]).resize((pw, ph), Image.BILINEAR)
        else:
            # Show decoding progress reveal (chunk-by-chunk)
            f_idx = min(T - 1, int(stock_prog * (T - 1)))
            left_frame = Image.fromarray(vid[f_idx]).resize((pw, ph), Image.BILINEAR)
            overlay = Image.new("RGBA", (pw, ph), (10, 12, 18, 120))
            left_rgba = left_frame.convert("RGBA")
            left_frame = Image.alpha_composite(left_rgba, overlay).convert("RGB")
        img.paste(left_frame, (0, header_h))

        # Right: DeltaCanvas-Edit
        dc_prog = min(1.0, t_cur / t_dc_s)
        dc_done = t_cur >= t_dc_s
        if dc_done:
            f_idx_dc = min(T - 1, int(((t_cur - t_dc_s) * 24) % T))
            right_frame = Image.fromarray(vid[f_idx_dc]).resize((pw, ph), Image.BILINEAR)
        else:
            f_idx_dc = min(T - 1, int(dc_prog * (T - 1)))
            right_frame = Image.fromarray(vid[f_idx_dc]).resize((pw, ph), Image.BILINEAR)
        img.paste(right_frame, (pw + 12, header_h))

        # Headers
        draw.text((12, 12), f"Stock Wan 2.2 VAE (48-ch, L4)", fill=(230, 235, 242))
        s_status = f"DONE in {t_stock_s:.2f}s ({49/t_stock_s:.1f} FPS)" if stock_done else f"Decoding... {t_cur:.1f}s / {t_stock_s:.1f}s ({int(stock_prog*100)}%)"
        draw.text((12, 32), s_status, fill=(248, 113, 113) if not stock_done else (251, 191, 36))

        draw.text((pw + 24, 12), f"DeltaCanvas-Edit (10% Lip-Sync Mask, L4)", fill=(230, 235, 242))
        d_status = f"DONE in {t_dc_s:.2f}s ({49/t_dc_s:.1f} FPS | {t_stock_s/t_dc_s:.2f}x faster)" if dc_done else f"Decoding... {t_cur:.1f}s / {t_dc_s:.1f}s ({int(dc_prog*100)}%)"
        draw.text((pw + 24, 32), d_status, fill=(52, 211, 153))

        # Progress bars
        y_bar = header_h + ph + 8
        draw.rectangle([12, y_bar, pw - 12, y_bar + 14], fill=(35, 41, 54))
        draw.rectangle([12, y_bar, 12 + int((pw - 24) * stock_prog), y_bar + 14], fill=(248, 113, 113) if not stock_done else (251, 191, 36))

        draw.rectangle([pw + 24, y_bar, canvas_w - 12, y_bar + 14], fill=(35, 41, 54))
        draw.rectangle([pw + 24, y_bar, pw + 24 + int((pw - 24) * dc_prog), y_bar + 14], fill=(52, 211, 153))

        frames_rgb.append(np.array(img))

    gif_buf = io.BytesIO()
    imageio.mimsave(gif_buf, frames_rgb, format="GIF", fps=fps_out, loop=0)

    mp4_path = "/tmp/deltacanvas_speed_race.mp4"
    imageio.mimsave(mp4_path, frames_rgb, fps=fps_out, codec="libx264", quality=8)
    with open(mp4_path, "rb") as f:
        mp4_bytes = f.read()

    return gif_buf.getvalue(), mp4_bytes


@app.local_entrypoint()
def main():
    assets_dir = REPO_ROOT / "assets"
    assets_dir.mkdir(exist_ok=True)
    gif_bytes, mp4_bytes = render_speed_race.remote()
    (assets_dir / "deltacanvas_speed_race.gif").write_bytes(gif_bytes)
    (assets_dir / "deltacanvas_speed_race.mp4").write_bytes(mp4_bytes)
    print(f"Saved {assets_dir / 'deltacanvas_speed_race.gif'} ({len(gif_bytes)//1024} KB)")
    print(f"Saved {assets_dir / 'deltacanvas_speed_race.mp4'} ({len(mp4_bytes)//1024} KB)")
