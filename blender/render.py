"""Headless resumable renderer for Ritam Berries (Phase 2 preview & Phase 3 final).

Usage examples:
  # Render 4 key test frames (desktop + mobile) and print exact time/frame:
  blender -b blender/ritam.blend -P blender/render.py -- --mode test

  # Render desktop preview/final sequence (skips existing PNGs -> resumable!):
  blender -b blender/ritam.blend -P blender/render.py -- --mode desktop --engine CYCLES --samples 28 --step 2

  # Render mobile portrait sequence (resized to 720x1280 later by convert_webp.py):
  blender -b blender/ritam.blend -P blender/render.py -- --mode mobile --engine CYCLES --samples 28 --step 2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import bpy

ROOT_DIR = Path(__file__).resolve().parent.parent
RENDERS_DIR = ROOT_DIR / "renders"


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["test", "desktop", "mobile", "eevee_preview"], default="test")
    p.add_argument("--engine", choices=["CYCLES", "BLENDER_EEVEE"], default="CYCLES")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--adaptive", type=float, default=0.03)
    p.add_argument("--denoiser", choices=["OPTIX", "OPENIMAGEDENOISE"], default="OPTIX")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--end", type=int, default=240)
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--height", type=int, default=0)
    return p.parse_args(argv)


def configure_engine(engine: str, width: int, height: int, samples: int, adaptive: float, denoiser: str = "OPTIX"):
    scene = bpy.context.scene
    scene.render.engine = engine
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.use_persistent_data = True

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.12

    if engine == "CYCLES":
        cprefs = bpy.context.preferences.addons["cycles"].preferences
        cprefs.compute_device_type = "OPTIX"
        cprefs.get_devices()
        any_gpu = False
        for d in cprefs.devices:
            d.use = (d.type == "OPTIX")
            if d.use:
                any_gpu = True
        if not any_gpu:
            cprefs.compute_device_type = "CUDA"
            cprefs.get_devices()
            for d in cprefs.devices:
                d.use = (d.type == "CUDA")
                if d.use:
                    any_gpu = True
        scene.cycles.device = "GPU" if any_gpu else "CPU"
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = adaptive
        scene.cycles.use_denoising = True
        try:
            scene.cycles.denoiser = denoiser
        except Exception:
            try:
                scene.cycles.denoiser = "OPENIMAGEDENOISE"
            except Exception:
                pass
        # Fast studio bounces (visibly identical on single hero fruit, ~2x faster!)
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 3
        scene.cycles.transmission_bounces = 4
        scene.cycles.transparent_max_bounces = 6
        scene.cycles.sample_clamp_indirect = 8.0
        # Ensure clean transparent edges for alpha WebP
        scene.cycles.film_exposure = 1.0
    else:
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = samples


def render_frames(cam_name: str, out_dir: Path, frames: list[int], width: int, height: int, engine: str, samples: int, adaptive: float, denoiser: str = "OPTIX", force: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    cam = bpy.data.objects.get(cam_name)
    if cam is None:
        raise RuntimeError(f"Camera {cam_name} not found.")
    scene.camera = cam
    configure_engine(engine, width, height, samples, adaptive, denoiser)

    times = []
    skipped = 0
    for idx, f in enumerate(frames):
        out_path = out_dir / f"{f:04d}.png"
        if not force and out_path.exists() and out_path.stat().st_size > 1000:
            skipped += 1
            continue
        t0 = time.perf_counter()
        scene.frame_set(f)
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        dt = time.perf_counter() - t0
        times.append(dt)
        print(f"[{cam_name}] frame {f:04d} ({idx + 1}/{len(frames)}) -> {dt:.2f}s  ({out_path.name})", flush=True)

    avg = sum(times) / len(times) if times else 0.0
    print(f"DONE {cam_name}: rendered={len(times)}, skipped={skipped}, avg={avg:.2f}s/frame, total={sum(times):.1f}s", flush=True)
    return avg


def main():
    args = parse_args()
    if args.mode == "test":
        test_dir = RENDERS_DIR / "_test"
        test_frames = [1, 102, 162, 240]
        d_avg = render_frames("Camera", test_dir / "desktop", test_frames, 1280, 720, args.engine, args.samples, args.adaptive, args.denoiser, force=True)
        m_avg = render_frames("Camera_Mobile", test_dir / "mobile", test_frames, 720, 1280, args.engine, args.samples, args.adaptive, args.denoiser, force=True)
        print(f"ESTIMATE desktop (80f @ step 3): {d_avg * 80 / 60:.1f} min | (120f @ step 2): {d_avg * 120 / 60:.1f} min", flush=True)
        print(f"ESTIMATE mobile  (60f @ step 4): {m_avg * 60 / 60:.1f} min | (80f @ step 3): {m_avg * 80 / 60:.1f} min", flush=True)
    elif args.mode == "desktop":
        w = args.width or 1600
        h = args.height or 900
        frames = list(range(args.start, args.end + 1, args.step))
        if frames and frames[-1] != args.end:
            frames.append(args.end)
        render_frames("Camera", RENDERS_DIR / "desktop", frames, w, h, args.engine, args.samples, args.adaptive, args.denoiser)
    elif args.mode == "mobile":
        w = args.width or 900
        h = args.height or 1600
        frames = list(range(args.start, args.end + 1, args.step))
        if frames and frames[-1] != args.end:
            frames.append(args.end)
        render_frames("Camera_Mobile", RENDERS_DIR / "mobile", frames, w, h, args.engine, args.samples, args.adaptive, args.denoiser)
    elif args.mode == "eevee_preview":
        frames = list(range(1, 241, 2))
        render_frames("Camera", RENDERS_DIR / "preview_desktop", frames, 800, 450, "BLENDER_EEVEE", 16, 0.05, args.denoiser)
        render_frames("Camera_Mobile", RENDERS_DIR / "preview_mobile", frames, 450, 800, "BLENDER_EEVEE", 16, 0.05, args.denoiser)


if __name__ == "__main__":
    main()
