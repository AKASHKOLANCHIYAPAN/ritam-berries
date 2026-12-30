"""Convert PNG master sequences to zero-padded WebP with alpha under size budgets.

Budgets:
  - Desktop set: < 14 MB (site/public/frames/desktop/0001.webp ...)
  - Mobile set : <  5 MB (site/public/frames/mobile/0001.webp ..., resized to 720x1280)

Also creates site/public/og-image.jpg from the hero frame composited on warm cream #FFF6EC,
and writes site/src/frames-manifest.json so the web app always knows exact frame counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
RENDERS_DIR = ROOT / "renders"
SITE_PUBLIC = ROOT / "site" / "public"
SITE_FRAMES = SITE_PUBLIC / "frames"
MANIFEST_PATH = ROOT / "site" / "src" / "frames-manifest.json"


def convert_set(src_dir: Path, dst_dir: Path, max_mb: float, resize_to: tuple[int, int] | None = None, qualities=(80, 72, 64, 56, 48, 40, 34)):
    pngs = sorted(src_dir.glob("*.png"))
    if not pngs:
        raise FileNotFoundError(f"No PNG frames found in {src_dir}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    for old in dst_dir.glob("*.webp"):
        old.unlink()

    # Load and optionally resize once in memory? For 120-240 frames, read per pass to keep RAM light.
    chosen_q = qualities[-1]
    total_bytes = 0
    for q in qualities:
        total_bytes = 0
        for idx, p in enumerate(pngs, start=1):
            out = dst_dir / f"{idx:04d}.webp"
            with Image.open(p) as im:
                im = im.convert("RGBA")
                if resize_to is not None and im.size != resize_to:
                    im = im.resize(resize_to, Image.Resampling.LANCZOS)
                im.save(out, format="WEBP", quality=q, method=4, alpha_quality=min(90, q + 12))
            total_bytes += out.stat().st_size
        chosen_q = q
        mb = total_bytes / (1024 * 1024)
        print(f"[{dst_dir.name}] quality={q} -> {len(pngs)} frames, {mb:.2f} MB (budget < {max_mb:.1f} MB)", flush=True)
        if mb <= max_mb:
            break

    return {
        "count": len(pngs),
        "quality": chosen_q,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "size": list(resize_to) if resize_to else list(Image.open(pngs[0]).size),
    }


def make_og_image(hero_png: Path, out_jpg: Path):
    """Compose a juicy watery strawberry 1200x630 Open Graph preview image from the hero render."""
    import numpy as np

    w, h = 1200, 630
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Soft diagonal juicy crimson wash
    t = np.clip((xx / w) * 0.55 + (yy / h) * 0.45, 0.0, 1.0)
    r = 238.0 * (1.0 - t) + 142.0 * t
    g = 75.0 * (1.0 - t) + 11.0 * t
    b = 104.0 * (1.0 - t) + 36.0 * t
    # Luminous strawberry-blush glow centered behind the hero berry
    dx = (xx - w * 0.64) / (w * 0.34)
    dy = (yy - h * 0.48) / (h * 0.56)
    glow = np.exp(-(dx * dx + dy * dy) * 1.45)
    r = r * (1.0 - glow * 0.85) + 255.0 * (glow * 0.85)
    g = g * (1.0 - glow * 0.85) + 228.0 * (glow * 0.85)
    b = b * (1.0 - glow * 0.85) + 234.0 * (glow * 0.85)
    arr = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255), np.full((h, w), 255.0)], axis=-1).astype(np.uint8)
    bg = Image.fromarray(arr, mode="RGBA")

    with Image.open(hero_png) as berry:
        berry = berry.convert("RGBA")
        bbox = berry.getbbox()
        if bbox:
            berry = berry.crop(bbox)
        target_h = int(h * 0.82)
        ratio = target_h / berry.height
        target_w = int(berry.width * ratio)
        berry = berry.resize((target_w, target_h), Image.Resampling.LANCZOS)

        shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(shadow)
        bx = int(w * 0.64 - target_w // 2)
        by = int((h - target_h) // 2)
        sx0, sx1 = bx + int(target_w * 0.14), bx + int(target_w * 0.86)
        sy0, sy1 = by + target_h - 14, by + target_h + 24
        d.ellipse((sx0, sy0, sx1, sy1), fill=(72, 4, 18, 86))
        shadow = shadow.filter(ImageFilter.GaussianBlur(18))
        bg = Image.alpha_composite(bg, shadow)
        bg.alpha_composite(berry, (bx, by))

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    bg.convert("RGB").save(out_jpg, format="JPEG", quality=88, optimize=True)
    print(f"OG image saved -> {out_jpg} ({out_jpg.stat().st_size / 1024:.1f} KB)", flush=True)


def make_chapter_stills(desktop_dir: Path, mobile_dir: Path):
    """Export 4 crisp reduced-motion / fallback WebP stills into site/public/stills/."""
    stills_dir = SITE_PUBLIC / "stills"
    stills_dir.mkdir(parents=True, exist_ok=True)
    d_pngs = sorted(desktop_dir.glob("*.png"))
    if not d_pngs:
        return []
    n = len(d_pngs)
    picks = [
        ("ch1.webp", 0),
        ("ch2.webp", int(n * 0.42)),
        ("ch3.webp", int(n * 0.68)),
        ("ch4.webp", n - 1),
    ]
    out_names = []
    for fname, idx in picks:
        with Image.open(d_pngs[min(idx, n - 1)]) as im:
            im.convert("RGBA").save(stills_dir / fname, format="WEBP", quality=78, method=5, alpha_quality=88)
        out_names.append(f"/stills/{fname}")
    return out_names


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--desktop-src", type=Path, default=RENDERS_DIR / "desktop")
    p.add_argument("--mobile-src", type=Path, default=RENDERS_DIR / "mobile")
    p.add_argument("--desktop-mb", type=float, default=13.5)
    p.add_argument("--mobile-mb", type=float, default=4.7)
    args = p.parse_args()

    d_info = convert_set(args.desktop_src, SITE_FRAMES / "desktop", args.desktop_mb, resize_to=None)
    m_info = convert_set(args.mobile_src, SITE_FRAMES / "mobile", args.mobile_mb, resize_to=(720, 1280))
    stills = make_chapter_stills(args.desktop_src, args.mobile_src)

    # Use Gate 1 3/4 hero render (cleanest centered shot) or first desktop frame for OG image
    gate1_hero = ROOT / "blender" / "renders_gate1" / "02_three_quarter_agx.png"
    first_png = sorted(args.desktop_src.glob("*.png"))[0]
    make_og_image(gate1_hero if gate1_hero.exists() else first_png, SITE_PUBLIC / "og-image.jpg")

    manifest = {
        "desktop": d_info,
        "mobile": m_info,
        "stills": stills,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
