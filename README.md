# Ritam Berries — 3D Scroll-Film Website

Mobile-first scroll-film website for **Ritam Berries** (Coonoor, Ooty), featuring a procedurally modeled photorealistic 3D strawberry built in Blender 5.3.1, rendered to alpha WebP sequences, and driven smoothly by a `<canvas>` + GSAP ScrollTrigger engine.

## Project Structure

```text
ritam berries/
  blender/
    model.py          Procedural hero strawberry (~56k verts), 210 achenes, calyx, hairs, droplets, cut halves
    materials.py      Principled BSDF shaders, anatomical cut-flesh textures, HDRI & 3-point softbox rig
    animate.py        240-frame (24 fps) choreography, 7-berry arc, desktop (16:9) & mobile (9:16) cameras
    render.py         Headless resumable Cycles / EEVEE renderer (skips existing frames)
    render_gate1.py   Gate 1 multi-angle studio lookdev verification script
    convert_webp.py   Pillow WebP (with alpha) converter, mobile resizer (720x1280), OG & stills exporter
    ritam.blend       Saved Blender 5.3.1 scene (textures + studio HDRI packed)
  renders/            PNG master frames (git-ignored)
  site/               Vite + vanilla JS + GSAP ScrollTrigger static site
    public/frames/    desktop/ and mobile/ zero-padded WebP sequences
    public/stills/    Reduced-motion chapter stills
    public/og-image.jpg
  TODO.md             Remaining farm facts placeholders to confirm before publishing
```

## Rebuild the 3D Scene & Frames (Blender 5.3+)

```powershell
# 1. Rebuild hero model, materials, lighting, and Gate 1 views
& "D:\blender.exe" -b --factory-startup --python-exit-code 1 -P blender/render_gate1.py

# 2. Add 240-frame animation, 7-berry arc, and dual cameras
& "D:\blender.exe" -b blender/ritam.blend --python-exit-code 1 -P blender/animate.py

# 3. Render headless (skips existing PNGs so interrupted runs resume cleanly)
& "D:\blender.exe" -b blender/ritam.blend --python-exit-code 1 -P blender/render.py -- --mode desktop --engine CYCLES --samples 32
& "D:\blender.exe" -b blender/ritam.blend --python-exit-code 1 -P blender/render.py -- --mode mobile  --engine CYCLES --samples 32 --step 2

# 4. Convert PNG masters to alpha WebP under size budgets (desktop < 14 MB, mobile < 5 MB)
python blender/convert_webp.py
```

## Run & Build the Website

```powershell
cd site
npm install
npm run dev      # Local preview server
npm run build    # Static output in site/dist/
npm run preview  # Serve built site/dist/ locally
```

## Deploy (Netlify or Vercel)

- **GitHub Pages:** Automated via [.github/workflows/deploy.yml](.github/workflows/deploy.yml). In the repo, open **Settings → Pages → Source** and choose **GitHub Actions**. Live URL: `https://akashkolanchiyapan.github.io/ritam-berries/`.
- **Netlify:** Set **Base directory** to `site`, **Build command** to `npm run build`, **Publish directory** to `site/dist`.
- **Vercel:** Set **Root Directory** to `site`, **Framework Preset** to `Vite`, **Build Command** to `npm run build`, **Output Directory** to `dist`.

Before publishing live, fill in every `[ADD ...]` item listed in [TODO.md](TODO.md).
