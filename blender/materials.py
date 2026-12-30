"""Principled BSDF materials, procedural flesh textures, lighting, and cameras.

Compatible with Blender 5.3+ (Cycles OPTIX/CUDA and BLENDER_EEVEE).
Idempotent: re-running cleanly replaces named materials, lights, and cameras.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
TEX_DIR = SCRIPT_DIR / "textures"
HDRI_PATH = SCRIPT_DIR / "hdri" / "studio_small_08_1k.hdr"
META_PATH = SCRIPT_DIR / "ritam_meta.json"


# ---------------------------------------------------------------------------
# Cut-Face Interior Texture Generator (Core + Juicy Cortex + Vascular Streaks)
# ---------------------------------------------------------------------------

def generate_flesh_textures(size: int = 1024):
    """Generate anatomically realistic strawberry cross-section textures."""
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    y_min, y_max, z_min, z_max = meta["cut_uv_bounds"]
    achenes = meta.get("achene_yz", [])

    # Coordinate grids matching UV (u -> y, v -> z) with image row 0 at TOP (v=1)
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    v = np.linspace(1.0, 0.0, size, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    yy = y_min + uu * (y_max - y_min)
    zz = z_min + vv * (z_max - z_min)

    # Approximate strawberry contour radius at each height z for normalized radial depth
    z_norm = np.clip((zz - z_min) / max(1e-6, z_max - z_min), 0.0, 1.0)
    sin_z = np.maximum(0.0, np.sin(np.pi * np.clip(z_norm ** 0.72, 0.0, 1.0)))
    approx_r = 0.0176 * (sin_z ** 0.78) * (0.68 + 0.56 * z_norm)
    approx_r = np.maximum(approx_r, 0.0022)

    # Organic domain warp so core & vascular streaks look botanical, never ruler-straight!
    rng = np.random.default_rng(77)
    raw_lo = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)

    def _blur_2d(arr: np.ndarray, radius: int, passes: int = 2) -> np.ndarray:
        out = arr.astype(np.float32, copy=True)
        k = float(radius * 2 + 1)
        for _ in range(passes):
            # Exact vectorized box filter using cumsum (fast, zero loops)
            p = np.pad(out, ((0, 0), (radius, radius)), mode="edge")
            p2 = np.pad(p, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
            cs = np.cumsum(p2, axis=1, dtype=np.float64)
            out = ((cs[:, radius * 2 + 1:] - cs[:, : -(radius * 2 + 1)]) / k).astype(np.float32)
            # Vectorized vertical box filter using cumsum
            q = np.pad(out, ((radius, radius), (0, 0)), mode="edge")
            q2 = np.pad(q, ((1, 0), (0, 0)), mode="constant", constant_values=0.0)
            cs = np.cumsum(q2, axis=0, dtype=np.float64)
            out = ((cs[radius * 2 + 1:, :] - cs[: -(radius * 2 + 1), :]) / k).astype(np.float32)
        return out

    def _save_png(path: Path, data_rgba_or_l: np.ndarray, is_rgb: bool) -> None:
        h, w = data_rgba_or_l.shape[:2]
        flipped = np.flipud(np.clip(data_rgba_or_l, 0.0, 1.0))
        rgba = np.ones((h, w, 4), dtype=np.float32)
        if is_rgb:
            rgba[:, :, :3] = flipped
        else:
            rgba[:, :, 0] = flipped
            rgba[:, :, 1] = flipped
            rgba[:, :, 2] = flipped
        img = bpy.data.images.new("_tmp_save_" + path.stem, width=w, height=h, alpha=False, float_buffer=False)
        img.colorspace_settings.name = "sRGB" if is_rgb else "Non-Color"
        img.pixels.foreach_set(rgba.ravel())
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
        bpy.data.images.remove(img)

    # Multi-scale organic noise fields
    fine_soft = _blur_2d(raw_lo, 2, passes=2) * 1.15
    cell_soft = _blur_2d(raw_lo, 7, passes=2) * 2.2
    macro_soft = _blur_2d(raw_lo, 22, passes=2) * 4.2

    n1 = (
        np.sin(yy * 240.0 + zz * 170.0 + macro_soft * 1.5) * 0.45
        + np.cos(yy * 410.0 - zz * 320.0 + cell_soft * 1.2) * 0.35
        + np.sin(yy * 740.0 + zz * 610.0) * 0.20
    )
    n2 = (
        np.sin(yy * 1450.0 + zz * 1120.0 + fine_soft * 2.0) * 0.5
        + np.cos(yy * 2100.0 - zz * 1780.0) * 0.5
    )

    # Gently warped coordinates for natural organic berry symmetry
    yw = yy + macro_soft * 0.0011 + cell_soft * 0.00045
    zw = zz + macro_soft * 0.0008 + cell_soft * 0.00035
    r_frac = np.clip(np.abs(yw) / approx_r, 0.0, 1.35)

    # 1. Soft irregular creamy-pink central pith core (wider upper belly, tapering smoothly to tip & neck!)
    core_profile = np.maximum(0.0, np.sin(np.pi * np.clip((z_norm - 0.08) / 0.88, 0.0, 1.0)))
    core_half_w = 0.0044 * (0.28 + 0.95 * (core_profile ** 0.85)) * (1.0 + 0.22 * macro_soft)
    core_half_w += 0.00055 * n1
    core_dist = np.abs(yw) / np.maximum(0.0009, core_half_w)
    # Soft feathered pith edge — NOT a crisp rectangle!
    core_mask = np.clip(1.0 - np.clip((core_dist - 0.18) / 0.95, 0.0, 1.0), 0.0, 1.0)
    core_mask = (core_mask ** 1.65) * (core_profile ** 0.35)
    core_mask = np.clip(core_mask * (0.88 + 0.28 * cell_soft), 0.0, 1.0)

    # 2. Inner feathery pale-rose vascular ring hugging the core
    halo_d = np.abs(yw) / np.maximum(0.0022, core_half_w * 1.48)
    halo_mask = np.exp(-((halo_d - 0.90) ** 2) * 3.0) * (core_profile ** 0.5)
    halo_mask = np.clip(halo_mask * (0.75 + 0.55 * n1 * 0.5 + 0.35 * cell_soft), 0.0, 1.0)

    # 3. Organic curved feathery vascular streaks arching UP from core toward achenes
    # Build warped field with gentle width feathering so it melts into juicy flesh!
    vein_field = np.zeros((size, size), dtype=np.float32)
    chosen = []
    for ay, az, ax in achenes:
        if ax < 0.0130 and -0.0185 < az < 0.0155:
            chosen.append((ay, az))
    chosen.sort(key=lambda p: (round(p[1], 3), round(p[0], 3)))
    step = max(1, len(chosen) // 28)
    for idx_c, (ay, az) in enumerate(chosen[::step]):
        sgn = 1.0 if ay >= 0.0 else -1.0
        jitter = math.sin(idx_c * 2.13) * 0.0008
        y0 = sgn * 0.0009
        z0 = az - 0.0060 + jitter
        y1 = sgn * max(abs(ay) * 0.96, 0.0048)
        z1 = az + jitter * 0.5
        # Curved arch like real strawberry vascular bundles (steep climb out of core, bending outward)
        yc = sgn * (abs(y0) * 0.72 + abs(y1) * 0.28)
        zc = z0 + (z1 - z0) * 0.88 + 0.0018
        for k in range(14):
            t0 = k / 14.0
            t1 = (k + 1) / 14.0
            p0y = (1 - t0) ** 2 * y0 + 2 * (1 - t0) * t0 * yc + t0 ** 2 * y1
            p0z = (1 - t0) ** 2 * z0 + 2 * (1 - t0) * t0 * zc + t0 ** 2 * z1
            p1y = (1 - t1) ** 2 * y0 + 2 * (1 - t1) * t1 * yc + t1 ** 2 * y1
            p1z = (1 - t1) ** 2 * z0 + 2 * (1 - t1) * t1 * zc + t1 ** 2 * z1
            seg_y = p1y - p0y
            seg_z = p1z - p0z
            seg_len2 = max(1e-12, seg_y * seg_y + seg_z * seg_z)
            pad_b = 0.0018
            y_lo = min(p0y, p1y) - pad_b
            y_hi = max(p0y, p1y) + pad_b
            z_lo = min(p0z, p1z) - pad_b
            z_hi = max(p0z, p1z) + pad_b
            ix0 = max(0, int((y_lo - y_min) / (y_max - y_min) * size))
            ix1 = min(size, int((y_hi - y_min) / (y_max - y_min) * size) + 1)
            iz0 = max(0, int((z_max - z_hi) / (z_max - z_min) * size))
            iz1 = min(size, int((z_max - z_lo) / (z_max - z_min) * size) + 1)
            if ix1 <= ix0 or iz1 <= iz0:
                continue
            # Use WARPED coordinates so veins curve & tremble organically!
            sub_y = yw[iz0:iz1, ix0:ix1]
            sub_z = zw[iz0:iz1, ix0:ix1]
            proj = np.clip(((sub_y - p0y) * seg_y + (sub_z - p0z) * seg_z) / seg_len2, 0.0, 1.0)
            dy = sub_y - (p0y + proj * seg_y)
            dz = sub_z - (p0z + proj * seg_z)
            dist = np.sqrt(dy * dy + dz * dz)
            # Soft wide feathery streak tapering gently outward & fading before skin rim
            w = 0.00055 * (1.0 - 0.35 * t0)
            fade = (1.0 - t0 * 0.62) * (0.45 + 0.55 * math.sin(math.pi * min(1.0, t0 * 0.9 + 0.08)))
            stroke = np.exp(-((dist / w) ** 2)) * fade
            vein_field[iz0:iz1, ix0:ix1] = np.maximum(vein_field[iz0:iz1, ix0:ix1], stroke)

    # Blur veins lightly so they embed softly inside translucent wet flesh
    vein_soft = _blur_2d(vein_field, 3, passes=2) * 0.72 + vein_field * 0.35

    # Delicate marbled radial parenchyma tissue radiating from the pith
    angle_ray = np.arctan2(zw - 0.001, yw * 1.10)
    radial_marb = (
        np.clip(np.sin(angle_ray * 26.0 + macro_soft * 4.5 + n1 * 1.4) * 0.5 + 0.5, 0.0, 1.0) ** 2.6
        * np.clip(r_frac * 1.35, 0.0, 1.0)
        * np.clip(1.05 - r_frac * 0.92, 0.0, 1.0)
    )
    veins = np.clip(vein_soft * 0.62 + radial_marb * 0.30 + halo_mask * 0.36, 0.0, 1.0)

    # Colors (sRGB 0..1) — natural juicy fresh-cut strawberry palette!
    col_rim = np.array([0.46, 0.018, 0.032], dtype=np.float32)     # deep ruby cortex rind
    col_flesh = np.array([0.82, 0.055, 0.072], dtype=np.float32)   # juicy saturated crimson flesh
    col_inner = np.array([0.92, 0.24, 0.24], dtype=np.float32)     # vivid coral inner tissue
    col_vein = np.array([0.99, 0.76, 0.70], dtype=np.float32)      # soft pale rose vascular streak
    col_core = np.array([0.99, 0.89, 0.81], dtype=np.float32)      # warm creamy pith core
    col_cavity = np.array([0.84, 0.66, 0.58], dtype=np.float32)    # slightly recessed pith crease

    t_edge = np.clip((r_frac - 0.20) / 0.68 + macro_soft * 0.14, 0.0, 1.0)[..., None]
    rgb = col_inner * (1.0 - t_edge) + col_flesh * t_edge
    t_rim = np.clip((r_frac - 0.72) / 0.30 + cell_soft * 0.08, 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - t_rim) + col_rim * t_rim
    # Juicy mottled cellular pockets (darker ruby translucent pools + brighter wet reflections)
    mottle = np.clip(1.0 + cell_soft[..., None] * 0.26 + fine_soft[..., None] * 0.14 + macro_soft[..., None] * 0.10, 0.68, 1.24)
    rgb *= mottle
    # Layer soft feathered vascular streaks & halo
    rgb = rgb * (1.0 - veins[..., None] * 0.52) + col_vein * (veins[..., None] * 0.52)
    # Layer creamy irregular central pith core
    rgb = rgb * (1.0 - core_mask[..., None] * 0.90) + col_core * (core_mask[..., None] * 0.90)
    # Subtle fibrous slightly darker shadow inside center pith hollow
    hollow = np.exp(-((yw / 0.0014) ** 2 + ((zw - 0.0028) / 0.0072) ** 2))
    rgb = rgb * (1.0 - hollow[..., None] * 0.36) + col_cavity * (hollow[..., None] * 0.36)
    # Subtle pale cream-green blush right under calyx neck
    neck = np.clip((z_norm - 0.87) / 0.13, 0.0, 1.0) * (1.0 - np.clip(r_frac - 0.25, 0.0, 1.0))
    rgb = rgb * (1.0 - neck[..., None] * 0.50) + np.array([0.92, 0.89, 0.74], dtype=np.float32) * (neck[..., None] * 0.50)

    albedo_path = TEX_DIR / "flesh_albedo.png"
    _save_png(albedo_path, rgb, is_rgb=True)

    rough = 0.065 + 0.26 * core_mask + 0.08 * veins + 0.03 * np.abs(n2) + fine_soft * 0.06
    rough = np.clip(rough, 0.055, 0.40)
    rough_path = TEX_DIR / "flesh_roughness.png"
    _save_png(rough_path, rough, is_rgb=False)

    bump = 0.50 + 0.26 * veins - 0.22 * hollow + 0.16 * cell_soft + 0.12 * fine_soft + 0.05 * n1
    bump = np.clip(bump, 0.0, 1.0)
    bump_path = TEX_DIR / "flesh_bump.png"
    _save_png(bump_path, bump, is_rgb=False)

    return albedo_path, rough_path, bump_path


def _load_image_packed(path: Path, colorspace: str):
    existing = bpy.data.images.get(path.name)
    if existing is not None:
        bpy.data.images.remove(existing)
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = colorspace
    img.pack()
    return img


# ---------------------------------------------------------------------------
# Shader Builder Utilities
# ---------------------------------------------------------------------------

def _reset_material(name: str):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (550, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf, out


# ---------------------------------------------------------------------------
# Materials (Principled BSDF)
# ---------------------------------------------------------------------------

def build_materials() -> dict:
    albedo_p, rough_p, bump_p = generate_flesh_textures(1024)
    mats = {}

    # 1. Strawberry Skin
    mat, nt, bsdf, _ = _reset_material("Mat_Strawberry_Skin")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-950, 0)

    attr_h = nt.nodes.new("ShaderNodeAttribute")
    attr_h.attribute_name = "height_u"
    attr_h.location = (-750, 320)

    attr_d = nt.nodes.new("ShaderNodeAttribute")
    attr_d.attribute_name = "dimple_mask"
    attr_d.location = (-750, -80)

    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.location = (-750, 120)
    noise_macro.inputs["Scale"].default_value = 95.0
    noise_macro.inputs["Detail"].default_value = 6.0
    noise_macro.inputs["Roughness"].default_value = 0.58
    nt.links.new(tex_coord.outputs["Object"], noise_macro.inputs["Vector"])

    noise_micro = nt.nodes.new("ShaderNodeTexNoise")
    noise_micro.location = (-750, -340)
    noise_micro.inputs["Scale"].default_value = 780.0
    noise_micro.inputs["Detail"].default_value = 4.0
    noise_micro.inputs["Roughness"].default_value = 0.62
    nt.links.new(tex_coord.outputs["Object"], noise_micro.inputs["Vector"])

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.location = (-750, -560)
    vor.feature = "F1"
    vor.inputs["Scale"].default_value = 1150.0
    nt.links.new(tex_coord.outputs["Object"], vor.inputs["Vector"])

    # Slight height jitter so calyx collar fades naturally
    mix_h = nt.nodes.new("ShaderNodeMath")
    mix_h.operation = "ADD"
    mix_h.location = (-500, 260)
    nt.links.new(attr_h.outputs["Fac"], mix_h.inputs[0])

    n_jit = nt.nodes.new("ShaderNodeMapRange")
    n_jit.location = (-540, 100)
    n_jit.inputs["To Min"].default_value = -0.045
    n_jit.inputs["To Max"].default_value = 0.045
    nt.links.new(noise_macro.outputs["Fac"], n_jit.inputs["Value"])
    nt.links.new(n_jit.outputs["Result"], mix_h.inputs[1])

    # Color ramp: vibrant sun-ripened berry red (#B3122E feel), deep ruby shoulders, tight rosy collar
    ramp_skin = nt.nodes.new("ShaderNodeValToRGB")
    ramp_skin.location = (-260, 320)
    elts = ramp_skin.color_ramp.elements
    elts[0].position = 0.0
    elts[0].color = (0.64, 0.015, 0.025, 1.0)  # vivid sun-ripe scarlet tip
    elts[1].position = 0.48
    elts[1].color = (0.44, 0.008, 0.016, 1.0)  # luscious rich berry red belly
    e2 = elts.new(0.81)
    e2.color = (0.24, 0.004, 0.010, 1.0)       # deep ruby shoulders
    e3 = elts.new(0.925)
    e3.color = (0.56, 0.085, 0.068, 1.0)       # tight rosy-red calyx transition
    e4 = elts.new(0.98)
    e4.color = (0.80, 0.56, 0.40, 1.0)         # subtle pale calyx seat hidden beneath sepals
    nt.links.new(mix_h.outputs["Value"], ramp_skin.inputs["Fac"])

    # Darken slightly deep inside each dimple pit for crisp micro-contrast
    ramp_dim_col = nt.nodes.new("ShaderNodeValToRGB")
    ramp_dim_col.location = (-260, 40)
    ramp_dim_col.color_ramp.elements[0].position = 0.0
    ramp_dim_col.color_ramp.elements[0].color = (0.45, 0.25, 0.25, 1.0)
    ramp_dim_col.color_ramp.elements[1].position = 0.85
    ramp_dim_col.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(attr_d.outputs["Fac"], ramp_dim_col.inputs["Fac"])

    col_mult = nt.nodes.new("ShaderNodeMix")
    col_mult.data_type = "RGBA"
    col_mult.blend_type = "MULTIPLY"
    col_mult.inputs["Factor"].default_value = 0.85
    col_mult.location = (160, 260)
    nt.links.new(ramp_skin.outputs["Color"], col_mult.inputs[6])
    nt.links.new(ramp_dim_col.outputs["Color"], col_mult.inputs[7])
    nt.links.new(col_mult.outputs[2], bsdf.inputs["Base Color"])

    # Roughness: 0.22 on glossy raised pillow ridges, 0.38..0.44 in dimple pockets
    r_map_dim = nt.nodes.new("ShaderNodeMapRange")
    r_map_dim.location = (-260, -160)
    r_map_dim.inputs["From Min"].default_value = 0.0
    r_map_dim.inputs["From Max"].default_value = 1.0
    r_map_dim.inputs["To Min"].default_value = 0.42
    r_map_dim.inputs["To Max"].default_value = 0.23
    nt.links.new(attr_d.outputs["Fac"], r_map_dim.inputs["Value"])

    r_add = nt.nodes.new("ShaderNodeMath")
    r_add.operation = "ADD"
    r_add.use_clamp = True
    r_add.location = (160, -100)
    r_jit = nt.nodes.new("ShaderNodeMapRange")
    r_jit.location = (-260, -340)
    r_jit.inputs["To Min"].default_value = -0.04
    r_jit.inputs["To Max"].default_value = 0.06
    nt.links.new(noise_macro.outputs["Fac"], r_jit.inputs["Value"])
    nt.links.new(r_map_dim.outputs["Result"], r_add.inputs[0])
    nt.links.new(r_jit.outputs["Result"], r_add.inputs[1])
    nt.links.new(r_add.outputs["Value"], bsdf.inputs["Roughness"])

    # Subsurface scattering scaled to real 4 cm berry — kept restrained so red stays deep ruby!
    bsdf.inputs["Subsurface Weight"].default_value = 0.24
    bsdf.inputs["Subsurface Scale"].default_value = 0.0032
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.16, 0.09)
    bsdf.inputs["Specular IOR Level"].default_value = 0.50
    bsdf.inputs["IOR"].default_value = 1.44
    bsdf.inputs["Coat Weight"].default_value = 0.22
    bsdf.inputs["Coat Roughness"].default_value = 0.14
    bsdf.inputs["Coat IOR"].default_value = 1.38

    # Fine cellular skin bump
    bump_mix = nt.nodes.new("ShaderNodeMath")
    bump_mix.operation = "MULTIPLY_ADD"
    bump_mix.location = (-260, -540)
    bump_mix.inputs[1].default_value = 0.55
    nt.links.new(noise_micro.outputs["Fac"], bump_mix.inputs[0])
    nt.links.new(vor.outputs["Distance"], bump_mix.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (220, -420)
    bump.inputs["Strength"].default_value = 0.165
    bump.inputs["Distance"].default_value = 0.00026
    nt.links.new(bump_mix.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mats["skin"] = mat

    # 2. Achenes (Yellow -> Olive -> Red-Brown per-instance color via obj.color!)
    mat, nt, bsdf, _ = _reset_material("Mat_Strawberry_Achene")
    obj_info = nt.nodes.new("ShaderNodeObjectInfo")
    obj_info.location = (-600, 180)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-360, 180)
    nt.links.new(obj_info.outputs["Color"], sep.inputs["Color"])

    ramp_seed = nt.nodes.new("ShaderNodeValToRGB")
    ramp_seed.location = (-120, 200)
    se = ramp_seed.color_ramp.elements
    se[0].position = 0.0
    se[0].color = (0.58, 0.36, 0.045, 1.0)   # rich warm golden yellow
    se[1].position = 0.44
    se[1].color = (0.34, 0.22, 0.032, 1.0)   # olive-bronze
    e_s2 = se.new(0.76)
    e_s2.color = (0.24, 0.085, 0.018, 1.0)   # toasted chestnut-amber
    e_s3 = se.new(1.0)
    e_s3.color = (0.14, 0.028, 0.010, 1.0)   # deep mahogany red-brown
    nt.links.new(sep.outputs["Red"], ramp_seed.inputs["Fac"])
    nt.links.new(ramp_seed.outputs["Color"], bsdf.inputs["Base Color"])

    sr_map = nt.nodes.new("ShaderNodeMapRange")
    sr_map.location = (-120, -60)
    sr_map.inputs["To Min"].default_value = 0.20
    sr_map.inputs["To Max"].default_value = 0.34
    nt.links.new(sep.outputs["Green"], sr_map.inputs["Value"])
    nt.links.new(sr_map.outputs["Result"], bsdf.inputs["Roughness"])
    bsdf.inputs["Coat Weight"].default_value = 0.36
    bsdf.inputs["Coat Roughness"].default_value = 0.11
    bsdf.inputs["Subsurface Weight"].default_value = 0.08
    bsdf.inputs["Subsurface Scale"].default_value = 0.0005
    mats["achene"] = mat

    # 3. Calyx Leaves (Two-tone green + vein bump + back translucency)
    mat, nt, bsdf, _ = _reset_material("Mat_Strawberry_Leaf")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-950, 0)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-720, 340)
    attr_g = nt.nodes.new("ShaderNodeAttribute")
    attr_g.attribute_name = "sepal_grad"
    attr_g.location = (-720, 140)
    attr_sid = nt.nodes.new("ShaderNodeAttribute")
    attr_sid.attribute_name = "sepal_id"
    attr_sid.location = (-720, -40)

    # Leaf veins along UV
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-720, -280)
    mapping.inputs["Scale"].default_value = (12.0, 26.0, 1.0)
    nt.links.new(tc.outputs["UV"], mapping.inputs["Vector"])

    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.location = (-480, -280)
    wave.wave_type = "BANDS"
    wave.bands_direction = "DIAGONAL"
    wave.inputs["Scale"].default_value = 2.6
    wave.inputs["Distortion"].default_value = 2.4
    wave.inputs["Detail"].default_value = 3.0
    nt.links.new(mapping.outputs["Vector"], wave.inputs["Vector"])

    l_noise = nt.nodes.new("ShaderNodeTexNoise")
    l_noise.location = (-480, -520)
    l_noise.inputs["Scale"].default_value = 180.0
    l_noise.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], l_noise.inputs["Vector"])

    ramp_leaf = nt.nodes.new("ShaderNodeValToRGB")
    ramp_leaf.location = (-360, 140)
    le = ramp_leaf.color_ramp.elements
    le[0].position = 0.0
    le[0].color = (0.068, 0.215, 0.022, 1.0)   # vivid fresh calyx base green
    le[1].position = 0.55
    le[1].color = (0.018, 0.118, 0.012, 1.0)   # deep lush saturated leaf green
    e_l2 = le.new(0.92)
    e_l2.color = (0.036, 0.088, 0.011, 1.0)    # crisp olive-green tip
    nt.links.new(attr_g.outputs["Fac"], ramp_leaf.inputs["Fac"])

    # Two-tone green using normal Z (top face rich deep green, downward underside slightly lighter fresh green!)
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_n.location = (-480, 340)
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    under_map = nt.nodes.new("ShaderNodeMapRange")
    under_map.location = (-260, 340)
    under_map.inputs["From Min"].default_value = -0.35
    under_map.inputs["From Max"].default_value = 0.25
    under_map.inputs["To Min"].default_value = 0.48
    under_map.inputs["To Max"].default_value = 0.0
    nt.links.new(sep_n.outputs["Z"], under_map.inputs["Value"])

    # Per-sepal subtle color shift so the calyx feels organically grown
    hsv_var = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_var.location = (-100, 140)
    hsv_var.inputs["Saturation"].default_value = 1.16
    val_map = nt.nodes.new("ShaderNodeMapRange")
    val_map.location = (-360, -40)
    val_map.inputs["To Min"].default_value = 0.80
    val_map.inputs["To Max"].default_value = 1.18
    nt.links.new(attr_sid.outputs["Fac"], val_map.inputs["Value"])
    nt.links.new(val_map.outputs["Result"], hsv_var.inputs["Value"])
    nt.links.new(ramp_leaf.outputs["Color"], hsv_var.inputs["Color"])

    mix_tone = nt.nodes.new("ShaderNodeMix")
    mix_tone.data_type = "RGBA"
    mix_tone.location = (140, 220)
    nt.links.new(under_map.outputs["Result"], mix_tone.inputs["Factor"])
    nt.links.new(hsv_var.outputs["Color"], mix_tone.inputs[6])
    mix_tone.inputs[7].default_value = (0.055, 0.145, 0.028, 1.0)
    nt.links.new(mix_tone.outputs[2], bsdf.inputs["Base Color"])

    lr_map = nt.nodes.new("ShaderNodeMapRange")
    lr_map.location = (140, -40)
    lr_map.inputs["To Min"].default_value = 0.30
    lr_map.inputs["To Max"].default_value = 0.50
    nt.links.new(l_noise.outputs["Fac"], lr_map.inputs["Value"])
    nt.links.new(lr_map.outputs["Result"], bsdf.inputs["Roughness"])

    bsdf.inputs["Subsurface Weight"].default_value = 0.22
    bsdf.inputs["Subsurface Scale"].default_value = 0.0014
    bsdf.inputs["Subsurface Radius"].default_value = (0.42, 0.96, 0.16)
    bsdf.inputs["Coat Weight"].default_value = 0.18
    bsdf.inputs["Coat Roughness"].default_value = 0.22

    l_bump = nt.nodes.new("ShaderNodeBump")
    l_bump.location = (240, -340)
    l_bump.inputs["Strength"].default_value = 0.38
    l_bump.inputs["Distance"].default_value = 0.00050
    nt.links.new(wave.outputs["Fac"], l_bump.inputs["Height"])
    nt.links.new(l_bump.outputs["Normal"], bsdf.inputs["Normal"])
    mats["leaf"] = mat

    # 4. Stem + Cut End Pith
    mat, nt, bsdf, _ = _reset_material("Mat_Strawberry_Stem")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-600, 0)
    wave_s = nt.nodes.new("ShaderNodeTexWave")
    wave_s.location = (-360, -160)
    wave_s.bands_direction = "X"
    wave_s.inputs["Scale"].default_value = 18.0
    wave_s.inputs["Distortion"].default_value = 1.6
    nt.links.new(tc.outputs["UV"], wave_s.inputs["Vector"])
    bsdf.inputs["Base Color"].default_value = (0.048, 0.135, 0.022, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.56
    bsdf.inputs["Subsurface Weight"].default_value = 0.16
    bsdf.inputs["Subsurface Scale"].default_value = 0.0016
    bsdf.inputs["Subsurface Radius"].default_value = (0.45, 0.88, 0.20)
    sb = nt.nodes.new("ShaderNodeBump")
    sb.location = (120, -160)
    sb.inputs["Strength"].default_value = 0.18
    sb.inputs["Distance"].default_value = 0.00025
    nt.links.new(wave_s.outputs["Fac"], sb.inputs["Height"])
    nt.links.new(sb.outputs["Normal"], bsdf.inputs["Normal"])
    mats["stem"] = mat

    mat, nt, bsdf, _ = _reset_material("Mat_Strawberry_Stem_Pith")
    bsdf.inputs["Base Color"].default_value = (0.58, 0.64, 0.34, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.68
    bsdf.inputs["Subsurface Weight"].default_value = 0.25
    mats["stem_pith"] = mat

    # 5. Fine Plant Hairs (Trichomes)
    mat, nt, bsdf, _ = _reset_material("Mat_Plant_Hair")
    bsdf.inputs["Base Color"].default_value = (0.78, 0.84, 0.68, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.42
    bsdf.inputs["Subsurface Weight"].default_value = 0.60
    bsdf.inputs["Subsurface Scale"].default_value = 0.001
    bsdf.inputs["Alpha"].default_value = 0.78
    mats["hair"] = mat

    # 6. Water Droplets (IOR 1.333)
    mat, nt, bsdf, _ = _reset_material("Mat_Water_Droplet")
    bsdf.inputs["Base Color"].default_value = (0.99, 0.995, 1.0, 1.0)
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    bsdf.inputs["IOR"].default_value = 1.333
    bsdf.inputs["Roughness"].default_value = 0.012
    bsdf.inputs["Specular IOR Level"].default_value = 0.50
    bsdf.inputs["Coat Weight"].default_value = 0.30
    bsdf.inputs["Coat Roughness"].default_value = 0.01
    mats["droplet"] = mat

    # 7. Cut Interior Flesh (Anatomical textures from exact achene layout!)
    mat, nt, bsdf, _ = _reset_material("Mat_Strawberry_Flesh")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-760, 0)

    tex_alb = nt.nodes.new("ShaderNodeTexImage")
    tex_alb.location = (-400, 260)
    tex_alb.image = _load_image_packed(albedo_p, "sRGB")
    tex_alb.extension = "EXTEND"
    nt.links.new(tc.outputs["UV"], tex_alb.inputs["Vector"])
    nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])

    tex_r = nt.nodes.new("ShaderNodeTexImage")
    tex_r.location = (-400, -20)
    tex_r.image = _load_image_packed(rough_p, "Non-Color")
    tex_r.extension = "EXTEND"
    nt.links.new(tc.outputs["UV"], tex_r.inputs["Vector"])
    nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

    tex_b = nt.nodes.new("ShaderNodeTexImage")
    tex_b.location = (-400, -300)
    tex_b.image = _load_image_packed(bump_p, "Non-Color")
    tex_b.extension = "EXTEND"
    nt.links.new(tc.outputs["UV"], tex_b.inputs["Vector"])

    fb = nt.nodes.new("ShaderNodeBump")
    fb.location = (120, -240)
    fb.inputs["Strength"].default_value = 0.30
    fb.inputs["Distance"].default_value = 0.00040
    nt.links.new(tex_b.outputs["Color"], fb.inputs["Height"])
    nt.links.new(fb.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Subsurface Weight"].default_value = 0.44
    bsdf.inputs["Subsurface Scale"].default_value = 0.0045
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.28, 0.18)
    bsdf.inputs["IOR"].default_value = 1.38
    bsdf.inputs["Coat Weight"].default_value = 0.85
    bsdf.inputs["Coat Roughness"].default_value = 0.038
    mats["flesh"] = mat

    return mats


# ---------------------------------------------------------------------------
# World Studio HDRI + 3-Point Softbox Rig + Camera
# ---------------------------------------------------------------------------

def _get_col(name: str):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def _clear_collection(name: str):
    col = bpy.data.collections.get(name)
    if col is None:
        return
    for obj in list(col.objects):
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data and data.users == 0:
            if isinstance(data, bpy.types.Light):
                bpy.data.lights.remove(data)
            elif isinstance(data, bpy.types.Camera):
                bpy.data.cameras.remove(data)


def _aim_object_at(obj, target: Vector):
    direction = (target - obj.location).normalized()
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def setup_world_and_lighting():
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (500, 0)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (220, 0)

    if HDRI_PATH.exists():
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.location = (-160, 0)
        img = bpy.data.images.get(HDRI_PATH.name) or bpy.data.images.load(str(HDRI_PATH))
        img.pack()
        env.image = img
        bg.inputs["Strength"].default_value = 0.22
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    else:
        # Clean soft neutral studio gradient fallback if HDRI unavailable
        bg.inputs["Color"].default_value = (0.14, 0.13, 0.12, 1.0)
        bg.inputs["Strength"].default_value = 0.28

    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    _clear_collection("Studio_Rig")
    rig_col = _get_col("Studio_Rig")
    target = Vector((0.0, 0.0, 0.002))

    light_specs = [
        # (name, pos, energy_W, color, size_x, size_y, spread_deg)
        ("Key_Warm",   (-0.18, -0.22, 0.16), 1.15, (1.00, 0.93, 0.86), 0.22, 0.28, 92.0),
        ("Fill_Cool",  ( 0.28, -0.18, 0.04), 0.22, (0.88, 0.93, 1.00), 0.34, 0.30, 120.0),
        ("Rim_Back_R", ( 0.11,  0.23, 0.14), 1.60, (1.00, 0.96, 0.90), 0.18, 0.24, 80.0),
        ("Rim_Back_L", (-0.19,  0.20, 0.06), 0.88, (1.00, 0.94, 0.88), 0.16, 0.22, 85.0),
        ("Top_Leaf",   ( 0.02, -0.05, 0.28), 0.22, (0.98, 0.99, 1.00), 0.22, 0.22, 98.0),
    ]

    for name, pos, energy, color, sx, sy, spread_deg in light_specs:
        ldata = bpy.data.lights.new(name + "_Data", type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.shape = "RECTANGLE"
        ldata.size = sx
        ldata.size_y = sy
        if hasattr(ldata, "spread"):
            ldata.spread = math.radians(spread_deg)
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = Vector(pos)
        _aim_object_at(lobj, target)
        rig_col.objects.link(lobj)

    # Desktop Camera (90 mm lens, controlled DoF)
    cam_obj = bpy.data.objects.get("Camera")
    if cam_obj is None:
        cam_data = bpy.data.cameras.new("Camera_Data")
        cam_obj = bpy.data.objects.new("Camera", cam_data)
        rig_col.objects.link(cam_obj)
    else:
        for c in list(cam_obj.users_collection):
            c.objects.unlink(cam_obj)
        rig_col.objects.link(cam_obj)

    cam_obj.data.lens = 90.0
    cam_obj.data.sensor_width = 36.0
    cam_obj.data.clip_start = 0.001
    cam_obj.data.clip_end = 10.0
    cam_obj.data.dof.use_dof = True
    cam_obj.data.dof.aperture_fstop = 8.0
    cam_obj.location = Vector((0.068, -0.205, 0.052))
    _aim_object_at(cam_obj, target)
    cam_obj.data.dof.focus_distance = (cam_obj.location - target).length
    scene.camera = cam_obj


def configure_render_cycles(width: int = 1280, height: int = 720, samples: int = 64):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    cprefs = bpy.context.preferences.addons["cycles"].preferences
    cprefs.compute_device_type = "OPTIX"
    cprefs.get_devices()
    any_gpu = False
    for d in cprefs.devices:
        if d.type == "OPTIX":
            d.use = True
            any_gpu = True
        else:
            d.use = False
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
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.glossy_bounces = 4
    scene.cycles.diffuse_bounces = 4

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.12


if __name__ == "__main__":
    import model
    mats = build_materials()
    model.build_hero_strawberry(mats)
    setup_world_and_lighting()
    configure_render_cycles()
