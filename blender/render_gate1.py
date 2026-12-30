"""Rebuild hero scene from scratch and render all Gate 1 inspection views headless."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import model
import materials

OUT_DIR = SCRIPT_DIR / "renders_gate1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BLEND_PATH = SCRIPT_DIR / "ritam.blend"


def set_mats(obj_name: str, mat_list):
    """Assign material slots WITHOUT calling .clear(), preserving polygon material_index!"""
    obj = bpy.data.objects.get(obj_name)
    if obj is None or obj.data is None:
        return
    slots = obj.data.materials
    while len(slots) < len(mat_list):
        slots.append(None)
    for idx, m in enumerate(mat_list):
        slots[idx] = m


def build_scene():
    # Step 1: Build geometry first so ritam_meta.json matches the exact achenes/bounds
    meta = model.build_hero_strawberry()
    print(f"Built berry: {meta['body_verts']} verts, {meta['achene_count']} achenes, {meta['droplet_count']} droplets")

    # Step 2: Generate flesh textures & build materials
    mats = materials.build_materials()

    # Step 3: Assign materials to whole + halved berries
    set_mats("Berry_Whole_Body", [mats["skin"]])
    set_mats("Berry_Whole_Calyx", [mats["leaf"]])
    set_mats("Berry_Whole_Stem", [mats["stem"], mats["stem_pith"]])
    set_mats("Berry_Whole_Hairs", [mats["hair"]])
    set_mats("Berry_Whole_Droplets", [mats["droplet"]])

    achene_mesh = bpy.data.meshes.get("Ritam_Achene_Mesh")
    if achene_mesh:
        if len(achene_mesh.materials) == 0:
            achene_mesh.materials.append(mats["achene"])
        else:
            achene_mesh.materials[0] = mats["achene"]

    for side in ("L", "R"):
        set_mats(f"Berry_Half_{side}_Body", [mats["skin"], mats["flesh"]])
        set_mats(f"Berry_Half_{side}_Calyx", [mats["leaf"]])
        set_mats(f"Berry_Half_{side}_Stem", [mats["stem"], mats["stem_pith"]])
        set_mats(f"Berry_Half_{side}_Hairs", [mats["hair"]])
        set_mats(f"Berry_Half_{side}_Droplets", [mats["droplet"]])

    materials.setup_world_and_lighting()
    materials.configure_render_cycles(width=960, height=720, samples=40)
    # Explicit fast adaptive sampling & denoising
    bpy.context.scene.cycles.adaptive_threshold = 0.02
    try:
        bpy.context.scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass

    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    print(f"Saved {BLEND_PATH}")


def aim(cam, pos, tgt, fstop=10.0, lens=90.0):
    cam.location = Vector(pos)
    d = (Vector(tgt) - cam.location).normalized()
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    cam.data.dof.use_dof = True
    cam.data.dof.aperture_fstop = fstop
    cam.data.dof.focus_distance = (cam.location - Vector(tgt)).length


def render_shot(filename: str, vt: str = "AgX", look: str = "AgX - Punchy", exp: float = -0.35):
    scene = bpy.context.scene
    scene.view_settings.view_transform = vt
    scene.view_settings.exposure = exp
    try:
        scene.view_settings.look = look
    except Exception:
        scene.view_settings.look = "None"
    scene.render.filepath = str(OUT_DIR / filename)
    bpy.ops.render.render(write_still=True)


def render_all():
    scene = bpy.context.scene
    cam = scene.camera
    hl = bpy.data.objects["Berry_Half_L_Root"]
    hr = bpy.data.objects["Berry_Half_R_Root"]
    hl.location = (0, 0, 0); hl.rotation_euler = (0, 0, 0)
    hr.location = (0, 0, 0); hr.rotation_euler = (0, 0, 0)

    model.set_whole_visible(True)
    model.set_halves_visible(False)

    aim(cam, (0.0, -0.220, 0.010), (0.0, 0.0, 0.004), fstop=10.0, lens=90.0)
    render_shot("01_front_agx.png", "AgX", "AgX - Punchy", -0.12)

    aim(cam, (0.095, -0.195, 0.056), (0.0, 0.0, 0.004), fstop=10.0, lens=90.0)
    render_shot("02_three_quarter_agx.png", "AgX", "AgX - Punchy", -0.12)
    render_shot("02_three_quarter_standard.png", "Standard", "None", -0.72)

    aim(cam, (0.006, -0.052, 0.215), (0.0, 0.0, 0.014), fstop=14.0, lens=90.0)
    render_shot("03_top_agx.png", "AgX", "AgX - Punchy", -0.12)

    aim(cam, (-0.032, -0.082, 0.012), (-0.007, -0.016, 0.005), fstop=6.3, lens=100.0)
    render_shot("04_seed_macro_agx.png", "AgX", "AgX - Punchy", -0.12)

    model.set_whole_visible(False)
    model.set_halves_visible(True)
    hl.location = (-0.017, 0.0, 0.0)
    hl.rotation_euler = (0.0, 0.0, math.radians(-64.0))
    hr.location = ( 0.017, 0.0, 0.0)
    hr.rotation_euler = (0.0, 0.0, math.radians( 64.0))
    aim(cam, (0.0, -0.235, 0.014), (0.0, 0.0, 0.003), fstop=11.0, lens=90.0)
    render_shot("05_cut_face_agx.png", "AgX", "AgX - Punchy", -0.08)

    # Closed halves seam verification
    hl.location = (0, 0, 0); hl.rotation_euler = (0, 0, 0)
    hr.location = (0, 0, 0); hr.rotation_euler = (0, 0, 0)
    aim(cam, (0.0, -0.220, 0.010), (0.0, 0.0, 0.004), fstop=10.0, lens=90.0)
    render_shot("06_closed_halves_seam.png", "AgX", "AgX - Punchy", -0.12)

    # Reset scene to clean hero default and save
    model.set_whole_visible(True)
    model.set_halves_visible(False)
    aim(cam, (0.095, -0.195, 0.056), (0.0, 0.0, 0.004), fstop=10.0, lens=90.0)
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Punchy"
    scene.view_settings.exposure = -0.12
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    print("Gate 1 renders complete.")


if __name__ == "__main__":
    only_views = set(sys.argv[sys.argv.index("--") + 1:]) if "--" in sys.argv else set()
    build_scene()
    if only_views:
        scene = bpy.context.scene
        cam = scene.camera
        model.set_whole_visible(True)
        model.set_halves_visible(False)
        if "01" in only_views:
            aim(cam, (0.0, -0.220, 0.010), (0.0, 0.0, 0.004), fstop=10.0, lens=90.0)
            render_shot("01_front_agx.png", "AgX", "AgX - Punchy", -0.12)
        if "02" in only_views:
            aim(cam, (0.095, -0.195, 0.056), (0.0, 0.0, 0.004), fstop=10.0, lens=90.0)
            render_shot("02_three_quarter_agx.png", "AgX", "AgX - Punchy", -0.12)
        if "03" in only_views:
            aim(cam, (0.006, -0.052, 0.215), (0.0, 0.0, 0.014), fstop=14.0, lens=90.0)
            render_shot("03_top_agx.png", "AgX", "AgX - Punchy", -0.12)
        aim(cam, (0.095, -0.195, 0.056), (0.0, 0.0, 0.004), fstop=10.0, lens=90.0)
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
        scene.view_settings.exposure = -0.12
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    else:
        render_all()
