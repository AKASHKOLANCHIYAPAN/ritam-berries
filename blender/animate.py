"""Phase 2: 240-frame (24 fps) scroll-film animation & dual cameras for Ritam Berries.

Chapters:
  1-60   : Meet the berry   (slow 3/4 turn, gentle push-in, space LEFT)
  61-120 : Up close         (macro glide to achenes & droplets, focus pull, space RIGHT)
  121-180: Inside           (exact swap to halves on f121, open +/-64 deg, space BOTTOM)
  181-240: From our farm    (halves close, exact swap back on f202, pull back, 7-berry arc, space CENTER BOTTOM)

Uses pure Blender 5.3 keyframe_insert (zero deprecated action.fcurves calls).
Idempotent: safely re-runnable on ritam.blend.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
BLEND_PATH = SCRIPT_DIR / "ritam.blend"

FPS = 24
FRAME_START = 1
FRAME_END = 240
SWAP_OPEN_FRAME = 121
SWAP_CLOSE_FRAME = 202


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_col(name: str, parent=None):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        target = parent or bpy.context.scene.collection
        target.children.link(col)
    return col


def _remove_col_recursive(name: str):
    col = bpy.data.collections.get(name)
    if col is None:
        return
    for ch in list(col.children):
        _remove_col_recursive(ch.name)
    for obj in list(col.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.collections.remove(col)


def _clear_anim(obj):
    if obj and obj.animation_data:
        obj.animation_data_clear()


def _aim_quat(pos: Vector, target: Vector):
    return (target - pos).normalized().to_track_quat("-Z", "Y").to_euler()


def _set_constant_vis(obj, frame: int, visible: bool):
    """Keyframe viewport + render visibility cleanly without interpolation drift."""
    obj.hide_viewport = not visible
    obj.hide_render = not visible
    obj.keyframe_insert(data_path="hide_viewport", frame=frame)
    obj.keyframe_insert(data_path="hide_render", frame=frame)


def _make_camera_rig(name: str, lens: float, width: int, height: int):
    rig_col = _get_col("Studio_Rig")
    cam_obj = bpy.data.objects.get(name)
    if cam_obj is None:
        cam_data = bpy.data.cameras.new(name + "_Data")
        cam_obj = bpy.data.objects.new(name, cam_data)
        rig_col.objects.link(cam_obj)
    else:
        for c in list(cam_obj.users_collection):
            c.objects.unlink(cam_obj)
        rig_col.objects.link(cam_obj)
    _clear_anim(cam_obj)
    if cam_obj.data.animation_data:
        cam_obj.data.animation_data_clear()

    cam_obj.data.lens = lens
    cam_obj.data.sensor_fit = "HORIZONTAL"
    cam_obj.data.sensor_width = 36.0
    cam_obj.data.clip_start = 0.001
    cam_obj.data.clip_end = 15.0
    cam_obj.data.dof.use_dof = True
    cam_obj.data.dof.aperture_fstop = 10.0

    # Target Empty makes camera aim silky smooth & continuous with ZERO gimbal flips!
    tgt_name = name + "_Target"
    tgt_obj = bpy.data.objects.get(tgt_name)
    if tgt_obj is None:
        tgt_obj = bpy.data.objects.new(tgt_name, None)
        tgt_obj.empty_display_size = 0.008
        rig_col.objects.link(tgt_obj)
    _clear_anim(tgt_obj)

    for con in list(cam_obj.constraints):
        cam_obj.constraints.remove(con)
    track = cam_obj.constraints.new("TRACK_TO")
    track.target = tgt_obj
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    return cam_obj, tgt_obj


def _key_cam(cam_obj, tgt_obj, frame: int, pos, tgt, lens=None, fstop=None, focus_dist=None):
    cam_obj.location = Vector(pos)
    cam_obj.keyframe_insert(data_path="location", frame=frame)
    tgt_obj.location = Vector(tgt)
    tgt_obj.keyframe_insert(data_path="location", frame=frame)
    if lens is not None:
        cam_obj.data.lens = lens
        cam_obj.data.keyframe_insert(data_path="lens", frame=frame)
    if fstop is not None:
        cam_obj.data.dof.aperture_fstop = fstop
        cam_obj.data.dof.keyframe_insert(data_path="aperture_fstop", frame=frame)
    if focus_dist is not None:
        cam_obj.data.dof.focus_distance = focus_dist
        cam_obj.data.dof.keyframe_insert(data_path="focus_distance", frame=frame)


# ---------------------------------------------------------------------------
# Build 6 Varied Arc Berries (Linked Mesh Data -> Ultra Fast & Low Memory!)
# ---------------------------------------------------------------------------

def build_arc_berries():
    """Create 6 linked-instance strawberry clones around Hero_Whole for Chapter 4."""
    _remove_col_recursive("Arc_Berries")
    arc_col = _get_col("Arc_Berries")

    whole_col = bpy.data.collections.get("Hero_Whole")
    if whole_col is None:
        raise RuntimeError("Hero_Whole collection missing; run model.py first.")

    src_parts = [
        bpy.data.objects.get("Berry_Whole_Body"),
        bpy.data.objects.get("Berry_Whole_Calyx"),
        bpy.data.objects.get("Berry_Whole_Stem"),
        bpy.data.objects.get("Berry_Whole_Hairs"),
        bpy.data.objects.get("Berry_Whole_Droplets"),
    ]
    src_parts = [o for o in src_parts if o is not None]
    seed_col = bpy.data.collections.get("Hero_Whole_Achenes")
    seed_objs = list(seed_col.objects) if seed_col else []

    # Final sweeping crescent arc positions (x, y, z), scale, euler(deg)
    # Designed around Hero at (0, 0, 0) so the whole arc sweeps gracefully across upper 65%!
    arc_specs = [
        # (name, final_pos, start_offset, scale, rot_deg)
        ("Arc_01", (-0.044,  0.012,  0.008), (-0.095,  0.055,  0.042), 0.90, ( 10, -18,  28)),
        ("Arc_02", ( 0.044,  0.011,  0.009), ( 0.098,  0.052,  0.044), 0.92, ( -6,  16, -34)),
        ("Arc_03", (-0.084,  0.032,  0.022), (-0.155,  0.088,  0.068), 0.84, ( 14, -26,  64)),
        ("Arc_04", ( 0.084,  0.030,  0.024), ( 0.158,  0.084,  0.065), 0.82, (-12,  24, -58)),
        ("Arc_05", (-0.118,  0.058,  0.040), (-0.210,  0.120,  0.098), 0.78, ( 18, -32, 112)),
        ("Arc_06", ( 0.118,  0.056,  0.042), ( 0.215,  0.118,  0.095), 0.76, ( -8,  28, -108)),
    ]

    roots = []
    for name, final_pos, start_off, sc, rot_deg in arc_specs:
        sub_col = _get_col(name, arc_col)
        root = bpy.data.objects.new(name + "_Root", None)
        root.empty_display_size = 0.01
        sub_col.objects.link(root)

        all_children = []
        for src in src_parts:
            dup = bpy.data.objects.new(f"{name}_{src.name.split('_')[-1]}", src.data)
            dup.parent = root
            sub_col.objects.link(dup)
            all_children.append(dup)

        # Clone achene instances sharing the exact same Ritam_Achene_Mesh & original seed colors
        for s_obj in seed_objs:
            dup_s = bpy.data.objects.new(f"{name}_{s_obj.name}", s_obj.data)
            dup_s.matrix_local = s_obj.matrix_world.copy()
            dup_s.color = s_obj.color
            dup_s.parent = root
            sub_col.objects.link(dup_s)
            all_children.append(dup_s)

        # Hidden cleanly until Frame 196 when they drift gracefully into the arc!
        _set_constant_vis(root, FRAME_START, False)
        _set_constant_vis(root, 195, False)
        _set_constant_vis(root, 196, True)
        for ch in all_children:
            _set_constant_vis(ch, FRAME_START, False)
            _set_constant_vis(ch, 195, False)
            _set_constant_vis(ch, 196, True)

        # Animate smooth drift-in + gentle living rotation
        start_pos = Vector(start_off)
        end_pos = Vector(final_pos)
        end_rot = Euler([math.radians(a) for a in rot_deg], "XYZ")
        start_rot = Euler([math.radians(a + d) for a, d in zip(rot_deg, (-14, 18, -32))], "XYZ")

        root.scale = Vector((sc * 0.65, sc * 0.65, sc * 0.65))
        root.location = start_pos
        root.rotation_euler = start_rot
        root.keyframe_insert(data_path="location", frame=196)
        root.keyframe_insert(data_path="rotation_euler", frame=196)
        root.keyframe_insert(data_path="scale", frame=196)

        root.scale = Vector((sc, sc, sc))
        root.location = end_pos
        root.rotation_euler = end_rot
        root.keyframe_insert(data_path="location", frame=240)
        root.keyframe_insert(data_path="rotation_euler", frame=240)
        root.keyframe_insert(data_path="scale", frame=240)

        roots.append(root)
    return roots


# ---------------------------------------------------------------------------
# Hero Whole & Halves Swap + Open/Close Choreography
# ---------------------------------------------------------------------------

def animate_hero_and_halves():
    whole_root = bpy.data.objects["Berry_Whole_Root"]
    hl = bpy.data.objects["Berry_Half_L_Root"]
    hr = bpy.data.objects["Berry_Half_R_Root"]
    _clear_anim(whole_root)
    _clear_anim(hl)
    _clear_anim(hr)

    whole_col = bpy.data.collections["Hero_Whole"]
    halves_col = bpy.data.collections["Hero_Halves"]
    # Ensure collections themselves stay enabled so child keyframes govern visibility cleanly
    whole_col.hide_viewport = False
    whole_col.hide_render = False
    halves_col.hide_viewport = False
    halves_col.hide_render = False

    whole_objs = [o for o in whole_col.all_objects if o is not None]
    half_objs = [o for o in halves_col.all_objects if o is not None]
    for o in whole_objs + half_objs:
        _clear_anim(o)

    # Swap visibility cleanly on exact overlap frames (121: Whole -> Halves, 202: Halves -> Whole)
    for o in whole_objs:
        _set_constant_vis(o, 1, True)
        _set_constant_vis(o, SWAP_OPEN_FRAME - 1, True)
        _set_constant_vis(o, SWAP_OPEN_FRAME, False)
        _set_constant_vis(o, SWAP_CLOSE_FRAME - 1, False)
        _set_constant_vis(o, SWAP_CLOSE_FRAME, True)
        _set_constant_vis(o, FRAME_END, True)

    for o in half_objs:
        _set_constant_vis(o, 1, False)
        _set_constant_vis(o, SWAP_OPEN_FRAME - 1, False)
        _set_constant_vis(o, SWAP_OPEN_FRAME, True)
        _set_constant_vis(o, SWAP_CLOSE_FRAME - 1, True)
        _set_constant_vis(o, SWAP_CLOSE_FRAME, False)
        _set_constant_vis(o, FRAME_END, False)

    # Gentle alive hero rotation in Chapter 1, returning cleanly to exact (0,0,0) before swap at f121!
    whole_root.location = (0.0, 0.0, 0.0)
    whole_root.rotation_euler = (0.0, 0.0, math.radians(-14.0))
    whole_root.keyframe_insert(data_path="rotation_euler", frame=1)
    whole_root.rotation_euler = (0.0, 0.0, math.radians(16.0))
    whole_root.keyframe_insert(data_path="rotation_euler", frame=60)
    whole_root.rotation_euler = (0.0, 0.0, math.radians(0.0))
    whole_root.keyframe_insert(data_path="rotation_euler", frame=118)
    whole_root.rotation_euler = (0.0, 0.0, math.radians(0.0))
    whole_root.keyframe_insert(data_path="rotation_euler", frame=SWAP_OPEN_FRAME)
    whole_root.rotation_euler = (0.0, 0.0, math.radians(0.0))
    whole_root.keyframe_insert(data_path="rotation_euler", frame=SWAP_CLOSE_FRAME)
    whole_root.rotation_euler = (0.0, 0.0, math.radians(12.0))
    whole_root.keyframe_insert(data_path="rotation_euler", frame=240)

    # Halves start exact closed at (0,0,0) on f121, swing gracefully open by f162, hold till f178, close exact by f202
    for root, x_open, yaw_open in ((hl, -0.0175, -64.0), (hr, 0.0175, 64.0)):
        root.location = (0.0, 0.0, 0.0)
        root.rotation_euler = (0.0, 0.0, 0.0)
        root.keyframe_insert(data_path="location", frame=1)
        root.keyframe_insert(data_path="rotation_euler", frame=1)
        root.keyframe_insert(data_path="location", frame=SWAP_OPEN_FRAME)
        root.keyframe_insert(data_path="rotation_euler", frame=SWAP_OPEN_FRAME)

        root.location = (x_open, 0.0, 0.0)
        root.rotation_euler = (0.0, 0.0, math.radians(yaw_open))
        root.keyframe_insert(data_path="location", frame=160)
        root.keyframe_insert(data_path="rotation_euler", frame=160)

        root.location = (x_open * 1.04, 0.0, 0.0)
        root.rotation_euler = (0.0, 0.0, math.radians(yaw_open * 1.03))
        root.keyframe_insert(data_path="location", frame=178)
        root.keyframe_insert(data_path="rotation_euler", frame=178)

        root.location = (0.0, 0.0, 0.0)
        root.rotation_euler = (0.0, 0.0, 0.0)
        root.keyframe_insert(data_path="location", frame=SWAP_CLOSE_FRAME)
        root.keyframe_insert(data_path="rotation_euler", frame=SWAP_CLOSE_FRAME)


# ---------------------------------------------------------------------------
# Dual Cameras: Desktop (16:9) & Mobile (9:16 Portrait, Upper 60% Framing)
# ---------------------------------------------------------------------------

def animate_cameras():
    # ---- Desktop 16:9 Camera (90 mm hero lens, continuous eased path) ----
    cam_d, tgt_d = _make_camera_rig("Camera", lens=90.0, width=1600, height=900)

    # Ch 1 (1-60): Slow 3/4 turn, gentle push in, berry positioned RIGHT -> text LEFT
    _key_cam(cam_d, tgt_d, 1,   ( 0.078, -0.302, 0.062), (-0.028, 0.0, 0.008), lens=90.0, fstop=10.0, focus_dist=0.315)
    _key_cam(cam_d, tgt_d, 30,  ( 0.036, -0.284, 0.048), (-0.026, 0.0, 0.007), lens=90.0, fstop=9.5,  focus_dist=0.292)
    _key_cam(cam_d, tgt_d, 60,  (-0.026, -0.258, 0.032), (-0.022, 0.0, 0.006), lens=90.0, fstop=8.5,  focus_dist=0.262)

    # Ch 2 (61-120): Glide into macro of achenes & droplets on LEFT -> text RIGHT, focus pull!
    _key_cam(cam_d, tgt_d, 88,  (-0.030, -0.112, 0.015), ( 0.012, -0.015, 0.005), lens=98.0, fstop=6.0, focus_dist=0.102)
    _key_cam(cam_d, tgt_d, 108, (-0.032, -0.098, 0.012), ( 0.010, -0.016, 0.004), lens=100.0, fstop=5.6, focus_dist=0.086)
    # Glide smoothly back centered by frame 120-121 for clean vertical bisect reveal
    _key_cam(cam_d, tgt_d, 121, ( 0.000, -0.298, 0.024), ( 0.000, 0.0, 0.004), lens=90.0, fstop=10.0, focus_dist=0.298)

    # Ch 3 (121-180): Berry opens into two halves, cut faces turn to camera, generous top margin -> text BOTTOM
    _key_cam(cam_d, tgt_d, 155, ( 0.000, -0.352, 0.028), ( 0.000, 0.0, -0.001), lens=88.0, fstop=11.0, focus_dist=0.352)
    _key_cam(cam_d, tgt_d, 178, ( 0.000, -0.358, 0.028), ( 0.000, 0.0, -0.002), lens=88.0, fstop=11.0, focus_dist=0.358)

    # Ch 4 (181-240): Halves close, pull back gracefully into 7-berry arc HIGH -> text CENTER BOTTOM
    _key_cam(cam_d, tgt_d, 202, ( 0.020, -0.320, 0.036), ( 0.000, 0.0, 0.000), lens=88.0, fstop=11.0, focus_dist=0.322)
    _key_cam(cam_d, tgt_d, 240, ( 0.000, -0.680, 0.082), ( 0.000, 0.020, -0.008), lens=70.0, fstop=14.0, focus_dist=0.692)

    # ---- Mobile 9:16 Portrait Camera (subject kept in upper 60%!) ----
    cam_m, tgt_m = _make_camera_rig("Camera_Mobile", lens=85.0, width=900, height=1600)

    _key_cam(cam_m, tgt_m, 1,   ( 0.056, -0.238, 0.052), ( 0.000, 0.0, -0.024), lens=85.0, fstop=10.0, focus_dist=0.252)
    _key_cam(cam_m, tgt_m, 30,  ( 0.024, -0.222, 0.042), ( 0.000, 0.0, -0.022), lens=85.0, fstop=9.5,  focus_dist=0.232)
    _key_cam(cam_m, tgt_m, 60,  (-0.018, -0.205, 0.028), ( 0.000, 0.0, -0.020), lens=85.0, fstop=8.5,  focus_dist=0.212)

    # Ch 2 macro (keep macro droplet/seeds nicely framed inside upper 60% with breathing room!)
    _key_cam(cam_m, tgt_m, 92,  (-0.028, -0.148, 0.018), (-0.004, -0.014, -0.016), lens=90.0, fstop=6.0, focus_dist=0.136)
    _key_cam(cam_m, tgt_m, 108, (-0.030, -0.140, 0.016), (-0.005, -0.015, -0.016), lens=92.0, fstop=5.6, focus_dist=0.128)
    _key_cam(cam_m, tgt_m, 121, ( 0.000, -0.275, 0.022), ( 0.000, 0.0, -0.028), lens=85.0, fstop=10.0, focus_dist=0.275)

    # Ch 3 cut halves framed cleanly in upper 60%
    _key_cam(cam_m, tgt_m, 155, ( 0.000, -0.320, 0.026), ( 0.000, 0.0, -0.034), lens=82.0, fstop=11.0, focus_dist=0.320)
    _key_cam(cam_m, tgt_m, 178, ( 0.000, -0.328, 0.028), ( 0.000, 0.0, -0.036), lens=82.0, fstop=11.0, focus_dist=0.326)

    # Ch 4 arc pulled closer & centered in upper 58% so all 7 berries look bold and lush!
    _key_cam(cam_m, tgt_m, 202, ( 0.014, -0.310, 0.034), ( 0.000, 0.0, -0.032), lens=82.0, fstop=11.0, focus_dist=0.312)
    _key_cam(cam_m, tgt_m, 240, ( 0.000, -0.495, 0.068), ( 0.000, 0.022, -0.052), lens=50.0, fstop=14.0, focus_dist=0.510)

    bpy.context.scene.camera = cam_d
    return cam_d, cam_m


def setup_animation():
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = FRAME_START
    scene.frame_end = FRAME_END
    scene.frame_set(1)

    build_arc_berries()
    animate_hero_and_halves()
    animate_cameras()

    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    print(f"Animation saved to {BLEND_PATH} (frames {FRAME_START}-{FRAME_END} @ {FPS} fps).")


if __name__ == "__main__":
    setup_animation()
