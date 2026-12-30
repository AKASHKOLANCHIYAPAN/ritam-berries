"""Procedural hero strawberry builder for Ritam Berries (Blender 5.3+).

Builds:
  - Hero_Whole collection: Berry_Whole_Body (~56k verts, 190 dimples + raised rims),
    190 linked achene instances, 9-sepal calyx with thickness/midrib/serrations,
    tapered curved stem with pith cap, fine translucent hairs, and clinging droplets.
  - Hero_Halves collection: Berry_Half_L and Berry_Half_R bisected cleanly at X=0
    with dense concentric-ring filled cut faces mapped for realistic core/vascular flesh.

All builders are idempotent: re-running deletes and rebuilds named collections/objects.
Real-world scale: berry height ~4.0 cm (0.040 m), max diameter ~3.5 cm (0.035 m).
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.kdtree import KDTree

SCRIPT_DIR = Path(__file__).resolve().parent
META_PATH = SCRIPT_DIR / "ritam_meta.json"

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))

# Hand-tuned strawberry profile (r, z) in meters from blunt tip to calyx socket.
PROFILE_CTRL = [
    (0.0000, -0.0216),
    (0.0044, -0.0206),
    (0.0084, -0.0176),
    (0.0121, -0.0126),
    (0.0149, -0.0062),
    (0.0168,  0.0006),
    (0.0175,  0.0070),
    (0.0158,  0.0130),
    (0.0119,  0.0173),
    (0.0079,  0.0176),
    (0.0044,  0.0155),
    (0.0000,  0.0146),
]

N_SEG_THETA = 256
N_SEG_V = 220
N_ACHENES = 192
CUT_EXCL_HALF_WIDTH = 0.00082  # Keep seeds cleanly off the X=0 bisect plane


# ---------------------------------------------------------------------------
# Cleanup & Collection Helpers
# ---------------------------------------------------------------------------

def get_or_create_collection(name: str, parent=None):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        target = parent or bpy.context.scene.collection
        target.children.link(col)
    return col


def remove_collection_recursive(name: str) -> None:
    col = bpy.data.collections.get(name)
    if col is None:
        return
    for child in list(col.children):
        remove_collection_recursive(child.name)
    for obj in list(col.objects):
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and data.users == 0:
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Curve):
                bpy.data.curves.remove(data)
    bpy.data.collections.remove(col)


def remove_default_objects() -> None:
    for obj_name in ("Cube", "Light"):
        obj = bpy.data.objects.get(obj_name)
        if obj is not None:
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if data and data.users == 0:
                if isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)
                elif isinstance(data, bpy.types.Light):
                    bpy.data.lights.remove(data)


def link_exclusively(obj, col) -> None:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def smooth_mesh(mesh) -> None:
    if len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()


# ---------------------------------------------------------------------------
# Profile Curve & Asymmetry Field
# ---------------------------------------------------------------------------

def _catmull_rom(p0: float, p1: float, p2: float, p3: float, t: float) -> float:
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def sample_profile_dense(n_dense: int = 1024):
    """Return dense (r, z, s) arc-length parameterized profile samples."""
    pts = PROFILE_CTRL
    n = len(pts)
    raw = []
    steps_per_seg = max(4, n_dense // (n - 1))
    for i in range(n - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n - 1, i + 2)]
        for k in range(steps_per_seg):
            t = k / steps_per_seg
            r = max(0.0, _catmull_rom(p0[0], p1[0], p2[0], p3[0], t))
            z = _catmull_rom(p0[1], p1[1], p2[1], p3[1], t)
            raw.append((r, z))
    raw.append(pts[-1])

    s_vals = [0.0]
    area_vals = [0.0]
    for i in range(1, len(raw)):
        dr = raw[i][0] - raw[i - 1][0]
        dz = raw[i][1] - raw[i - 1][1]
        ds = math.hypot(dr, dz)
        r_mid = 0.5 * (raw[i][0] + raw[i - 1][0])
        s_vals.append(s_vals[-1] + ds)
        area_vals.append(area_vals[-1] + 2.0 * math.pi * r_mid * ds)
    return raw, s_vals, area_vals


def interp_by_table(table, vals, target: float):
    if target <= table[0]:
        return vals[0]
    if target >= table[-1]:
        return vals[-1]
    lo, hi = 0, len(table) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if table[mid] <= target:
            lo = mid
        else:
            hi = mid
    span = max(1e-12, table[hi] - table[lo])
    t = (target - table[lo]) / span
    return (
        vals[lo][0] * (1.0 - t) + vals[hi][0] * t,
        vals[lo][1] * (1.0 - t) + vals[hi][1] * t,
    )


def berry_surface_point(raw, s_vals, u_s: float, theta: float) -> Vector:
    """Evaluate berry point with low-frequency organic asymmetry."""
    s_total = s_vals[-1]
    r_base, z_base = interp_by_table(s_vals, raw, u_s * s_total)

    # Smooth envelope fading to 0 at tip and calyx pole
    env = math.sin(math.pi * min(1.0, max(0.0, u_s))) ** 0.85
    # Slight organic lobed fullness & shoulder swell
    radial_mod = (
        1.0
        + env * (
            0.032 * math.cos(2.0 * theta + 0.45)
            + 0.022 * math.sin(3.0 * theta - 0.8)
            + 0.012 * math.cos(5.0 * theta + 1.15)
            + 0.018 * math.sin(theta + 0.65)
        )
    )
    # Slight natural heart-like front/back flattening (slightly wider along X)
    rx_scale = 1.035
    ry_scale = 0.965
    r = r_base * radial_mod
    x = r * rx_scale * math.cos(theta)
    y = r * ry_scale * math.sin(theta)

    # Subtle curved axis lean and vertical shoulder tilt
    lean_x = 0.00055 * math.sin(math.pi * u_s) * (1.0 - 0.55 * u_s)
    lean_y = -0.00045 * math.sin(math.pi * u_s * 1.15)
    z_mod = 0.00042 * env * math.cos(theta - 0.5) + 0.00028 * env * math.sin(2.0 * theta + 0.9)

    return Vector((x + lean_x, y + lean_y, z_base + z_mod))


def berry_surface_normal(raw, s_vals, u_s: float, theta: float) -> Vector:
    eps_u = 1e-4
    eps_t = 1e-3
    u0 = max(1e-5, u_s - eps_u)
    u1 = min(1.0 - 1e-5, u_s + eps_u)
    pu = berry_surface_point(raw, s_vals, u1, theta) - berry_surface_point(raw, s_vals, u0, theta)
    pt = berry_surface_point(raw, s_vals, u_s, theta + eps_t) - berry_surface_point(raw, s_vals, u_s, theta - eps_t)
    n = pt.cross(pu)
    if n.length < 1e-12:
        return Vector((0.0, 0.0, 1.0 if u_s > 0.5 else -1.0))
    return n.normalized()


def berry_tangent_frame(normal: Vector):
    """Return (tangent_across, tangent_up_meridian, normal)."""
    up_ref = Vector((0.0, 0.0, 1.0))
    t_across = up_ref.cross(normal)
    if t_across.length < 1e-5:
        t_across = Vector((1.0, 0.0, 0.0)).cross(normal)
    t_across.normalize()
    t_up = normal.cross(t_across).normalized()
    return t_across, t_up, normal


# ---------------------------------------------------------------------------
# Area-Weighted Phyllotaxis Achene Placement
# ---------------------------------------------------------------------------

def generate_achene_specs(raw, s_vals, area_vals, seed: int = 42):
    rng = random.Random(seed)
    a_total = area_vals[-1]
    a_min = a_total * 0.010
    a_max = a_total * 0.855  # stop cleanly before the calyx socket collar

    s_to_area_pts = [(s, a) for s, a in zip(s_vals, area_vals)]
    s_total = s_vals[-1]

    candidates = []
    # Generate slightly more candidates to account for the narrow X=0 cut guard
    raw_count = int(N_ACHENES * 1.12)
    for i in range(raw_count):
        frac = (i + 0.5) / raw_count
        a_target = a_min + frac * (a_max - a_min)
        # Find u_s matching cumulative surface area
        lo, hi = 0, len(area_vals) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if area_vals[mid] <= a_target:
                lo = mid
            else:
                hi = mid
        span = max(1e-12, area_vals[hi] - area_vals[lo])
        t = (a_target - area_vals[lo]) / span
        s_val = s_vals[lo] * (1.0 - t) + s_vals[hi] * t
        u_s = max(0.038, min(0.845, s_val / s_total))

        theta = (i * GOLDEN_ANGLE + rng.uniform(-0.085, 0.085)) % (2.0 * math.pi)
        u_s = max(0.038, min(0.845, u_s + rng.uniform(-0.009, 0.009)))
        p = berry_surface_point(raw, s_vals, u_s, theta)
        # Keep seeds cleanly off the X=0 bisection plane so halves close perfectly
        if abs(p.x) < CUT_EXCL_HALF_WIDTH:
            # Push slightly away from X=0 to preserve even spacing near the rim
            push = CUT_EXCL_HALF_WIDTH * 1.15 - abs(p.x)
            sgn = 1.0 if (p.x >= 0.0) else -1.0
            delta_t = sgn * push / max(0.004, math.hypot(p.x, p.y))
            theta = (theta + delta_t * (1.0 if p.y >= 0.0 else -1.0)) % (2.0 * math.pi)
            p = berry_surface_point(raw, s_vals, u_s, theta)
            if abs(p.x) < CUT_EXCL_HALF_WIDTH:
                continue
        candidates.append([u_s, theta])

    # Relax positions slightly in 3D space so seeds never collide or show rows
    # Keep minimum distance ~3.3 mm on belly, slightly tighter (~2.6 mm) near tip
    for _ in range(18):
        pts = [berry_surface_point(raw, s_vals, u, th) for u, th in candidates]
        deltas = [[0.0, 0.0] for _ in candidates]
        for i in range(len(pts)):
            pi = pts[i]
            ui = candidates[i][0]
            min_d = 0.0025 + 0.0014 * min(1.0, ui / 0.45)
            for j in range(i + 1, len(pts)):
                pj = pts[j]
                uj = candidates[j][0]
                d_vec = pi - pj
                dist = d_vec.length
                req = 0.5 * (min_d + (0.0025 + 0.0014 * min(1.0, uj / 0.45)))
                if 1e-7 < dist < req:
                    push = (req - dist) * 0.45
                    d_dir = d_vec / dist
                    for idx, sgn in ((i, 1.0), (j, -1.0)):
                        u_k, th_k = candidates[idx]
                        n_k = berry_surface_normal(raw, s_vals, u_k, th_k)
                        ta, tu, _ = berry_tangent_frame(n_k)
                        r_loc = max(0.0035, math.hypot(pts[idx].x, pts[idx].y))
                        deltas[idx][0] += sgn * push * d_dir.dot(tu) / s_total
                        deltas[idx][1] += sgn * push * d_dir.dot(ta) / r_loc
        for i in range(len(candidates)):
            u_new = max(0.036, min(0.848, candidates[i][0] + deltas[i][0]))
            th_new = (candidates[i][1] + deltas[i][1]) % (2.0 * math.pi)
            p_try = berry_surface_point(raw, s_vals, u_new, th_new)
            if abs(p_try.x) >= CUT_EXCL_HALF_WIDTH:
                candidates[i][0] = u_new
                candidates[i][1] = th_new

    specs = []
    for idx, (u_s, theta) in enumerate(candidates):
        p = berry_surface_point(raw, s_vals, u_s, theta)
        n = berry_surface_normal(raw, s_vals, u_s, theta)
        # Slightly smaller dimples/seeds at the very tip
        size_env = 0.80 + 0.25 * math.sin(math.pi * min(1.0, max(0.0, (u_s - 0.02) / 0.90))) ** 0.55
        scale = size_env * rng.uniform(0.89, 1.12)
        # Color seed parameter (yellow -> olive -> amber -> red-brown)
        # Stored in obj.color.r for identical colors on whole & halved berries!
        c_val = min(1.0, max(0.0, rng.betavariate(2.2, 2.0)))
        c_var = rng.uniform(0.0, 1.0)
        specs.append({
            "index": idx,
            "u_s": u_s,
            "theta": theta,
            "pos": p,
            "normal": n,
            "scale": scale,
            "dimple_radius": (0.00215 + 0.00068 * size_env),
            "dimple_depth": (0.00056 + 0.00020 * size_env),
            "roll": rng.uniform(-0.18, 0.18),
            "tilt": rng.uniform(-0.08, 0.08),
            "color_t": c_val,
            "color_v": c_var,
        })
    return specs


# ---------------------------------------------------------------------------
# Body Mesh with Smooth Dimples + Raised Pillow Rims
# ---------------------------------------------------------------------------

def build_body_bmesh(raw, s_vals, achene_specs):
    """Build dense quad strawberry body mesh with dimples & vertex attributes."""
    bm = bmesh.new()
    rings = []
    uv_layer = bm.loops.layers.uv.new("UVMap")
    height_layer = bm.verts.layers.float.new("height_u")
    dimple_layer = bm.verts.layers.float.new("dimple_mask")

    # Build base rings (skip exact 0 and 1 poles for clean fan cap)
    for iv in range(1, N_SEG_V):
        u_s = iv / N_SEG_V
        ring = []
        for it in range(N_SEG_THETA):
            theta = (it / N_SEG_THETA) * 2.0 * math.pi
            p = berry_surface_point(raw, s_vals, u_s, theta)
            v = bm.verts.new(p)
            v[height_layer] = u_s
            v[dimple_layer] = 1.0
            ring.append(v)
        rings.append((u_s, ring))

    p_bot = berry_surface_point(raw, s_vals, 0.0, 0.0)
    p_top = berry_surface_point(raw, s_vals, 1.0, 0.0)
    v_bot = bm.verts.new(p_bot)
    v_bot[height_layer] = 0.0
    v_bot[dimple_layer] = 1.0
    v_top = bm.verts.new(p_top)
    v_top[height_layer] = 1.0
    v_top[dimple_layer] = 1.0

    # Faces between rings
    for r_i in range(len(rings) - 1):
        u0, ring0 = rings[r_i]
        u1, ring1 = rings[r_i + 1]
        for it in range(N_SEG_THETA):
            it_n = (it + 1) % N_SEG_THETA
            f = bm.faces.new((ring0[it], ring0[it_n], ring1[it_n], ring1[it]))
            u_t0 = it / N_SEG_THETA
            u_t1 = (it + 1) / N_SEG_THETA
            uvs = ((u_t0, u0), (u_t1, u0), (u_t1, u1), (u_t0, u1))
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv

    # Pole caps
    _, first_ring = rings[0]
    _, last_ring = rings[-1]
    u_first = rings[0][0]
    u_last = rings[-1][0]
    for it in range(N_SEG_THETA):
        it_n = (it + 1) % N_SEG_THETA
        f_b = bm.faces.new((v_bot, first_ring[it_n], first_ring[it]))
        f_t = bm.faces.new((last_ring[it], last_ring[it_n], v_top))
        u_t0 = it / N_SEG_THETA
        u_t1 = (it + 1) / N_SEG_THETA
        for loop, uv in zip(f_b.loops, ((0.5 * (u_t0 + u_t1), 0.0), (u_t1, u_first), (u_t0, u_first))):
            loop[uv_layer].uv = uv
        for loop, uv in zip(f_t.loops, ((u_t0, u_last), (u_t1, u_last), (0.5 * (u_t0 + u_t1), 1.0))):
            loop[uv_layer].uv = uv

    bm.verts.ensure_lookup_table()
    bm.normal_update()

    # Build KDTree of achene centers for fast dimple displacement
    kd = KDTree(len(achene_specs))
    frames = []
    for i, sp in enumerate(achene_specs):
        kd.insert(sp["pos"], i)
        ta, tu, n = berry_tangent_frame(sp["normal"])
        frames.append((ta, tu, n))
    kd.balance()

    search_r = 0.0052
    # Apply smooth teardrop dimple + puffed pillow rim to every vertex
    for v in bm.verts:
        p = v.co
        hits = kd.find_range(p, search_r)
        if not hits:
            continue
        base_n = v.normal.copy()
        if base_n.length < 1e-8:
            continue
        disp = 0.0
        min_pit = 1.0
        # Take smooth max depression and additive subtle pillow rim
        pit_accum = 0.0
        rim_accum = 0.0
        for _, idx, _ in hits:
            sp = achene_specs[idx]
            ta, tu, n = frames[idx]
            rel = p - sp["pos"]
            # Project onto local seed tangent frame; teardrop slightly taller along meridian
            lx = rel.dot(ta)
            ly = rel.dot(tu)
            # Slightly narrower above seed, slightly steeper recess
            r_d = sp["dimple_radius"]
            depth = sp["dimple_depth"]
            d_x = lx / (r_d * 0.90)
            # Asymmetric vertical elongation so upper lip overhangs subtly like a real berry
            y_scale = r_d * (1.16 if ly >= 0.0 else 1.04)
            d_y = ly / y_scale
            d = math.hypot(d_x, d_y)

            if d < 1.42:
                # Smooth lush bowl depression inside d < 0.86
                if d < 0.86:
                    t_pit = 1.0 - (d / 0.86) ** 2
                    pit_val = (t_pit ** 2.2) * depth
                    if pit_val > pit_accum:
                        pit_accum = pit_val
                    pit_factor = 1.0 - (t_pit ** 2.2)
                    if pit_factor < min_pit:
                        min_pit = pit_factor
                # Broad rounded pillow rim peaking smoothly around d = 0.98
                if 0.50 < d < 1.42:
                    t_rim = (d - 0.98) / 0.42
                    rim_val = math.exp(-t_rim * t_rim) * (depth * 0.22)
                    rim_accum += rim_val

        # Clamp rim accumulation smoothly so intersecting ridges stay plump & organic
        rim_clamped = 0.00020 * math.tanh(rim_accum / 0.00020)
        disp = rim_clamped - pit_accum
        v.co = p + base_n * disp
        # Attribute: 0 at deepest pit center, 0.7 on flank, 1.0 on raised glossy pillow rim
        v[dimple_layer] = min(1.0, max(0.0, min_pit * 0.78 + (rim_clamped / 0.00024) * 0.26))

    # Subtle gentle surface micro-relaxation only along X=0 not needed; keep crisp pillow dims
    bm.normal_update()

    # Build final KDTree on displaced body so achenes & droplets seat with zero gap
    return bm


def seat_achenes_and_cache_positions(body_bm, achene_specs):
    """Query displaced body surface directly under each achene to compute exact seat."""
    kd_verts = KDTree(len(body_bm.verts))
    body_bm.verts.ensure_lookup_table()
    for i, v in enumerate(body_bm.verts):
        kd_verts.insert(v.co, i)
    kd_verts.balance()

    seated = []
    for sp in achene_specs:
        # Closest vertex is right at the bottom of its carved dimple!
        co, v_idx, _ = kd_verts.find(sp["pos"] - sp["normal"] * (sp["dimple_depth"] * 0.9))
        # Use smooth original meridian normal (more stable than noisy pit-bottom normal)
        n = sp["normal"].normalized()
        ta, tu, n = berry_tangent_frame(n)
        # Seed sits half sunk into pit floor, tilted slightly outward/downward along slope
        sink_offset = 0.00024 * sp["scale"]
        seat_pos = co + n * sink_offset
        # Build orientation matrix: local +Y points upward along meridian, +Z points outward
        rot_mat = Matrix((ta, -tu, n)).transposed().to_4x4()
        # Tilt outer tip subtly away from calyx (downslope) + small organic jitter
        tilt_x = Matrix.Rotation(0.16 + sp["tilt"], 4, "X")
        roll_z = Matrix.Rotation(sp["roll"], 4, "Z")
        mat = Matrix.Translation(seat_pos) @ rot_mat @ roll_z @ tilt_x
        s = sp["scale"]
        scale_mat = Matrix.Diagonal((s, s, s, 1.0))
        sp_out = dict(sp)
        sp_out["seat_pos"] = seat_pos
        sp_out["matrix"] = mat @ scale_mat
        seated.append(sp_out)
    return seated


# ---------------------------------------------------------------------------
# Single Shared Achene Mesh (Teardrop Seed)
# ---------------------------------------------------------------------------

def build_achene_mesh(name: str = "Ritam_Achene_Mesh"):
    old = bpy.data.meshes.get(name)
    if old is not None:
        bpy.data.meshes.remove(old, do_unlink=True)
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    # Classic plump strawberry achene: ~1.62 mm long (Y), 1.04 mm wide (X), 0.78 mm thick (Z)
    n_u, n_v = 14, 16
    rings = []
    for iv in range(1, n_v):
        v = iv / n_v  # 0 = blunt base (-Y), 1 = pointed tip (+Y)
        y = (v - 0.44) * 0.00162
        # Teardrop radius envelope
        r_env = math.sin(math.pi * v) ** 0.72 * (1.0 - 0.34 * v)
        rx = 0.00060 * r_env
        rz = 0.00045 * r_env
        ring = []
        for iu in range(n_u):
            ang = (iu / n_u) * 2.0 * math.pi
            # Tiny longitudinal seed ridge for sparkling specular highlight
            ridge = 1.0 + 0.06 * math.cos(2.0 * ang)
            x = rx * ridge * math.cos(ang)
            z = rz * ridge * math.sin(ang)
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    v_base = bm.verts.new((0.0, -0.44 * 0.00162, 0.0))
    v_tip = bm.verts.new((0.0, 0.56 * 0.00162, 0.0))
    for i in range(len(rings) - 1):
        for j in range(n_u):
            jn = (j + 1) % n_u
            bm.faces.new((rings[i][j], rings[i][jn], rings[i + 1][jn], rings[i + 1][j]))
    for j in range(n_u):
        jn = (j + 1) % n_u
        bm.faces.new((v_base, rings[0][jn], rings[0][j]))
        bm.faces.new((rings[-1][j], rings[-1][jn], v_tip))

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    smooth_mesh(mesh)
    return mesh


# ---------------------------------------------------------------------------
# Calyx (9 Thickened Sepals w/ Midribs & Serrations), Stem & Hairs
# ---------------------------------------------------------------------------

def _body_collision_radius_at_z(body_kd: KDTree, p: Vector, pad: float = 0.00080) -> Vector:
    """Push sepal point radially and vertically clear of the berry body (zero poke-through)."""
    hit_co, _, dist = body_kd.find(p)
    radial = Vector((p.x, p.y, 0.0))
    hit_rad = Vector((hit_co.x, hit_co.y, 0.0))
    out = p.copy()
    if dist < pad:
        diff = p - hit_co
        if diff.length > 1e-6:
            out = hit_co + diff.normalized() * pad
        else:
            out = p + Vector((0.0, 0.0, pad))
    # Guarantee clearance over the rounded shoulder crown as well as down the flanks
    if out.z < hit_co.z + pad and radial.length <= hit_rad.length + pad * 1.1:
        if hit_co.z > 0.0110:
            out.z = max(out.z, hit_co.z + pad)
        elif radial.length > 1e-6:
            scale = (hit_rad.length + pad) / radial.length
            out.x *= scale
            out.y *= scale
    return out


def build_calyx_and_hairs(body_bm, seed: int = 101):
    """Build 9 individual sepals (as mesh + hair strand list) returning (sepals, stem, hairs)."""
    rng = random.Random(seed)

    # KDTree for berry body collision avoidance
    body_bm.verts.ensure_lookup_table()
    body_kd = KDTree(len(body_bm.verts))
    for i, v in enumerate(body_bm.verts):
        body_kd.insert(v.co, i)
    body_kd.balance()

    n_sepals = 9
    sepal_infos = []
    # Two staggered organic whorls: 5 outer draping/curving, 4 inner slightly lifted
    angle_cursor = rng.uniform(0.0, 0.4)
    for i in range(n_sepals):
        is_outer = (i % 2 == 0)
        step_ang = (2.0 * math.pi / n_sepals) + rng.uniform(-0.22, 0.22)
        base_ang = angle_cursor + (0.0 if i == 0 else step_ang)
        angle_cursor = base_ang
        length = rng.uniform(0.0155, 0.0205) if is_outer else rng.uniform(0.0118, 0.0168)
        max_w = rng.uniform(0.0052, 0.0078) if is_outer else rng.uniform(0.0044, 0.0066)
        base_z = 0.0168 if is_outer else 0.0174
        arch_amp = rng.uniform(0.0032, 0.0060) if is_outer else rng.uniform(0.0032, 0.0056)
        droop = rng.uniform(-0.0036, 0.0004) if is_outer else rng.uniform(0.0004, 0.0050)
        curl_tip = rng.uniform(-0.0030, 0.0042)
        twist = rng.uniform(-0.34, 0.34)
        serration_count = rng.choice([2, 3, 4])
        sepal_infos.append({
            "angle": base_ang,
            "length": length,
            "max_w": max_w,
            "base_z": base_z,
            "arch_amp": arch_amp,
            "droop": droop,
            "curl_tip": curl_tip,
            "twist": twist,
            "serration_count": serration_count,
            "is_outer": is_outer,
        })

    # Keep sepal origins off X=0 cut line cleanly for crisp bisection later!
    calyx_hairs = []
    sepal_bm_all = bmesh.new()
    uv_layer = sepal_bm_all.loops.layers.uv.new("UVMap")
    grad_layer = sepal_bm_all.verts.layers.float.new("sepal_grad")
    side_layer = sepal_bm_all.verts.layers.float.new("sepal_id")

    n_u_len = 22
    n_w_lat = 10  # across width (even -> center midrib vertex!)

    for s_idx, info in enumerate(sepal_infos):
        ang = info["angle"]
        dir_xy = Vector((math.cos(ang), math.sin(ang), 0.0))
        side_xy = Vector((-math.sin(ang), math.cos(ang), 0.0))
        length = info["length"]
        max_w = info["max_w"]

        # Build top and bottom sheets for solid botanical thickness + midrib ridge
        top_grid = []
        bot_grid = []
        for iu in range(n_u_len + 1):
            u = iu / n_u_len
            # Base leaf width profile with soft botanical serrations
            base_env = math.sin(math.pi * (u ** 0.72)) * (1.0 - 0.30 * u)
            if u < 0.08:
                base_env = max(base_env, 0.36 * (1.0 - u / 0.08) + base_env * (u / 0.08))
            # Serration teeth in mid-blade
            serr = 0.0
            if 0.28 < u < 0.86:
                wave = math.sin((u - 0.28) / 0.58 * info["serration_count"] * 2.0 * math.pi)
                serr = 0.13 * max(0.0, wave) ** 1.4
            half_w = 0.5 * max_w * max(0.015, base_env + serr * (1.0 - u))
            if iu == n_u_len:
                half_w = 0.0

            # Longitudinal centerline spine
            r_spine = 0.0020 + length * u
            z_spine = (
                info["base_z"]
                + info["arch_amp"] * math.sin(math.pi * (u ** 0.82))
                + info["droop"] * (u ** 1.45)
                + info["curl_tip"] * (max(0.0, u - 0.60) / 0.40) ** 2.2
            )
            spine_pt = dir_xy * r_spine + Vector((0.0, 0.0, z_spine))
            # Gentle twist along blade
            tw = info["twist"] * u
            lat_dir = (side_xy * math.cos(tw) + Vector((0.0, 0.0, math.sin(tw)))).normalized()
            up_dir = lat_dir.cross(dir_xy).normalized()
            if up_dir.z < 0:
                up_dir = -up_dir

            top_row = []
            bot_row = []
            for iw in range(n_w_lat + 1):
                w_norm = (iw / n_w_lat) * 2.0 - 1.0  # -1..+1
                abs_w = abs(w_norm)
                # Transverse cupping (slight concave trough inside midrib)
                cup = 0.00065 * (w_norm * w_norm) * math.sin(math.pi * u)
                # Thickness tapers from base/midrib to razor-soft edges
                rib_bump = math.exp(-(w_norm / 0.18) ** 2)
                thick = (
                    (0.00046 * (1.0 - 0.72 * u))
                    * (0.28 + 0.72 * math.sqrt(max(0.0, 1.0 - abs_w * abs_w)))
                    + 0.00030 * rib_bump * (1.0 - 0.78 * u)
                )
                mid_pt = spine_pt + lat_dir * (w_norm * half_w) + up_dir * cup
                p_top = mid_pt + up_dir * (0.45 * thick)
                # Pronounced underside midrib keel
                p_bot = mid_pt - up_dir * (0.55 * thick + 0.00028 * rib_bump * (1.0 - 0.72 * u))

                # Shift top & bottom together from mid-plane check -> smooth blade, zero wrinkles, zero poke-through!
                p_bot_raw = mid_pt - up_dir * (0.55 * thick + 0.00028 * rib_bump * (1.0 - 0.72 * u))
                p_top_raw = mid_pt + up_dir * (0.45 * thick)
                p_bot_safe = _body_collision_radius_at_z(body_kd, p_bot_raw, pad=0.00080)
                shift = p_bot_safe - p_bot_raw
                p_bot = p_bot_safe
                p_top = p_top_raw + shift

                vt = sepal_bm_all.verts.new(p_top)
                vb = sepal_bm_all.verts.new(p_bot)
                vt[grad_layer] = u
                vb[grad_layer] = u
                vt[side_layer] = s_idx / n_sepals
                vb[side_layer] = s_idx / n_sepals
                top_row.append(vt)
                bot_row.append(vb)

                # Spawn delicate fine trichome hairs along margins, base, and midrib underside
                is_edge = (iw == 0 or iw == n_w_lat) and (0.06 < u < 0.94)
                is_mid_bot = (iw == n_w_lat // 2) and (0.04 < u < 0.85)
                is_surface_bot = (0.05 < u < 0.72) and rng.random() < 0.16
                if is_edge and rng.random() < 0.82:
                    h_dir = (lat_dir * (-1.0 if iw == 0 else 1.0) * 0.75 + dir_xy * 0.48 + up_dir * 0.25).normalized()
                    h_len = rng.uniform(0.00055, 0.00115) * (1.0 - 0.35 * u)
                    calyx_hairs.append((mid_pt.copy(), h_dir, h_len, 0.000030))
                elif (is_mid_bot or is_surface_bot):
                    h_dir = (-up_dir * 0.65 + dir_xy * 0.58 + lat_dir * rng.uniform(-0.3, 0.3)).normalized()
                    h_len = rng.uniform(0.00048, 0.00095) * (1.0 - 0.30 * u)
                    calyx_hairs.append((p_bot.copy(), h_dir, h_len, 0.000028))

            top_grid.append(top_row)
            bot_grid.append(bot_row)

        # Stitch top & bottom faces + side margins
        for iu in range(n_u_len):
            u0 = iu / n_u_len
            u1 = (iu + 1) / n_u_len
            for iw in range(n_w_lat):
                w0 = iw / n_w_lat
                w1 = (iw + 1) / n_w_lat
                ft = sepal_bm_all.faces.new((top_grid[iu][iw], top_grid[iu][iw + 1], top_grid[iu + 1][iw + 1], top_grid[iu + 1][iw]))
                for loop, uv in zip(ft.loops, ((w0, u0), (w1, u0), (w1, u1), (w0, u1))):
                    loop[uv_layer].uv = uv
                fb = sepal_bm_all.faces.new((bot_grid[iu][iw], bot_grid[iu + 1][iw], bot_grid[iu + 1][iw + 1], bot_grid[iu][iw + 1]))
                for loop, uv in zip(fb.loops, ((w0, u0), (w0, u1), (w1, u1), (w1, u0))):
                    loop[uv_layer].uv = uv
            # Left edge cap
            fl = sepal_bm_all.faces.new((bot_grid[iu][0], top_grid[iu][0], top_grid[iu + 1][0], bot_grid[iu + 1][0]))
            for loop in fl.loops:
                loop[uv_layer].uv = (0.0, u0)
            # Right edge cap
            fr = sepal_bm_all.faces.new((top_grid[iu][n_w_lat], bot_grid[iu][n_w_lat], bot_grid[iu + 1][n_w_lat], top_grid[iu + 1][n_w_lat]))
            for loop in fr.loops:
                loop[uv_layer].uv = (1.0, u0)

        # Base cap so sepal emerges cleanly from receptacle
        for iw in range(n_w_lat):
            fb0 = sepal_bm_all.faces.new((bot_grid[0][iw], bot_grid[0][iw + 1], top_grid[0][iw + 1], top_grid[0][iw]))
            for loop in fb0.loops:
                loop[uv_layer].uv = (iw / n_w_lat, 0.0)

    bmesh.ops.recalc_face_normals(sepal_bm_all, faces=sepal_bm_all.faces)
    sepal_bm_all.normal_update()

    # Build curved tapered stem (pedicel) + hairs
    stem_bm = bmesh.new()
    stem_uv = stem_bm.loops.layers.uv.new("UVMap")
    stem_cap = stem_bm.verts.layers.float.new("is_cut_cap")
    n_s_rings = 26
    n_s_seg = 24
    stem_rings = []
    stem_hairs = []

    def stem_spine(t: float) -> Vector:
        # Graceful organic S-bend rising out of calyx socket
        x = 0.0046 * (t ** 1.65) - 0.0012 * math.sin(math.pi * t)
        y = 0.0020 * math.sin(math.pi * t * 1.1) + 0.0014 * (t ** 2)
        z = 0.0150 + 0.0205 * t
        return Vector((x, y, z))

    for ir in range(n_s_rings + 1):
        t = ir / n_s_rings
        c = stem_spine(t)
        c_next = stem_spine(min(1.0, t + 0.01))
        c_prev = stem_spine(max(0.0, t - 0.01))
        tang = (c_next - c_prev).normalized()
        ref = Vector((0.0, 1.0, 0.0))
        bx = tang.cross(ref).normalized()
        by = bx.cross(tang).normalized()

        # Flared receptacle collar at base (t=0), tapering gracefully up to cut stem top
        flare = 0.0018 * math.exp(-((t / 0.14) ** 2))
        rad = 0.00178 * (1.0 - 0.34 * t) + flare * 0.38
        ring = []
        for iseg in range(n_s_seg):
            ang = (iseg / n_s_seg) * 2.0 * math.pi
            # Subtle fibrous longitudinal ridges
            ridge = 1.0 + 0.045 * math.cos(7.0 * ang + 0.4) + 0.025 * math.sin(5.0 * ang)
            out_dir = (bx * math.cos(ang) + by * math.sin(ang))
            p = c + out_dir * (rad * ridge)
            v = stem_bm.verts.new(p)
            v[stem_cap] = 1.0 if ir == n_s_rings else 0.0
            ring.append(v)

            # Fine pale botanical hairs along stem (angled slightly downward/outward!)
            if 0.08 < t < 0.96 and rng.random() < 0.68:
                h_dir = (out_dir * 0.78 - tang * rng.uniform(0.32, 0.68) + bx * rng.uniform(-0.18, 0.18)).normalized()
                h_len = rng.uniform(0.00060, 0.00135) * (1.0 - 0.25 * t)
                stem_hairs.append((p.copy(), h_dir, h_len, 0.000032))

        stem_rings.append(ring)

    for ir in range(n_s_rings):
        t0, t1 = ir / n_s_rings, (ir + 1) / n_s_rings
        for iseg in range(n_s_seg):
            inext = (iseg + 1) % n_s_seg
            f = stem_bm.faces.new((stem_rings[ir][iseg], stem_rings[ir][inext], stem_rings[ir + 1][inext], stem_rings[ir + 1][iseg]))
            f.material_index = 0
            u0, u1 = iseg / n_s_seg, (iseg + 1) / n_s_seg
            for loop, uv in zip(f.loops, ((u0, t0), (u1, t0), (u1, t1), (u0, t1))):
                loop[stem_uv].uv = uv

    # Cut top end cap (material_index = 1 for pale pith interior!)
    top_center = stem_bm.verts.new(stem_spine(1.0) + Vector((0.0, 0.0, 0.00018)))
    top_center[stem_cap] = 1.0
    for iseg in range(n_s_seg):
        inext = (iseg + 1) % n_s_seg
        f = stem_bm.faces.new((stem_rings[-1][iseg], stem_rings[-1][inext], top_center))
        f.material_index = 1
        for loop in f.loops:
            loop[stem_uv].uv = (0.5, 0.5)

    # Bottom cap tucked inside calyx socket
    bot_center = stem_bm.verts.new(stem_spine(0.0))
    for iseg in range(n_s_seg):
        inext = (iseg + 1) % n_s_seg
        f = stem_bm.faces.new((stem_rings[0][inext], stem_rings[0][iseg], bot_center))
        f.material_index = 0

    stem_bm.normal_update()

    all_hairs = calyx_hairs + stem_hairs
    hair_bm = build_hairs_bmesh(all_hairs)
    return sepal_bm_all, stem_bm, hair_bm, all_hairs


def build_hairs_bmesh(hair_specs):
    """Build lightweight tapered 3-sided needle trichomes into a single bmesh."""
    bm = bmesh.new()
    for base, h_dir, h_len, base_r in hair_specs:
        d = h_dir.normalized()
        ref = Vector((0.0, 0.0, 1.0)) if abs(d.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        u = d.cross(ref).normalized()
        v = d.cross(u).normalized()
        # Slight gentle curl at tip
        mid_pt = base + d * (h_len * 0.52) + u * (h_len * 0.08)
        tip_pt = base + d * h_len + u * (h_len * 0.16)
        r0 = base_r
        r1 = base_r * 0.52
        ring0 = []
        ring1 = []
        for k in range(3):
            a = k * (2.0 * math.pi / 3.0)
            off = u * math.cos(a) + v * math.sin(a)
            ring0.append(bm.verts.new(base + off * r0))
            ring1.append(bm.verts.new(mid_pt + off * r1))
        vt = bm.verts.new(tip_pt)
        for k in range(3):
            kn = (k + 1) % 3
            bm.faces.new((ring0[k], ring0[kn], ring1[kn], ring1[k]))
            bm.faces.new((ring1[k], ring1[kn], vt))
    bm.normal_update()
    return bm


# ---------------------------------------------------------------------------
# Realistic Clinging Water Droplets
# ---------------------------------------------------------------------------

def build_droplets_bmesh(body_bm, achene_specs, seed: int = 202):
    """Place varied water droplets clinging naturally on skin shoulders & ridges."""
    rng = random.Random(seed)
    body_bm.verts.ensure_lookup_table()
    body_kd = KDTree(len(body_bm.verts))
    for i, v in enumerate(body_bm.verts):
        body_kd.insert(v.co, i)
    body_kd.balance()

    # Curated hero angles so droplets catch rim & key highlights on front/3q/macro shots
    # Format: (target_dir_x, target_dir_y, z_height, radius_m)
    curated = [
        (-0.52, -0.84, 0.0080, 0.00105),   # hero front-left shoulder bead
        (-0.26, -0.95, 0.0040, 0.00072),   # mid front-left sparkle
        (-0.38, -0.91, 0.0012, 0.00048),   # tiny mist bead
        (-0.62, -0.76, 0.0020, 0.00060),   # small companion bead
        ( 0.22, -0.96, 0.0092, 0.00095),   # front-right upper shoulder
        ( 0.48, -0.86, 0.0054, 0.00080),   # macro highlight bead
        ( 0.34, -0.93, -0.0018, 0.00054),  # lower droplet
        ( 0.68, -0.72, 0.0072, 0.00112),   # plump right-shoulder teardrop
        ( 0.80, -0.58, 0.0008, 0.00066),
        (-0.84, -0.52, 0.0066, 0.00088),
        (-0.74, -0.66, -0.0045, 0.00056),
        ( 0.14, -0.98, -0.0068, 0.00062),
        (-0.18, -0.97, 0.0092, 0.00055),
        ( 0.72,  0.68, 0.0065, 0.00096),
        (-0.65,  0.74, 0.0076, 0.00084),
        ( 0.32,  0.94, 0.0032, 0.00070),
        (-0.36,  0.92, 0.0024, 0.00058),
        ( 0.56,  0.80, -0.0030, 0.00052),
    ]

    bm = bmesh.new()
    droplet_records = []

    for dx, dy, dz, rad in curated:
        probe = Vector((dx * 0.020, dy * 0.020, dz))
        co, _, _ = body_kd.find(probe)
        # Keep droplets cleanly away from X=0 bisect plane!
        if abs(co.x) < max(0.0018, rad * 1.35):
            co = Vector((math.copysign(max(0.0018, rad * 1.35), co.x if co.x != 0 else dx), co.y, co.z))
            co, _, _ = body_kd.find(co)

        # Estimate stable outward normal from radial direction & slope
        n = Vector((co.x, co.y, (co.z - 0.002) * 0.55)).normalized()
        ta, tu, n = berry_tangent_frame(n)

        # Construct gravity-sagging hydrophobic dome droplet (contact angle > 95 deg)
        n_lat, n_lon = 10, 18
        rings = []
        # Sink flat base 0.05 mm inside skin so refraction shows crisp contact line
        base_pos = co - n * 0.000055
        for il in range(n_lat):
            phi = (il / (n_lat - 1)) * (math.pi * 0.88)  # contact angle ~115 deg dome
            h = rad * 0.86 * (1.0 - math.cos(phi)) * 0.58
            r_xy = rad * math.sin(phi)
            # Subtle downward gravity bulge toward -tu
            sag = -rad * 0.16 * (1.0 - math.cos(phi)) * max(0.0, 1.0 - abs(n.z))
            ring = []
            for ig in range(n_lon):
                ang = (ig / n_lon) * 2.0 * math.pi
                lx = r_xy * math.cos(ang) * 0.96
                ly = r_xy * math.sin(ang) * 1.08 + sag
                p = base_pos + ta * lx + tu * ly + n * h
                ring.append(bm.verts.new(p))
            rings.append(ring)

        # Bottom closed ring cap & top apex
        v_bot = bm.verts.new(base_pos - n * 0.00002)
        v_top = bm.verts.new(base_pos + n * (rad * 0.86 * 1.06) + tu * (-rad * 0.14 * max(0.0, 1.0 - abs(n.z))))
        for il in range(n_lat - 1):
            for ig in range(n_lon):
                ign = (ig + 1) % n_lon
                bm.faces.new((rings[il][ig], rings[il][ign], rings[il + 1][ign], rings[il + 1][ig]))
        for ig in range(n_lon):
            ign = (ig + 1) % n_lon
            bm.faces.new((v_bot, rings[0][ign], rings[0][ig]))
            bm.faces.new((rings[-1][ig], rings[-1][ign], v_top))

        droplet_records.append((co.copy(), rad))

    bm.normal_update()
    return bm, droplet_records


# ---------------------------------------------------------------------------
# Cut Halves (Exact Bisect at X=0 + Dense Concentric Quad Cut Face)
# ---------------------------------------------------------------------------

def _build_half_body_bmesh(src_bm, keep_positive_x: bool, uv_bounds):
    """Bisect a copy of the finished whole body at X=0 and build a dense concentric cut cap."""
    bm = src_bm.copy()
    bm.normal_update()
    uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    height_layer = bm.verts.layers.float.get("height_u") or bm.verts.layers.float.new("height_u")
    dimple_layer = bm.verts.layers.float.get("dimple_mask") or bm.verts.layers.float.new("dimple_mask")
    core_layer = bm.verts.layers.float.new("flesh_edge_dist")

    for f in bm.faces:
        f.material_index = 0

    geom_all = list(bm.verts) + list(bm.edges) + list(bm.faces)
    res = bmesh.ops.bisect_plane(
        bm,
        geom=geom_all,
        dist=1e-7,
        plane_co=(0.0, 0.0, 0.0),
        plane_no=(1.0, 0.0, 0.0),
        clear_inner=keep_positive_x,
        clear_outer=(not keep_positive_x),
    )

    # Extract ordered boundary loop vertices lying on X=0
    cut_edges = [e for e in bm.edges if e.is_boundary and all(abs(v.co.x) < 1e-5 for v in e.verts)]
    if not cut_edges:
        raise RuntimeError("Bisect failed to create boundary cut edges at X=0.")

    # Walk the boundary loop cleanly
    adj = {}
    for e in cut_edges:
        v0, v1 = e.verts
        adj.setdefault(v0, []).append(v1)
        adj.setdefault(v1, []).append(v0)

    start_v = cut_edges[0].verts[0]
    ordered = [start_v]
    prev_v = None
    cur_v = start_v
    for _ in range(len(adj) + 2):
        nbrs = adj.get(cur_v, [])
        nxt = None
        for nb in nbrs:
            if nb is not prev_v:
                nxt = nb
                break
        if nxt is None or nxt is start_v:
            break
        ordered.append(nxt)
        prev_v, cur_v = cur_v, nxt

    # Compute center of cut profile (slightly biased upward where pith core sits widest)
    ys = [v.co.y for v in ordered]
    zs = [v.co.z for v in ordered]
    cy = sum(ys) / len(ys)
    cz = 0.0012
    y_min, y_max, z_min, z_max = uv_bounds
    cut_normal_x = -1.0 if keep_positive_x else 1.0

    # Ensure CCW winding looking from cut_normal_x
    area_signed = 0.0
    n_b = len(ordered)
    for i in range(n_b):
        p0 = ordered[i].co
        p1 = ordered[(i + 1) % n_b].co
        area_signed += (p0.y - cy) * (p1.z - cz) - (p1.y - cy) * (p0.z - cz)
    # Normal of (y,z) loop with +area is +X; reverse if needed so cap faces cut_normal_x
    if (cut_normal_x > 0 and area_signed < 0) or (cut_normal_x < 0 and area_signed > 0):
        ordered.reverse()

    # Create fresh outer ring verts at exact X=0 so cut-face normals stay crisp & NEVER darken skin!
    def cut_uv(y: float, z: float):
        return (
            (y - y_min) / max(1e-6, y_max - y_min),
            (z - z_min) / max(1e-6, z_max - z_min),
        )

    def flesh_ripple(y: float, z: float, r_norm: float) -> float:
        # Subtle organic knife-cut waviness + slight central pith hollow near upper core!
        wave = 0.00008 * math.sin(y * 190.0 + z * 110.0) * math.cos(z * 165.0)
        # Characteristic subtle elongated core depression in juicy strawberries
        dy_core = y / 0.0036
        dz_core = (z - 0.0028) / 0.0085
        core_d = math.hypot(dy_core, dz_core)
        core_dip = -0.00038 * math.exp(-core_d * core_d * 2.4)
        return (wave + core_dip) * (1.0 - r_norm ** 4)

    n_rings = 18
    rings = []
    # Ring 0 = fresh vertices duplicating ordered boundary positions
    outer_ring = []
    for bv in ordered:
        nv = bm.verts.new(Vector((0.0, bv.co.y, bv.co.z)))
        nv[height_layer] = bv[height_layer]
        nv[dimple_layer] = 1.0
        nv[core_layer] = 1.0
        outer_ring.append(nv)
    rings.append(outer_ring)

    # Interior concentric quad rings shrinking toward core center
    for ir in range(1, n_rings):
        t = ir / n_rings  # 0 at edge -> 1 near center
        r_norm = 1.0 - t
        ring = []
        for bv in ordered:
            # Ease slightly denser near skin edge & core
            e_r = r_norm ** 0.92
            y = cy + (bv.co.y - cy) * e_r
            z = cz + (bv.co.z - cz) * e_r
            # Slight inward offset along cut_normal_x negative = recessed juicy hollow
            x_off = -cut_normal_x * (-flesh_ripple(y, z, r_norm))
            nv = bm.verts.new(Vector((x_off, y, z)))
            nv[height_layer] = (z - z_min) / max(1e-6, z_max - z_min)
            nv[dimple_layer] = 1.0
            nv[core_layer] = e_r
            ring.append(nv)
        rings.append(ring)

    v_center = bm.verts.new(Vector((cut_normal_x * flesh_ripple(cy, cz, 0.0), cy, cz)))
    v_center[height_layer] = (cz - z_min) / max(1e-6, z_max - z_min)
    v_center[dimple_layer] = 1.0
    v_center[core_layer] = 0.0

    # Stitch concentric quad rings
    for ir in range(n_rings - 1):
        r0 = rings[ir]
        r1 = rings[ir + 1]
        for i in range(n_b):
            inext = (i + 1) % n_b
            f = bm.faces.new((r0[i], r0[inext], r1[inext], r1[i]))
            f.material_index = 1
            for loop in f.loops:
                loop[uv_layer].uv = cut_uv(loop.vert.co.y, loop.vert.co.z)

    # Center fan
    inner_ring = rings[-1]
    for i in range(n_b):
        inext = (i + 1) % n_b
        f = bm.faces.new((inner_ring[i], inner_ring[inext], v_center))
        f.material_index = 1
        for loop in f.loops:
            loop[uv_layer].uv = cut_uv(loop.vert.co.y, loop.vert.co.z)

    bm.normal_update()
    return bm


def _split_mesh_by_x(src_bm, keep_positive_x: bool, cap_holes: bool = False):
    """Clone a mesh and bisect cleanly at X=0 (used for calyx, stem, hairs, droplets)."""
    bm = src_bm.copy()
    geom_all = list(bm.verts) + list(bm.edges) + list(bm.faces)
    if not geom_all:
        return bm
    bmesh.ops.bisect_plane(
        bm,
        geom=geom_all,
        dist=1e-7,
        plane_co=(0.0, 0.0, 0.0),
        plane_no=(1.0, 0.0, 0.0),
        clear_inner=keep_positive_x,
        clear_outer=(not keep_positive_x),
    )
    if cap_holes:
        b_edges = [e for e in bm.edges if e.is_boundary]
        if b_edges:
            try:
                bmesh.ops.holes_fill(bm, edges=b_edges, sides=0)
            except Exception:
                pass
    bm.normal_update()
    return bm


def _bmesh_to_object(bm, name: str, collection, materials=None, free: bool = False):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    if free:
        bm.free()
    smooth_mesh(mesh)
    obj = bpy.data.objects.new(name, mesh)
    link_exclusively(obj, collection)
    if materials:
        for mat in materials:
            if mat is not None:
                obj.data.materials.append(mat)
    return obj


# ---------------------------------------------------------------------------
# Public Build Entry Point
# ---------------------------------------------------------------------------

def build_hero_strawberry(materials: dict | None = None):
    """Build Hero_Whole and Hero_Halves cleanly, returning metadata dict."""
    remove_default_objects()
    remove_collection_recursive("Hero_Whole")
    remove_collection_recursive("Hero_Halves")

    col_whole = get_or_create_collection("Hero_Whole")
    col_halves = get_or_create_collection("Hero_Halves")
    col_w_seeds = get_or_create_collection("Hero_Whole_Achenes", col_whole)
    col_l = get_or_create_collection("Hero_Half_L", col_halves)
    col_r = get_or_create_collection("Hero_Half_R", col_halves)

    mats = materials or {}

    raw, s_vals, area_vals = sample_profile_dense()
    achene_specs = generate_achene_specs(raw, s_vals, area_vals, seed=42)
    body_bm = build_body_bmesh(raw, s_vals, achene_specs)
    seated_achenes = seat_achenes_and_cache_positions(body_bm, achene_specs)
    sepal_bm, stem_bm, hair_bm, _ = build_calyx_and_hairs(body_bm, seed=101)
    drop_bm, drop_records = build_droplets_bmesh(body_bm, seated_achenes, seed=202)
    achene_mesh = build_achene_mesh("Ritam_Achene_Mesh")
    if mats.get("achene"):
        achene_mesh.materials.append(mats["achene"])

    # Compute exact bounding box in YZ for cut-face UV mapping & flesh texture
    ys = [v.co.y for v in body_bm.verts]
    zs = [v.co.z for v in body_bm.verts]
    xs = [v.co.x for v in body_bm.verts]
    pad = 0.0005
    uv_bounds = (min(ys) - pad, max(ys) + pad, min(zs) - pad, max(zs) + pad)

    # Save metadata so materials.py generates exact anatomically matching flesh textures!
    meta = {
        "body_verts": len(body_bm.verts),
        "body_faces": len(body_bm.faces),
        "achene_count": len(seated_achenes),
        "droplet_count": len(drop_records),
        "bbox_min": [min(xs), min(ys), min(zs)],
        "bbox_max": [max(xs), max(ys), max(zs)],
        "cut_uv_bounds": list(uv_bounds),
        "achene_yz": [
            [sp["seat_pos"].y, sp["seat_pos"].z, abs(sp["seat_pos"].x)]
            for sp in seated_achenes
        ],
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # ---- Whole hero berry ----
    whole_root = bpy.data.objects.new("Berry_Whole_Root", None)
    whole_root.empty_display_size = 0.01
    link_exclusively(whole_root, col_whole)

    body_mats = [mats.get("skin")] if mats.get("skin") else None
    whole_body = _bmesh_to_object(body_bm, "Berry_Whole_Body", col_whole, body_mats, free=False)
    whole_body.parent = whole_root

    whole_calyx = _bmesh_to_object(sepal_bm, "Berry_Whole_Calyx", col_whole, [mats.get("leaf")] if mats.get("leaf") else None, free=False)
    whole_calyx.parent = whole_root

    stem_mats = [m for m in (mats.get("stem"), mats.get("stem_pith")) if m]
    whole_stem = _bmesh_to_object(stem_bm, "Berry_Whole_Stem", col_whole, stem_mats or None, free=False)
    whole_stem.parent = whole_root

    whole_hairs = _bmesh_to_object(hair_bm, "Berry_Whole_Hairs", col_whole, [mats.get("hair")] if mats.get("hair") else None, free=False)
    whole_hairs.parent = whole_root

    whole_drops = _bmesh_to_object(drop_bm, "Berry_Whole_Droplets", col_whole, [mats.get("droplet")] if mats.get("droplet") else None, free=False)
    whole_drops.parent = whole_root

    for sp in seated_achenes:
        ao = bpy.data.objects.new(f"Achene_W_{sp['index']:03d}", achene_mesh)
        ao.matrix_world = sp["matrix"]
        ao.color = (sp["color_t"], sp["color_v"], 1.0, 1.0)
        ao.parent = whole_root
        link_exclusively(ao, col_w_seeds)

    # ---- Bisected halves (exact match to whole berry when closed!) ----
    flesh_mats = [m for m in (mats.get("skin"), mats.get("flesh")) if m]
    for side_tag, keep_pos, col_side in (("L", False, col_l), ("R", True, col_r)):
        root = bpy.data.objects.new(f"Berry_Half_{side_tag}_Root", None)
        root.empty_display_size = 0.01
        link_exclusively(root, col_side)

        h_body_bm = _build_half_body_bmesh(body_bm, keep_pos, uv_bounds)
        h_body = _bmesh_to_object(h_body_bm, f"Berry_Half_{side_tag}_Body", col_side, flesh_mats or None, free=True)
        h_body.parent = root

        h_calyx_bm = _split_mesh_by_x(sepal_bm, keep_pos, cap_holes=True)
        h_calyx = _bmesh_to_object(h_calyx_bm, f"Berry_Half_{side_tag}_Calyx", col_side, [mats.get("leaf")] if mats.get("leaf") else None, free=True)
        h_calyx.parent = root

        h_stem_bm = _split_mesh_by_x(stem_bm, keep_pos, cap_holes=True)
        h_stem = _bmesh_to_object(h_stem_bm, f"Berry_Half_{side_tag}_Stem", col_side, stem_mats or None, free=True)
        h_stem.parent = root

        h_hair_bm = _split_mesh_by_x(hair_bm, keep_pos, cap_holes=False)
        h_hair = _bmesh_to_object(h_hair_bm, f"Berry_Half_{side_tag}_Hairs", col_side, [mats.get("hair")] if mats.get("hair") else None, free=True)
        h_hair.parent = root

        h_drop_bm = _split_mesh_by_x(drop_bm, keep_pos, cap_holes=True)
        h_drop = _bmesh_to_object(h_drop_bm, f"Berry_Half_{side_tag}_Droplets", col_side, [mats.get("droplet")] if mats.get("droplet") else None, free=True)
        h_drop.parent = root

        for sp in seated_achenes:
            in_side = (sp["seat_pos"].x >= 0.0) if keep_pos else (sp["seat_pos"].x < 0.0)
            if not in_side:
                continue
            ao = bpy.data.objects.new(f"Achene_{side_tag}_{sp['index']:03d}", achene_mesh)
            ao.matrix_world = sp["matrix"]
            ao.color = (sp["color_t"], sp["color_v"], 1.0, 1.0)
            ao.parent = root
            link_exclusively(ao, col_side)

    body_bm.free()
    sepal_bm.free()
    stem_bm.free()
    hair_bm.free()
    drop_bm.free()

    # Default visibility: show whole berry, hide halves
    set_halves_visible(False)
    return meta


def set_whole_visible(visible: bool) -> None:
    col = bpy.data.collections.get("Hero_Whole")
    if col is None:
        return
    col.hide_viewport = not visible
    col.hide_render = not visible
    for obj in list(col.all_objects):
        if obj is not None:
            obj.hide_viewport = not visible
            obj.hide_render = not visible


def set_halves_visible(visible: bool) -> None:
    col = bpy.data.collections.get("Hero_Halves")
    if col is None:
        return
    col.hide_viewport = not visible
    col.hide_render = not visible
    for obj in list(col.all_objects):
        if obj is not None:
            obj.hide_viewport = not visible
            obj.hide_render = not visible


if __name__ == "__main__":
    info = build_hero_strawberry()
    print(json.dumps(info, indent=2))
