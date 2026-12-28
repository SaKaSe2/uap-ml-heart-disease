"""Generator aset model jantung anatomis 3D format glTF 2.0 Binary (.glb).

Menghasilkan file static/models/heart.glb dengan 7 struktur anatomis terpisah:
LeftVentricle, RightVentricle, Atria, AortaArch, PulmonaryArtery, VenaCava,
dan CoronaryArteries yang menempel mengikuti permukaan epikardium.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

OUTPUT_PATH = Path(__file__).resolve().parent / "static" / "models" / "heart.glb"


def _normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec / np.maximum(norm, eps)


def _compute_smooth_normals(
    positions: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    """Hitung vertex normal halus berbobot luas segitiga."""
    tris = indices.reshape(-1, 3)
    v0 = positions[tris[:, 0]]
    v1 = positions[tris[:, 1]]
    v2 = positions[tris[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    normals = np.zeros_like(positions, dtype=np.float32)
    np.add.at(normals, tris[:, 0], face_normals)
    np.add.at(normals, tris[:, 1], face_normals)
    np.add.at(normals, tris[:, 2], face_normals)
    return _normalize(normals).astype(np.float32)


def _merge_parts(
    parts: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gabung beberapa potongan mesh menjadi satu buffer vertex + index."""
    all_pos = []
    all_idx = []
    offset = 0
    for pos, idx in parts:
        all_pos.append(pos.astype(np.float32))
        all_idx.append((idx + offset).astype(np.uint32))
        offset += len(pos)

    positions = np.vstack(all_pos)
    indices = np.concatenate(all_idx)
    normals = _compute_smooth_normals(positions, indices)
    return positions, normals, indices


def _uv_grid_indices(
    rows: int, cols: int, wrap_u: bool = False, wrap_v: bool = True
) -> np.ndarray:
    """Bangun indeks segitiga untuk grid parametrik (rows x cols)."""
    r_max = rows if wrap_u else rows - 1
    c_max = cols if wrap_v else cols - 1
    tris = []
    for r in range(r_max):
        r_next = (r + 1) % rows
        for c in range(c_max):
            c_next = (c + 1) % cols
            i0 = r * cols + c
            i1 = r_next * cols + c
            i2 = r_next * cols + c_next
            i3 = r * cols + c_next
            tris.append((i0, i1, i2))
            tris.append((i0, i2, i3))
    return np.asarray(tris, dtype=np.uint32).reshape(-1)


def _catmull_rom_spline(
    control_pts: np.ndarray, samples_per_seg: int = 12
) -> np.ndarray:
    """Interpolasi kurva halus Catmull-Rom melewati titik kontrol."""
    pts = np.asarray(control_pts, dtype=np.float64)
    if len(pts) < 2:
        return pts
    padded = np.vstack(
        [
            2.0 * pts[0] - pts[1],
            pts,
            2.0 * pts[-1] - pts[-2],
        ]
    )
    out = []
    t_vals = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        for t in t_vals:
            t2 = t * t
            t3 = t2 * t
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(pt)
    out.append(pts[-1])
    return np.asarray(out, dtype=np.float64)


def _build_tube(
    control_pts: list[list[float]] | np.ndarray,
    r_start: float,
    r_end: float,
    radial_segs: int = 16,
    samples_per_seg: int = 10,
    cap_start: bool = True,
    cap_end: bool = True,
    radius_profile: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bangun mesh pipa melengkung dengan parallel-transport framing bebas puntiran."""
    curve = _catmull_rom_spline(np.asarray(control_pts), samples_per_seg)
    n_pts = len(curve)

    tangents = np.zeros_like(curve)
    tangents[1:-1] = curve[2:] - curve[:-2]
    tangents[0] = curve[1] - curve[0]
    tangents[-1] = curve[-1] - curve[-2]
    tangents = _normalize(tangents)

    # Frame awal ortogonal terhadap tangent[0]
    up = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(tangents[0], up)) > 0.9:
        up = np.array([1.0, 0.0, 0.0])
    normal_vec = _normalize(np.cross(tangents[0], up))
    binormal_vec = np.cross(tangents[0], normal_vec)

    if radius_profile is None:
        t_prog = np.linspace(0.0, 1.0, n_pts)
        radii = r_start + (r_end - r_start) * t_prog
    else:
        radii = np.asarray(radius_profile, dtype=np.float64)

    angles = np.linspace(0.0, 2.0 * np.pi, radial_segs, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    rings = []
    for i in range(n_pts):
        if i > 0:
            # Parallel transport agar cincin tidak terpelintir
            rot_axis = np.cross(tangents[i - 1], tangents[i])
            axis_len = np.linalg.norm(rot_axis)
            if axis_len > 1e-7:
                rot_axis /= axis_len
                cos_t = np.clip(
                    np.dot(tangents[i - 1], tangents[i]), -1.0, 1.0
                )
                sin_t = axis_len
                for vec_name in ("normal", "binormal"):
                    v = normal_vec if vec_name == "normal" else binormal_vec
                    v_rot = (
                        v * cos_t
                        + np.cross(rot_axis, v) * sin_t
                        + rot_axis * np.dot(rot_axis, v) * (1.0 - cos_t)
                    )
                    if vec_name == "normal":
                        normal_vec = v_rot
                    else:
                        binormal_vec = v_rot
            normal_vec = _normalize(
                normal_vec - tangents[i] * np.dot(normal_vec, tangents[i])
            )
            binormal_vec = np.cross(tangents[i], normal_vec)

        ring = (
            curve[i][None, :]
            + radii[i]
            * (cos_a[:, None] * normal_vec + sin_a[:, None] * binormal_vec)
        )
        rings.append(ring)

    verts = np.vstack(rings)
    indices = _uv_grid_indices(n_pts, radial_segs, wrap_u=False, wrap_v=True)

    tris = [indices]
    if cap_start:
        center_idx = len(verts)
        verts = np.vstack([verts, curve[0][None, :]])
        cap_tris = []
        for c in range(radial_segs):
            c_next = (c + 1) % radial_segs
            cap_tris.append((center_idx, c_next, c))
        tris.append(np.asarray(cap_tris, dtype=np.uint32).reshape(-1))

    if cap_end:
        center_idx = len(verts)
        verts = np.vstack([verts, curve[-1][None, :]])
        base = (n_pts - 1) * radial_segs
        cap_tris = []
        for c in range(radial_segs):
            c_next = (c + 1) % radial_segs
            cap_tris.append((center_idx, base + c, base + c_next))
        tris.append(np.asarray(cap_tris, dtype=np.uint32).reshape(-1))

    return verts.astype(np.float32), np.concatenate(tris)


def _heart_chamber_point(
    u: float, v: float, chamber: str
) -> np.ndarray:
    """Evaluasi titik koordinat anatomis pada permukaan ventrikel/atrium.

    u dalam [0, pi] (kutub atas -> apex), v dalam [0, 2pi] (keliling).
    """
    su = np.sin(u)
    cu = np.cos(u)
    cv = np.cos(v)
    sv = np.sin(v)

    if chamber == "lv":
        # Ventrikel kiri: tebal, memanjang ke apex (+X kiri pasien, -Y bawah, +Z depan)
        t = u / np.pi
        taper = 1.0 - 0.52 * (t ** 1.75)
        rx = 0.23 * su * taper
        rz = 0.225 * su * taper
        ry = 0.34 * cu

        # Pembulatan khas miokardium & lekukan interventricular groove ringan
        groove = 0.014 * np.exp(-((v - np.pi * 1.18) ** 2) / 0.14) * np.sin(u)
        x = rx * cv - groove * 0.5
        y = ry
        z = rz * sv

        # Miringkan sumbu jantung ke apex (arah +X, -Y, +Z)
        ax_shift = 0.16 * (t ** 1.45)
        az_shift = 0.11 * (t ** 1.4)
        return np.array([0.07 + x + ax_shift, -0.07 + y, -0.02 + z + az_shift])

    if chamber == "rv":
        # Ventrikel kanan: sabit membungkus sisi anterior-kanan (-X, +Z) dengan infundibulum atas
        t = u / np.pi
        taper = 1.0 - 0.48 * (t ** 1.6)
        rx = 0.215 * su * taper
        rz = 0.19 * su * taper
        ry = 0.30 * cu

        x = rx * cv
        y = ry
        z = rz * sv

        # Geser & miringkan sejajar ke apex tetapi berhenti lebih tinggi dari LV
        ax_shift = 0.11 * (t ** 1.4)
        az_shift = 0.10 * (t ** 1.35)
        # Tonjolan conus arteriosus di bagian atas-depan menuju pangkal arteri pulmonalis
        conus = np.exp(-((u - 0.72) ** 2) / 0.18) * max(0.0, sv)
        return np.array(
            [
                -0.095 + x + ax_shift + 0.025 * conus,
                -0.03 + y + 0.03 * conus,
                0.045 + z + az_shift + 0.035 * conus,
            ]
        )

    raise ValueError(f"Unknown chamber: {chamber}")


def _build_chamber(chamber: str, u_segs: int = 44, v_segs: int = 56) -> tuple[np.ndarray, np.ndarray]:
    """Bangun mesh tertutup halus untuk ventrikel kiri atau kanan."""
    u_vals = np.linspace(0.02, np.pi - 0.02, u_segs)
    v_vals = np.linspace(0.0, 2.0 * np.pi, v_segs, endpoint=False)

    grid = np.zeros((u_segs, v_segs, 3), dtype=np.float32)
    for i, u in enumerate(u_vals):
        for j, v in enumerate(v_vals):
            grid[i, j] = _heart_chamber_point(float(u), float(v), chamber)

    verts = grid.reshape(-1, 3)
    tris = [_uv_grid_indices(u_segs, v_segs, wrap_u=False, wrap_v=True)]

    top_pole = _heart_chamber_point(0.0, 0.0, chamber).astype(np.float32)
    bot_pole = _heart_chamber_point(np.pi, 0.0, chamber).astype(np.float32)
    top_idx = len(verts)
    bot_idx = top_idx + 1
    verts = np.vstack([verts, top_pole[None, :], bot_pole[None, :]])

    top_tris = []
    bot_tris = []
    bot_base = (u_segs - 1) * v_segs
    for j in range(v_segs):
        j_next = (j + 1) % v_segs
        top_tris.append((top_idx, j_next, j))
        bot_tris.append((bot_idx, bot_base + j, bot_base + j_next))

    tris.append(np.asarray(top_tris, dtype=np.uint32).reshape(-1))
    tris.append(np.asarray(bot_tris, dtype=np.uint32).reshape(-1))
    return verts, np.concatenate(tris)


def _build_ellipsoid(
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    u_segs: int = 26,
    v_segs: int = 34,
    deform_fn=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bangun ellipsoid halus dengan deformasi anatomis opsional."""
    u_vals = np.linspace(0.02, np.pi - 0.02, u_segs)
    v_vals = np.linspace(0.0, 2.0 * np.pi, v_segs, endpoint=False)
    cx, cy, cz = center
    rx, ry, rz = radii

    verts_list = []
    for u in u_vals:
        su, cu = np.sin(u), np.cos(u)
        for v in v_vals:
            px = rx * su * np.cos(v)
            py = ry * cu
            pz = rz * su * np.sin(v)
            if deform_fn is not None:
                px, py, pz = deform_fn(px, py, pz, u, v)
            verts_list.append((cx + px, cy + py, cz + pz))

    verts = np.asarray(verts_list, dtype=np.float32)
    tris = [_uv_grid_indices(u_segs, v_segs, wrap_u=False, wrap_v=True)]

    top_idx = len(verts)
    bot_idx = top_idx + 1
    top_pt = (cx, cy + ry, cz)
    bot_pt = (cx, cy - ry, cz)
    verts = np.vstack(
        [verts, np.asarray([top_pt, bot_pt], dtype=np.float32)]
    )

    top_tris = []
    bot_tris = []
    bot_base = (u_segs - 1) * v_segs
    for j in range(v_segs):
        j_next = (j + 1) % v_segs
        top_tris.append((top_idx, j_next, j))
        bot_tris.append((bot_idx, bot_base + j, bot_base + j_next))

    tris.append(np.asarray(top_tris, dtype=np.uint32).reshape(-1))
    tris.append(np.asarray(bot_tris, dtype=np.uint32).reshape(-1))
    return verts, np.concatenate(tris)


def _sample_epicardium_path(
    uv_points: list[tuple[float, float, str]], surface_offset: float = 0.012
) -> np.ndarray:
    """Evaluasi titik pada permukaan luar jantung agar arteri koroner menempel presisi."""
    pts = []
    eps = 0.015
    for u, v, chamber in uv_points:
        p = _heart_chamber_point(u, v, chamber)
        pu = _heart_chamber_point(min(np.pi - 0.01, u + eps), v, chamber) - p
        pv = _heart_chamber_point(u, v + eps, chamber) - p
        normal = np.cross(pv, pu)
        n_len = np.linalg.norm(normal)
        if n_len > 1e-8:
            normal /= n_len
        # Pastikan normal mengarah keluar dari pusat ventrikel
        center = (
            np.array([0.08, -0.10, 0.01])
            if chamber == "lv"
            else np.array([-0.08, -0.05, 0.04])
        )
        if np.dot(normal, p - center) < 0:
            normal = -normal
        pts.append(p + normal * surface_offset)
    return np.asarray(pts, dtype=np.float64)


def _build_all_anatomical_nodes() -> list[dict]:
    """Bangun 7 node anatomis lengkap dengan material PBR Obsidian Slate matte."""
    # 1. Left Ventricle
    lv_verts, lv_idx = _build_chamber("lv")
    lv_pos, lv_norm, lv_idx = _merge_parts([(lv_verts, lv_idx)])

    # 2. Right Ventricle
    rv_verts, rv_idx = _build_chamber("rv")
    rv_pos, rv_norm, rv_idx = _merge_parts([(rv_verts, rv_idx)])

    # 3. Atria (Right Atrium + Auricle + Left Atrium + Auricle + Pulmonary Vein stubs)
    def _right_auricle(px, py, pz, u, v):
        bulge = np.exp(-((v - 0.9) ** 2) / 0.45) * np.exp(
            -((u - 1.35) ** 2) / 0.35
        )
        return px + 0.055 * bulge, py + 0.025 * bulge, pz + 0.065 * bulge

    ra = _build_ellipsoid(
        (-0.18, 0.21, -0.03),
        (0.145, 0.14, 0.135),
        deform_fn=_right_auricle,
    )
    la = _build_ellipsoid(
        (0.11, 0.24, -0.13),
        (0.15, 0.125, 0.125),
    )
    la_auricle = _build_tube(
        [[0.18, 0.24, -0.06], [0.24, 0.23, 0.03], [0.22, 0.20, 0.11]],
        0.048,
        0.022,
        radial_segs=14,
        samples_per_seg=8,
    )
    # 4 pangkal vena pulmonalis kecil di sisi kiri & kanan atrium kiri
    pv_lt = _build_tube(
        [[0.19, 0.29, -0.15], [0.30, 0.32, -0.18]],
        0.034,
        0.028,
        radial_segs=12,
        samples_per_seg=6,
    )
    pv_lb = _build_tube(
        [[0.19, 0.21, -0.17], [0.29, 0.20, -0.22]],
        0.032,
        0.026,
        radial_segs=12,
        samples_per_seg=6,
    )
    pv_rt = _build_tube(
        [[0.03, 0.28, -0.18], [-0.07, 0.31, -0.24]],
        0.032,
        0.026,
        radial_segs=12,
        samples_per_seg=6,
    )
    atria_pos, atria_norm, atria_idx = _merge_parts(
        [ra, la, la_auricle, pv_lt, pv_lb, pv_rt]
    )

    # 4. Aorta Arch + 3 cabang superior + descending thoracic aorta
    aorta_main = _build_tube(
        [
            [0.01, 0.13, 0.02],
            [-0.03, 0.32, 0.04],
            [0.02, 0.49, 0.01],
            [0.11, 0.50, -0.09],
            [0.14, 0.37, -0.19],
            [0.11, 0.10, -0.22],
            [0.08, -0.32, -0.22],
        ],
        r_start=0.078,
        r_end=0.056,
        radial_segs=20,
        samples_per_seg=10,
    )
    branch_brachio = _build_tube(
        [[-0.01, 0.45, 0.02], [-0.05, 0.58, 0.01], [-0.08, 0.67, 0.00]],
        r_start=0.034,
        r_end=0.027,
        radial_segs=14,
        samples_per_seg=7,
    )
    branch_carotid = _build_tube(
        [[0.04, 0.48, -0.02], [0.04, 0.61, -0.03], [0.03, 0.70, -0.03]],
        r_start=0.026,
        r_end=0.021,
        radial_segs=12,
        samples_per_seg=7,
    )
    branch_subclavian = _build_tube(
        [[0.09, 0.47, -0.07], [0.14, 0.59, -0.09], [0.19, 0.67, -0.10]],
        r_start=0.026,
        r_end=0.021,
        radial_segs=12,
        samples_per_seg=7,
    )
    aorta_pos, aorta_norm, aorta_idx = _merge_parts(
        [aorta_main, branch_brachio, branch_carotid, branch_subclavian]
    )

    # 5. Pulmonary Artery (trunk di depan pangkal aorta + bifurkasi kiri & kanan)
    pulm_trunk = _build_tube(
        [
            [-0.05, 0.14, 0.14],
            [0.01, 0.27, 0.12],
            [0.07, 0.36, 0.04],
            [0.14, 0.38, -0.06],
            [0.26, 0.37, -0.12],
        ],
        r_start=0.066,
        r_end=0.044,
        radial_segs=18,
        samples_per_seg=9,
    )
    pulm_right = _build_tube(
        [
            [0.05, 0.35, 0.05],
            [-0.06, 0.36, -0.03],
            [-0.20, 0.35, -0.08],
            [-0.29, 0.34, -0.10],
        ],
        r_start=0.048,
        r_end=0.038,
        radial_segs=16,
        samples_per_seg=8,
    )
    pulm_pos, pulm_norm, pulm_idx = _merge_parts([pulm_trunk, pulm_right])

    # 6. Vena Cava (SVC & IVC masuk atrium kanan)
    svc = _build_tube(
        [
            [-0.19, 0.23, -0.02],
            [-0.20, 0.41, -0.02],
            [-0.21, 0.59, -0.03],
        ],
        r_start=0.058,
        r_end=0.052,
        radial_segs=18,
        samples_per_seg=8,
    )
    ivc = _build_tube(
        [
            [-0.19, 0.12, -0.09],
            [-0.20, -0.04, -0.13],
            [-0.20, -0.22, -0.15],
        ],
        r_start=0.060,
        r_end=0.056,
        radial_segs=16,
        samples_per_seg=8,
    )
    vc_pos, vc_norm, vc_idx = _merge_parts([svc, ivc])

    # 7. Coronary Arteries menempel epikardium (LAD + D1 + D2 + LCx + OM + RCA)
    lad_pts = _sample_epicardium_path(
        [
            (0.42, 1.38, "lv"),
            (0.75, 1.48, "lv"),
            (1.15, 1.56, "lv"),
            (1.58, 1.62, "lv"),
            (2.05, 1.66, "lv"),
            (2.50, 1.68, "lv"),
        ],
        surface_offset=0.008,
    )
    lad = _build_tube(lad_pts, 0.017, 0.006, radial_segs=12, samples_per_seg=8)

    d1_pts = _sample_epicardium_path(
        [
            (0.95, 1.53, "lv"),
            (1.22, 1.15, "lv"),
            (1.55, 0.80, "lv"),
            (1.92, 0.55, "lv"),
        ],
        surface_offset=0.006,
    )
    d1 = _build_tube(d1_pts, 0.011, 0.0045, radial_segs=10, samples_per_seg=7)

    d2_pts = _sample_epicardium_path(
        [
            (1.55, 1.61, "lv"),
            (1.85, 1.25, "lv"),
            (2.22, 0.92, "lv"),
        ],
        surface_offset=0.0055,
    )
    d2 = _build_tube(d2_pts, 0.010, 0.004, radial_segs=10, samples_per_seg=7)

    lcx_pts = _sample_epicardium_path(
        [
            (0.45, 1.35, "lv"),
            (0.55, 0.78, "lv"),
            (0.68, 0.15, "lv"),
            (0.85, -0.55, "lv"),
            (1.05, -1.25, "lv"),
        ],
        surface_offset=0.008,
    )
    lcx = _build_tube(lcx_pts, 0.015, 0.006, radial_segs=12, samples_per_seg=8)

    om_pts = _sample_epicardium_path(
        [
            (0.62, 0.42, "lv"),
            (1.12, 0.18, "lv"),
            (1.68, 0.02, "lv"),
            (2.15, -0.05, "lv"),
        ],
        surface_offset=0.006,
    )
    om = _build_tube(om_pts, 0.010, 0.004, radial_segs=10, samples_per_seg=7)

    rca_pts = _sample_epicardium_path(
        [
            (0.40, 1.85, "rv"),
            (0.60, 2.55, "rv"),
            (0.82, 3.25, "rv"),
            (1.15, 3.95, "rv"),
            (1.55, 4.45, "rv"),
        ],
        surface_offset=0.008,
    )
    rca = _build_tube(rca_pts, 0.016, 0.006, radial_segs=12, samples_per_seg=8)

    rca_marg_pts = _sample_epicardium_path(
        [
            (0.75, 2.95, "rv"),
            (1.30, 2.65, "rv"),
            (1.88, 2.38, "rv"),
            (2.35, 2.15, "rv"),
        ],
        surface_offset=0.006,
    )
    rca_marg = _build_tube(
        rca_marg_pts, 0.010, 0.004, radial_segs=10, samples_per_seg=7
    )

    cor_pos, cor_norm, cor_idx = _merge_parts(
        [lad, d1, d2, lcx, om, rca, rca_marg]
    )

    # 8. InnerChambers: rongga darah internal ventrikel kiri & kanan (tampak di X-Ray)
    def _build_inner_chamber(
        chamber: str,
        center_pt: tuple[float, float, float],
        shrink: float,
        u_segs: int = 28,
        v_segs: int = 36,
    ) -> tuple[np.ndarray, np.ndarray]:
        ext_verts, ext_idx = _build_chamber(chamber, u_segs=u_segs, v_segs=v_segs)
        c_arr = np.asarray(center_pt, dtype=np.float32)
        return c_arr + (ext_verts - c_arr) * shrink, ext_idx

    inner_lv = _build_inner_chamber("lv", (0.11, -0.07, 0.02), 0.62)
    inner_rv = _build_inner_chamber("rv", (-0.06, -0.03, 0.08), 0.60)
    inner_pos, inner_norm, inner_idx = _merge_parts([inner_lv, inner_rv])

    # 9. HeartValves: 4 katup internal jantung (mitral, tricuspid, aortic, pulmonary)
    valves_parts = [
        _build_ellipsoid((0.08, 0.14, -0.04), (0.055, 0.016, 0.055), 14, 20),   # Mitral
        _build_ellipsoid((-0.12, 0.13, 0.02), (0.058, 0.016, 0.052), 14, 20),  # Tricuspid
        _build_ellipsoid((0.01, 0.16, 0.02), (0.042, 0.015, 0.042), 14, 20),   # Aortic
        _build_ellipsoid((-0.05, 0.17, 0.13), (0.038, 0.015, 0.038), 14, 20),  # Pulmonary
    ]
    valves_pos, valves_norm, valves_idx = _merge_parts(valves_parts)

    # 10. PlaqueDeposits: nodul plak tepat pada titik kurva koroner (LAD, D1, LCx, RCA)
    coronary_curves_for_plaque = [
        (_catmull_rom_spline(lad_pts, 8), [(0.24, 0.024), (0.48, 0.022), (0.72, 0.019)]),
        (_catmull_rom_spline(d1_pts, 7), [(0.45, 0.018)]),
        (_catmull_rom_spline(lcx_pts, 8), [(0.30, 0.022), (0.62, 0.019)]),
        (_catmull_rom_spline(rca_pts, 8), [(0.28, 0.023), (0.56, 0.020)]),
        (_catmull_rom_spline(rca_marg_pts, 7), [(0.45, 0.017)]),
    ]
    plaque_parts = []
    for curve_arr, anchors in coronary_curves_for_plaque:
        n_c = len(curve_arr)
        for frac, rad_p in anchors:
            idx_p = min(n_c - 1, max(0, int(round(frac * (n_c - 1)))))
            pt = curve_arr[idx_p]
            plaque_parts.append(
                _build_ellipsoid(
                    (float(pt[0]), float(pt[1]), float(pt[2])),
                    (rad_p, rad_p * 1.25, rad_p),
                    12,
                    16,
                )
            )
    plaque_pos, plaque_norm, plaque_idx = _merge_parts(plaque_parts)

    # 11. IschemicZone: patch miokardium anterior-apikal LV sebagai penanda iskemia
    isch_u = np.linspace(0.95, 2.30, 22)
    isch_v = np.linspace(0.70, 1.85, 22)
    isch_grid = np.zeros((len(isch_u), len(isch_v), 3), dtype=np.float32)
    for iu, u_val in enumerate(isch_u):
        for iv, v_val in enumerate(isch_v):
            pt = _sample_epicardium_path([(float(u_val), float(v_val), "lv")], surface_offset=0.003)[0]
            isch_grid[iu, iv] = pt.astype(np.float32)
    isch_pos = isch_grid.reshape(-1, 3)
    isch_idx = _uv_grid_indices(len(isch_u), len(isch_v), wrap_u=False, wrap_v=False)
    isch_norm = _compute_smooth_normals(isch_pos, isch_idx)

    return [
        {
            "name": "LeftVentricle",
            "positions": lv_pos,
            "normals": lv_norm,
            "indices": lv_idx,
            "color": [0.46, 0.16, 0.18, 1.0],
            "roughness": 0.56,
            "metallic": 0.04,
        },
        {
            "name": "RightVentricle",
            "positions": rv_pos,
            "normals": rv_norm,
            "indices": rv_idx,
            "color": [0.42, 0.15, 0.17, 1.0],
            "roughness": 0.58,
            "metallic": 0.04,
        },
        {
            "name": "Atria",
            "positions": atria_pos,
            "normals": atria_norm,
            "indices": atria_idx,
            "color": [0.36, 0.14, 0.17, 1.0],
            "roughness": 0.62,
            "metallic": 0.03,
        },
        {
            "name": "AortaArch",
            "positions": aorta_pos,
            "normals": aorta_norm,
            "indices": aorta_idx,
            "color": [0.54, 0.21, 0.23, 1.0],
            "roughness": 0.48,
            "metallic": 0.05,
        },
        {
            "name": "PulmonaryArtery",
            "positions": pulm_pos,
            "normals": pulm_norm,
            "indices": pulm_idx,
            "color": [0.25, 0.31, 0.40, 1.0],
            "roughness": 0.52,
            "metallic": 0.05,
        },
        {
            "name": "VenaCava",
            "positions": vc_pos,
            "normals": vc_norm,
            "indices": vc_idx,
            "color": [0.21, 0.26, 0.34, 1.0],
            "roughness": 0.55,
            "metallic": 0.04,
        },
        {
            "name": "CoronaryArteries",
            "positions": cor_pos,
            "normals": cor_norm,
            "indices": cor_idx,
            "color": [0.64, 0.26, 0.28, 1.0],
            "roughness": 0.42,
            "metallic": 0.06,
        },
        {
            "name": "InnerChambers",
            "positions": inner_pos,
            "normals": inner_norm,
            "indices": inner_idx,
            "color": [0.55, 0.16, 0.19, 1.0],
            "roughness": 0.50,
            "metallic": 0.02,
        },
        {
            "name": "HeartValves",
            "positions": valves_pos,
            "normals": valves_norm,
            "indices": valves_idx,
            "color": [0.76, 0.78, 0.84, 1.0],
            "roughness": 0.42,
            "metallic": 0.08,
        },
        {
            "name": "PlaqueDeposits",
            "positions": plaque_pos,
            "normals": plaque_norm,
            "indices": plaque_idx,
            "color": [0.80, 0.64, 0.34, 1.0],
            "roughness": 0.45,
            "metallic": 0.05,
        },
        {
            "name": "IschemicZone",
            "positions": isch_pos,
            "normals": isch_norm,
            "indices": isch_idx,
            "color": [0.34, 0.15, 0.24, 1.0],
            "roughness": 0.66,
            "metallic": 0.02,
        },
    ]


def export_heart_glb(output_path: Path = OUTPUT_PATH) -> dict:
    """Bangun buffer glTF 2.0 binary (.glb) dan tulis ke output_path."""
    nodes_spec = _build_all_anatomical_nodes()

    bin_chunks = bytearray()
    buffer_views = []
    accessors = []
    materials = []
    meshes = []
    nodes = []

    def _append_bytes(raw: bytes, target: int) -> tuple[int, int]:
        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)
        offset = len(bin_chunks)
        bin_chunks.extend(raw)
        bv_idx = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": len(raw),
                "target": target,
            }
        )
        return bv_idx, len(raw)

    total_verts = 0
    total_tris = 0

    for idx, spec in enumerate(nodes_spec):
        pos = np.ascontiguousarray(spec["positions"], dtype=np.float32)
        norm = np.ascontiguousarray(spec["normals"], dtype=np.float32)
        ind = np.ascontiguousarray(spec["indices"], dtype=np.uint32)

        total_verts += len(pos)
        total_tris += len(ind) // 3

        bv_pos, _ = _append_bytes(pos.tobytes(), 34962)
        bv_norm, _ = _append_bytes(norm.tobytes(), 34962)
        bv_ind, _ = _append_bytes(ind.tobytes(), 34963)

        acc_pos = len(accessors)
        accessors.append(
            {
                "bufferView": bv_pos,
                "byteOffset": 0,
                "componentType": 5126,  # FLOAT
                "count": int(len(pos)),
                "type": "VEC3",
                "min": pos.min(axis=0).astype(float).tolist(),
                "max": pos.max(axis=0).astype(float).tolist(),
            }
        )

        acc_norm = len(accessors)
        accessors.append(
            {
                "bufferView": bv_norm,
                "byteOffset": 0,
                "componentType": 5126,
                "count": int(len(norm)),
                "type": "VEC3",
            }
        )

        acc_ind = len(accessors)
        accessors.append(
            {
                "bufferView": bv_ind,
                "byteOffset": 0,
                "componentType": 5125,  # UNSIGNED_INT
                "count": int(len(ind)),
                "type": "SCALAR",
            }
        )

        mat_idx = len(materials)
        materials.append(
            {
                "name": f"Mat_{spec['name']}",
                "pbrMetallicRoughness": {
                    "baseColorFactor": spec["color"],
                    "metallicFactor": spec["metallic"],
                    "roughnessFactor": spec["roughness"],
                },
            }
        )

        mesh_idx = len(meshes)
        meshes.append(
            {
                "name": spec["name"],
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": acc_pos,
                            "NORMAL": acc_norm,
                        },
                        "indices": acc_ind,
                        "material": mat_idx,
                    }
                ],
            }
        )

        nodes.append({"name": spec["name"], "mesh": mesh_idx})

    while len(bin_chunks) % 4 != 0:
        bin_chunks.append(0)

    gltf_json = {
        "asset": {
            "version": "2.0",
            "generator": "CardioRisk-Anatomical-GLB-Generator",
        },
        "scene": 0,
        "scenes": [{"name": "HeartScene", "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_chunks)}],
    }

    json_bytes = json.dumps(gltf_json, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    header = struct.pack("<III", 0x46546C67, 2, total_length)
    json_header = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    bin_header = struct.pack("<II", len(bin_chunks), 0x004E4942)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as fp:
        fp.write(header)
        fp.write(json_header)
        fp.write(json_bytes)
        fp.write(bin_header)
        fp.write(bin_chunks)

    return {
        "path": str(output_path),
        "bytes": total_length,
        "nodes": [n["name"] for n in nodes],
        "vertices": total_verts,
        "triangles": total_tris,
    }


if __name__ == "__main__":
    summary = export_heart_glb()
    print(json.dumps(summary, indent=2))
