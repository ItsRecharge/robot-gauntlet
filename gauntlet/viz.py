from __future__ import annotations

import colorsys
import hashlib

import numpy as np
import pyvista as pv

from gauntlet.damage.fields import vertex_scalars
from gauntlet.damage.model import DamageResult
from gauntlet.logging_setup import get_logger
from gauntlet.mesh.segment import BotModel

logger = get_logger(__name__)

FIELD_SPECS = {
    "energy": {"title": "Impact Energy (J, log)", "cmap": "inferno"},
    "failure": {"title": "Failure Margin (stress / yield)", "cmap": "turbo"},
}


def bot_polydata(bot: BotModel) -> pv.PolyData:
    msh = bot.original

    faces = np.hstack(
        [np.full((len(msh.faces), 1), 3, dtype=np.int64), msh.faces.astype(np.int64)]
    ).ravel()
    return pv.PolyData(np.asarray(msh.vertices, dtype=float), faces)


UNASSIGNED_COLOR = (0.62, 0.65, 0.69)



def face_part_array(bot: BotModel) -> np.ndarray:
    fparts = np.zeros(len(bot.original.faces), dtype=np.int64)
    for p in bot.parts:
        fparts[p.face_ids] = p.index
    return fparts


def part_at_cell(face_part: np.ndarray, cell_id):
    if cell_id is None or cell_id < 0 or cell_id >= len(face_part):
        return None
    return int(face_part[cell_id])



def material_color(name: str) -> tuple[float, float, float]:
    digest = hashlib.sha1(name.encode("utf-8")).digest()
    hue = int.from_bytes(digest[:2], "big") / 65535.0
    return colorsys.hsv_to_rgb(hue, 0.55, 0.85)  # sha1 not hash(), hash() is salted per run



def _to_u8(rgb) -> np.ndarray:
    return np.array([round(float(c) * 255) for c in rgb], dtype=np.uint8)


def face_material_colors(bot: BotModel) -> np.ndarray:
    cols = np.empty((len(bot.original.faces), 3), dtype=np.uint8)
    for p in bot.parts:
        rgb = material_color(p.material.name) if p.material is not None \
            else UNASSIGNED_COLOR
        cols[p.face_ids] = _to_u8(rgb)
    return cols


def face_field_values(result: DamageResult, mode: str) -> np.ndarray:
    vals = result.energy_per_face if mode == "energy" else result.failure_margin_per_face
    return np.asarray(vals, dtype=float)


def _subdiv_level(n_faces: int, target: int = 20000) -> int:
    n, fc = 0, max(int(n_faces), 1)
    while fc * 4 <= target and n < 3:  # each level is 4x the faces
        fc *= 4
        n += 1
    return n


def scalar_bar_spec(mode: str, title: str | None = None) -> dict:
    sp = FIELD_SPECS[mode]

    return {
        "title": title or sp["title"], "color": "#1b2733",
        "n_labels": 5, "fmt": "%.2g", "vertical": True,
        "title_font_size": 16, "label_font_size": 13,
    }



def heat_mesh_kwargs(mode, cmap, clim, title, log_scale) -> dict:
    kw = dict(
        scalars=mode, preference="point", cmap=cmap, clim=clim, log_scale=log_scale,
        interpolate_before_map=True, smooth_shading=True, show_edges=False,
        nan_color=UNASSIGNED_COLOR, nan_opacity=1.0,
        ambient=0.30, diffuse=0.68, specular=0.10,
        scalar_bar_args=scalar_bar_spec(mode, title),
    )
    if mode == "failure":
        kw["annotations"] = {1.0: "YIELD"}
    return kw


def _faces_to_pv(faces: np.ndarray) -> np.ndarray:
    faces = np.asarray(faces, dtype=np.int64)
    return np.hstack(
        [np.full((len(faces), 1), 3, dtype=np.int64), faces]).ravel()


def _subdivide_field(verts, faces, vert_vals, levels):
    import trimesh
    vv = np.asarray(verts, dtype=float)
    ff = np.asarray(faces)
    sc = np.asarray(vert_vals, dtype=float).reshape(-1, 1)
    for _ in range(levels):
        vv, ff, attrs = trimesh.remesh.subdivide(vv, ff, vertex_attributes={"s": sc})
        sc = np.asarray(attrs["s"], dtype=float).reshape(-1, 1)
    return vv, ff, sc.reshape(-1)



def attach_field_smooth(
    base_poly: pv.PolyData, bot: BotModel, result: DamageResult, mode: str,
    subdivisions: int | None = None,
):
    fvals = face_field_values(result, mode)
    verts = np.asarray(bot.original.vertices, dtype=float)
    faces = np.asarray(bot.original.faces)
    vvals = vertex_scalars(faces, len(verts), fvals)

    lvls = _subdiv_level(len(faces)) if subdivisions is None else int(subdivisions)
    sv, sf, svals = verts, faces, vvals
    if lvls > 0:
        try:
            sv, sf, svals = _subdivide_field(verts, faces, vvals, lvls)
            if len(svals) != len(sv):  # trimesh sometimes drops the attrs, bail
                sv, sf, svals = verts, faces, vvals
        except Exception:
            logger.warning("heatmap subdivision failed; rendering on the "
                           "un-subdivided mesh.", exc_info=True)
            sv, sf, svals = verts, faces, vvals

    hm = pv.PolyData(sv, _faces_to_pv(sf))
    pos_vals = svals[svals > 0]
    shown = svals.astype(float).copy()
    shown[shown < 0] = 0.0

    spec = FIELD_SPECS[mode]
    if mode == "failure":
        vmax = float(pos_vals.max()) if pos_vals.size else 0.0
        clim, title, log_scale = [0.0, max(1.0, vmax)], spec["title"], False  # always show the yield line even if nothing yields
    elif pos_vals.size == 0:
        clim, title, log_scale = [0.0, 1e-9], "Impact Energy (J)", False
    else:
        vmin, vmax = float(pos_vals.min()), float(pos_vals.max())
        if vmax <= vmin:
            vmax = vmin * 1.0001 + 1e-12  # vmax = vmin + 1
        shown[shown <= 0] = vmin  # log scale cant do 0
        clim, title, log_scale = [vmin, vmax], spec["title"], True

    hm.point_data[mode] = shown
    hm.set_active_scalars(mode, preference="point")
    return hm, spec["cmap"], clim, title, log_scale


def render_heatmap_png(
    bot: BotModel,
    result: DamageResult,
    mode: str,
    path: str,
    size: tuple[int, int] = (960, 720),
) -> str:
    poly = bot_polydata(bot)
    heat, cmap, clim, title, log_scale = attach_field_smooth(poly, bot, result, mode)
    pl = pv.Plotter(off_screen=True, window_size=list(size))
    try:
        pl.set_background("#c7d0d9", top="#eef2f6")
        pl.add_mesh(heat, **heat_mesh_kwargs(mode, cmap, clim, title, log_scale))
        if mode == "failure":
            pl.add_text("margin >= 1.0 = yields", position="upper_right",
                             font_size=10, color="#1b2733")
        try:
            pl.enable_anti_aliasing("ssaa")
            pl.enable_ssao(radius=0.05)  # pl.enable_ssao()
        except Exception:
            logger.debug("SSAA/SSAO unavailable for offscreen heatmap render", exc_info=True)
        pl.add_axes(color="#1b2733")
        pl.view_isometric()  # pl.view_xy()
        pl.screenshot(path)
    finally:
        pl.close()
    return path
