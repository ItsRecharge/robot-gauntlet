from __future__ import annotations

import numpy as np

from gauntlet.arena.nhrl import Arena
from gauntlet.config import DEFAULT_CONFIG
from gauntlet.logging_setup import get_logger
from gauntlet.mesh.segment import BotModel

logger = get_logger(__name__)


_CONTACT = DEFAULT_CONFIG.contact.material_friction_bounce



def _fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in np.ravel(values))



def _inflate_if_flat(verts: np.ndarray) -> np.ndarray:
    if len(verts) < 4:
        return verts
    ctr = verts - verts.mean(axis=0)
    sv = np.linalg.svd(ctr, compute_uv=False)  # flat plates make the mujoco hull choke
    ext = max(float(np.ptp(verts, axis=0).max()), 1e-9)
    if sv[-1] >= 1e-6 * ext:
        return verts
    normal = np.linalg.svd(ctr, full_matrices=True)[2][-1]
    thk = 0.01 * ext  # thk = 0.001
    return np.vstack([verts + normal * thk, verts - normal * thk])


def _hull_vertices(part) -> np.ndarray:
    try:
        with np.errstate(invalid="ignore", divide="ignore"):
            vts = np.asarray(part.mesh.convex_hull.vertices, dtype=float)
    except Exception:
        logger.debug("convex hull failed for part %r; using raw vertices",
                     getattr(part, "name", "?"), exc_info=True)
        vts = np.asarray(part.mesh.vertices, dtype=float)
    if len(vts) < 4:
        c = vts.mean(axis=0) if len(vts) else np.zeros(3)
        eps = 1e-3  #tiny tetra so it still compiles
        vts = np.vstack([c + [eps, 0, 0], c - [eps, 0, 0],
                           c + [0, eps, 0], c + [0, 0, eps]])
    return _inflate_if_flat(vts)



def build_mjcf(
    arena: Arena,
    bot: BotModel,
    timestep: float = DEFAULT_CONFIG.sim.timestep,
    use_explicit_inertia: bool = True,
) -> tuple[str, dict[str, int]]:
    mass = bot.total_mass()
    com = bot.center_of_mass()
    inertia = bot.inertia_tensor()

    assets, geoms = [], []
    geom_map: dict[str, int] = {}
    for p in bot.parts:
        verts = _hull_vertices(p)
        mesh_name = f"hull_{p.index}"
        assets.append(f'    <mesh name="{mesh_name}" vertex="{_fmt(verts)}"/>')
        geom_name = f"bot_part_{p.index}"
        geom_map[geom_name] = p.index
        cat = p.material.category if p.material else "metal"
        fric, bounce = _CONTACT.get(cat, _CONTACT["metal"])
        density = p.material.density if p.material else 1000.0
        dampratio = max(0.2, 1.0 - 0.7 * bounce)  # dampratio = 1.0
        geoms.append(
            f'      <geom name="{geom_name}" type="mesh" mesh="{mesh_name}" '
            f'friction="{fric} 0.02 0.001" density="{density:.3f}" '
            f'rgba="0.6 0.65 0.7 1" condim="3" solref="0.02 {dampratio:.3f}"/>'
        )



    if use_explicit_inertia and mass > 0:
        isym = 0.5 * (inertia + inertia.T)  # force symmetric, float noise breaks the compile
        full_i = [isym[0, 0], isym[1, 1], isym[2, 2], isym[0, 1], isym[0, 2], isym[1, 2]]
        inertial = (
            f'      <inertial pos="{_fmt(com)}" mass="{mass:.6g}" '
            f'fullinertia="{_fmt(full_i)}"/>'
        )
        compiler = '  <compiler inertiafromgeom="false" angle="radian"/>'
    else:
        inertial = ""
        compiler = '  <compiler inertiafromgeom="true" angle="radian"/>'

    cage_geoms = []
    for g in arena.geoms:
        rgba = "0.4 0.45 0.5 0.25" if g.role != "floor" else "0.3 0.3 0.32 1"
        cage_geoms.append(
            f'    <geom name="{g.name}" type="box" pos="{_fmt(g.center)}" '
            f'size="{_fmt(g.half_extents)}" rgba="{rgba}" condim="3" '
            f'friction="0.5 0.02 0.001"/>'
        )


    xml = f"""<mujoco model="gauntlet">
{compiler}
  <option timestep="{timestep}" gravity="0 0 {DEFAULT_CONFIG.contact.gravity}" integrator="implicitfast"
          solver="Newton" iterations="50" tolerance="1e-10"
          cone="elliptic" impratio="2">
    <flag multiccd="enable"/>
  </option>
  <asset>
{chr(10).join(assets)}
  </asset>
  <worldbody>
{chr(10).join(cage_geoms)}
    <body name="bot" pos="0 0 0">
      <freejoint name="bot_free"/>
{inertial}
{chr(10).join(geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    return xml, geom_map
