from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

from gauntlet.logging_setup import get_logger
from gauntlet.materials.library import Material
from gauntlet.validation import validate_mesh, validate_scale

logger = get_logger(__name__)

DEFAULT_MAX_PARTS = 64


SAMPLE_SCALE_TO_M = 0.01



def sample_bot_path() -> str:
    if getattr(sys, "frozen", False):
        root = Path(sys._MEIPASS)
    else:
        root = Path(__file__).resolve().parents[2]
    return str(root / "data" / "sample_bots" / "bot_test_1.stl")



def _hull_or_none(mesh: trimesh.Trimesh):
    try:
        with np.errstate(invalid="ignore", divide="ignore"):
            return mesh.convex_hull
    except Exception:
        logger.debug("convex hull failed for a degenerate component "
                     "(%d verts, %d faces); treating as zero-volume",
                     len(mesh.vertices), len(mesh.faces), exc_info=True)
        return None


def _finite_centroid(mesh: trimesh.Trimesh) -> np.ndarray:
    ctr = np.asarray(mesh.centroid, dtype=float)
    if not np.all(np.isfinite(ctr)):
        ctr = np.asarray(mesh.vertices, dtype=float).mean(axis=0)
    return ctr


def _mass_properties(mesh: trimesh.Trimesh, density: float):
    src = mesh if mesh.is_watertight else _hull_or_none(mesh)  # open meshes dont have a real volume so use the hull
    if src is None or float(src.volume) <= 0.0:
        return 0.0, _finite_centroid(mesh), np.zeros((3, 3))
    src = src.copy()
    src.density = float(density)
    with np.errstate(invalid="ignore", divide="ignore"):
        mass = float(src.mass)
        com = np.asarray(src.center_mass, dtype=float)
        inrt = np.asarray(src.moment_inertia, dtype=float)
    if not (np.isfinite(mass) and np.all(np.isfinite(com))
            and np.all(np.isfinite(inrt))):
        return 0.0, _finite_centroid(mesh), np.zeros((3, 3))
    return mass, com, inrt


def _shift_inertia(inertia: np.ndarray, mass: float, offset: np.ndarray) -> np.ndarray:
    d = np.asarray(offset, dtype=float)
    return inertia + mass * (float(d @ d) * np.eye(3) - np.outer(d, d))  # parallel axis



@dataclass
class Part:
    index: int
    mesh: trimesh.Trimesh
    face_ids: np.ndarray
    name: str = ""
    material: Material | None = None
    is_brace: bool = False
    watertight_fallback: bool = field(init=False, default=False)

    def __post_init__(self):
        if not self.name:
            self.name = f"part_{self.index}"
        self.watertight_fallback = not bool(self.mesh.is_watertight)

    @property
    def volume_m3(self) -> float:
        if self.mesh.is_watertight:
            return abs(float(self.mesh.volume))
        hull = _hull_or_none(self.mesh)
        if hull is None:
            return 0.0
        with np.errstate(invalid="ignore", divide="ignore"):
            return abs(float(hull.volume))


    @property
    def surface_area_m2(self) -> float:
        return float(self.mesh.area)


    @property
    def centroid(self) -> np.ndarray:
        return np.asarray(self.mesh.centroid, dtype=float)

    @property
    def bounds(self) -> np.ndarray:
        return np.asarray(self.mesh.bounds, dtype=float)

    @property
    def mass_kg(self) -> float:
        if self.material is None:
            return 0.0
        return self.volume_m3 * self.material.density

    def mass_properties(self):
        if self.material is None:
            return 0.0, self.centroid, np.zeros((3, 3))
        return _mass_properties(self.mesh, self.material.density)


def _weld(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    welded = mesh.copy()
    welded.merge_vertices()  # stl has every tri seperate, weld first or nothing connects
    welded.update_faces(welded.unique_faces())
    welded.remove_unreferenced_vertices()
    return welded


def _connected_components(mesh: trimesh.Trimesh) -> list[np.ndarray]:
    n_faces = len(mesh.faces)
    if n_faces == 0:
        return []
    comps = trimesh.graph.connected_components(
        mesh.face_adjacency, nodes=np.arange(n_faces)
    )
    return sorted(
        (np.asarray(c, dtype=np.int64) for c in comps),
        key=len, reverse=True,
    )


def _cap_components(
    comps: list[np.ndarray], max_parts: int | None
) -> list[np.ndarray]:
    if max_parts is None or len(comps) <= max_parts:
        return comps
    keep_big = comps[: max_parts - 1]
    rest = np.concatenate(comps[max_parts - 1:])  # dump all the little bits in one part
    logger.info(
        "capping %d mesh components to %d parts (largest %d kept, %d fragments "
        "merged into one aggregate part)",
        len(comps), max_parts, max_parts - 1, len(comps) - (max_parts - 1),
    )
    return [*keep_big, rest]



def _parts_from_components(
    mesh: trimesh.Trimesh, comps: list[np.ndarray]
) -> list[Part]:
    out: list[Part] = []
    for i, face_ids in enumerate(comps):
        face_ids = np.asarray(face_ids, dtype=np.int64)
        sub = mesh.submesh([face_ids], append=False, repair=False)[0]
        out.append(Part(index=i, mesh=sub, face_ids=face_ids))
    return out


def segment_mesh(
    mesh: trimesh.Trimesh, max_parts: int | None = DEFAULT_MAX_PARTS
) -> list[Part]:
    return _parts_from_components(
        mesh, _cap_components(_connected_components(mesh), max_parts)
    )


class BotModel:
    def __init__(self, original: trimesh.Trimesh, parts: list[Part],
                 source_fragments: int | None = None):
        self.original = original
        self.parts = parts
        self.source_fragments = (
            len(parts) if source_fragments is None else int(source_fragments)
        )


    def assign_material(self, part_index: int, material: Material) -> None:
        self.parts[part_index].material = material


    def assign_material_to_all(self, material: Material) -> None:
        for p in self.parts:
            p.material = material

    def set_brace(self, part_index: int, is_brace: bool = True) -> None:
        self.parts[part_index].is_brace = is_brace


    def merge(self, indices: list[int]) -> None:
        indices = sorted(set(indices))
        if len(indices) < 2:
            return
        first = self.parts[indices[0]]
        mfaces = np.concatenate([self.parts[i].face_ids for i in indices])
        mmesh = self.original.submesh([mfaces], append=True, repair=False)
        newp = Part(
            index=first.index,
            mesh=mmesh,
            face_ids=mfaces,
            name=first.name,
            material=first.material,
            is_brace=any(self.parts[i].is_brace for i in indices),
        )
        rest = [p for j, p in enumerate(self.parts) if j not in indices]
        rest.insert(0, newp)
        self.parts = self._reindex(rest)  # self.parts = rest

    @staticmethod
    def _reindex(parts: list[Part]) -> list[Part]:
        for new_i, p in enumerate(parts):
            p.index = new_i
        return parts

    def total_mass(self) -> float:
        return float(sum(p.mass_kg for p in self.parts))

    def center_of_mass(self) -> np.ndarray:
        mtot = self.total_mass()
        if mtot <= 0:  #nothing assigned yet
            return np.asarray(self.original.centroid, dtype=float)
        sm = np.zeros(3)
        for p in self.parts:
            m, com, _ = p.mass_properties()
            sm += m * com
        return sm / mtot

    def inertia_tensor(self) -> np.ndarray:
        cm_tot = self.center_of_mass()
        inr = np.zeros((3, 3))
        for p in self.parts:
            m, com, iloc = p.mass_properties()
            if m <= 0:
                continue
            inr += _shift_inertia(iloc, m, cm_tot - com)  # inr += iloc
        return inr

    def assigned(self) -> bool:
        return all(p.material is not None for p in self.parts)


def segment_scene(scene: trimesh.Scene, scale_to_m: float = 1.0):
    seperate_meshes: list[trimesh.Trimesh] = []
    parts: list[Part] = []
    off = 0
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        g = scene.geometry[geom_name].copy()
        g.apply_transform(transform)  # bake the node transform in
        if scale_to_m != 1.0:
            g.apply_scale(float(scale_to_m))
        n = len(g.faces)
        if n == 0:
            continue
        parts.append(Part(
            index=len(parts), mesh=g,
            face_ids=np.arange(off, off + n, dtype=np.int64),
            name=str(geom_name),
        ))
        seperate_meshes.append(g)
        off += n
    original = trimesh.util.concatenate(seperate_meshes) if seperate_meshes else trimesh.Trimesh()
    return original, parts


def _cap_named_parts(
    original: trimesh.Trimesh, parts: list[Part], max_parts: int | None
) -> list[Part]:
    if max_parts is None or len(parts) <= max_parts:
        return parts
    by_size = sorted(parts, key=lambda p: len(p.face_ids), reverse=True)
    head = by_size[: max_parts - 1]
    small_faces = np.concatenate([p.face_ids for p in by_size[max_parts - 1:]])
    misc = Part(
        index=0,
        mesh=original.submesh([small_faces], append=True, repair=False),
        face_ids=small_faces,
        name="misc",
        is_brace=any(p.is_brace for p in by_size[max_parts - 1:]),
    )
    out = [*head, misc]
    logger.info(
        "capping %d named bodies to %d parts (smallest %d merged into 'misc')",
        len(parts), max_parts, len(parts) - (max_parts - 1),
    )
    return BotModel._reindex(out)



def load_bot(path: str, scale_to_m: float = 1.0,
             max_parts: int | None = DEFAULT_MAX_PARTS) -> BotModel:
    validate_scale(scale_to_m)
    ld = trimesh.load(path)
    if isinstance(ld, trimesh.Scene):
        original, parts = segment_scene(ld, scale_to_m)
        if len(parts) >= 2:  # one body 3mf is basically an stl, fall thru
            validate_mesh(original)
            nfrag = len(parts)
            return BotModel(original=original,
                            parts=_cap_named_parts(original, parts, max_parts),
                            source_fragments=nfrag)
        mesh = original
    else:
        mesh = ld
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError(f"{path!r} did not load as a mesh or scene")
        if scale_to_m != 1.0:
            mesh.apply_scale(float(scale_to_m))
    mesh = _weld(mesh)  # mesh.merge_vertices()
    validate_mesh(mesh)
    seperate_parts = _connected_components(mesh)
    parts = _parts_from_components(mesh, _cap_components(seperate_parts, max_parts))
    return BotModel(original=mesh, parts=parts, source_fragments=len(seperate_parts))
