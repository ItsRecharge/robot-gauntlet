from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gauntlet.materials.assign import WeightClass

WALL_THICKNESS_M = 0.05



@dataclass(frozen=True)
class BoxGeom:
    name: str
    center: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    material: str
    role: str



@dataclass
class Arena:
    weight_class: WeightClass
    interior: tuple[float, float, float]
    geoms: list[BoxGeom]

    @property
    def floor_z(self) -> float:
        return 0.0

    @property
    def ceiling_z(self) -> float:
        return self.interior[2]

    def material_of(self, geom_name: str) -> str:
        for g in self.geoms:
            if g.name == geom_name:
                return g.material
        raise KeyError(geom_name)

    def center_point(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.interior[2] * 0.5])


def build_arena(weight_class: WeightClass, wall_thickness: float = WALL_THICKNESS_M) -> Arena:
    L = weight_class.cage_length_m
    W = weight_class.cage_width_m
    H = weight_class.cage_height_m
    t = wall_thickness  # walls sit outside the interior box
    hl, hw = L / 2.0, W / 2.0
    wall = weight_class.wall_material
    floor = weight_class.floor_material

    geoms: list[BoxGeom] = [
        BoxGeom("floor", (0.0, 0.0, -t / 2.0),
                (hl + t, hw + t, t / 2.0), floor, "floor"),
        BoxGeom("ceiling", (0.0, 0.0, H + t / 2.0),
                (hl + t, hw + t, t / 2.0), wall, "ceiling"),
        BoxGeom("wall_px", (hl + t / 2.0, 0.0, H / 2.0),
                (t / 2.0, hw + t, H / 2.0), wall, "wall"),
        BoxGeom("wall_nx", (-hl - t / 2.0, 0.0, H / 2.0),
                (t / 2.0, hw + t, H / 2.0), wall, "wall"),
        BoxGeom("wall_py", (0.0, hw + t / 2.0, H / 2.0),
                (hl + t, t / 2.0, H / 2.0), wall, "wall"),
        BoxGeom("wall_ny", (0.0, -hw - t / 2.0, H / 2.0),
                (hl + t, t / 2.0, H / 2.0), wall, "wall"),
    ]
    return Arena(weight_class=weight_class, interior=(L, W, H), geoms=geoms)
