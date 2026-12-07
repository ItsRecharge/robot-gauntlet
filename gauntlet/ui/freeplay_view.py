from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6 import QtCore

from gauntlet import viz
from gauntlet.logging_setup import get_logger
from gauntlet.mesh.segment import BotModel
from gauntlet.sim.strike import force_from_energy
from gauntlet.ui.viewport import BotViewport

logger = get_logger(__name__)



def ray_plane_intersect(near, far, plane_pt, plane_n):
    near = np.asarray(near, dtype=float)
    far = np.asarray(far, dtype=float)
    plane_pt = np.asarray(plane_pt, dtype=float)
    plane_n = np.asarray(plane_n, dtype=float)
    d = far - near
    dn = float(np.dot(d, plane_n))
    if abs(dn) < 1e-12:  # ray parallel to the plane
        return None
    t = float(np.dot(plane_pt - near, plane_n) / dn)
    return near + t * d


def elevation_deg(direction) -> float:
    dv = np.asarray(direction, dtype=float)
    return float(np.degrees(np.arcsin(np.clip(-dv[2], -1.0, 1.0))))  # pointing down = positive


def direction_from(elevation_deg_value: float, azimuth_rad: float) -> np.ndarray:
    el = np.radians(elevation_deg_value)
    return np.array([np.cos(el) * np.cos(azimuth_rad),
                     np.cos(el) * np.sin(azimuth_rad),
                     -np.sin(el)])


@dataclass
class FreeplayStrike:
    id: int
    world_point: np.ndarray
    part_index: int
    direction: np.ndarray
    energy_j: float

    arrow_len: float = 0.0

    @property
    def elevation_deg(self) -> float:
        return elevation_deg(self.direction)


    @property
    def azimuth_rad(self) -> float:
        return float(np.arctan2(self.direction[1], self.direction[0]))


@dataclass
class _Drag:
    origin: np.ndarray
    part: int
    plane_n: np.ndarray


class FreeplayViewport(BotViewport):
    strike_added = QtCore.Signal(object)

    ARROW_COLOR = "#d83a2f"
    PREVIEW_COLOR = "#f08c00"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._draw_armed = False
        self._energy_j = 0.0
        self._drag: _Drag | None = None
        self._preview_actor = None
        self._actors: dict[int, list] = {}
        self.strikes: list[FreeplayStrike] = []
        self._next_id = 0
        self._init_draw_observers()

    def _init_draw_observers(self) -> None:
        ir = self.iren.interactor
        ir.AddObserver("LeftButtonPressEvent", self._on_draw_press, 10.0)  # priority 10 so we get it before the camera does
        ir.AddObserver("MouseMoveEvent", self._on_draw_move, 10.0)
        ir.AddObserver("LeftButtonReleaseEvent", self._on_draw_release, 10.0)


    def arm_draw(self, on: bool) -> None:
        self._draw_armed = bool(on)
        if on:
            self.iren.style = None  # kill trackball so dragging draws instead of spinning
            self.setCursor(QtCore.Qt.CursorShape.CrossCursor)
        else:
            self.iren.enable_trackball_style()
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)

    def set_energy(self, energy_j: float) -> None:
        self._energy_j = float(energy_j)


    def rest_translation(self) -> np.ndarray:
        return self._rest_matrix[:3, 3].copy()


    def strike_by_id(self, sid: int) -> FreeplayStrike | None:
        return next((s for s in self.strikes if s.id == sid), None)


    def set_bot(self, bot: BotModel) -> None:
        self.clear_arrows()
        super().set_bot(bot)


    def update_strike(self, sid: int, energy_j: float, elevation: float) -> None:
        stk = self.strike_by_id(sid)
        if stk is None:
            return
        stk.energy_j = float(energy_j)
        stk.direction = direction_from(elevation, stk.azimuth_rad)
        self._draw_strike_actors(stk)
        self.render()


    def remove_strike(self, sid: int) -> None:
        for actor in self._actors.pop(sid, []):
            if actor is not None:
                self.remove_actor(actor, render=False)
        self.strikes = [s for s in self.strikes if s.id != sid]
        self.render()

    def clear_arrows(self) -> None:
        for actors in self._actors.values():
            for actor in actors:
                if actor is not None:
                    self.remove_actor(actor, render=False)
        self._actors.clear()
        self.strikes.clear()
        self._clear_preview()
        self._drag = None
        self.render()


    def _on_draw_press(self, obj, event) -> None:
        if not self._draw_armed or self.bot_actor is None or self._face_part is None:
            return
        x, y = obj.GetEventPosition()
        if not self._pick_bot(x, y):
            self._drag = None
            return
        cam = self.renderer.GetActiveCamera()
        self._drag = _Drag(
            origin=np.asarray(self._picker.GetPickPosition(), dtype=float),
            part=viz.part_at_cell(self._face_part, self._picker.GetCellId()),
            plane_n=np.asarray(cam.GetDirectionOfProjection(), dtype=float))


    def _on_draw_move(self, obj, event) -> None:
        if not self._draw_armed or self._drag is None:
            return
        x, y = obj.GetEventPosition()
        end = self._pixel_to_plane(x, y, self._drag.origin, self._drag.plane_n)
        if end is not None:
            self._show_preview(self._drag.origin, end)

    def _on_draw_release(self, obj, event) -> None:
        if not self._draw_armed or self._drag is None:
            return
        drg, self._drag = self._drag, None
        x, y = obj.GetEventPosition()
        end = self._pixel_to_plane(x, y, drg.origin, drg.plane_n)
        self._clear_preview()
        if end is None:
            self.render()
            return
        v = end - drg.origin
        ln = float(np.linalg.norm(v))
        if ln < 1e-6:  # just a click, no drag
            self.render()
            return
        dirn = (drg.origin - end) / ln  # drag away from the bot = hit toward it
        stk = FreeplayStrike(
            id=self._next_id, world_point=drg.origin, part_index=drg.part,
            direction=dirn, energy_j=self._energy_j, arrow_len=self._arrow_len())
        self._next_id += 1
        self.strikes.append(stk)
        self._draw_strike_actors(stk)
        self.render()
        self.strike_added.emit(stk)


    def _arrow_len(self) -> float:
        if self.bot is None:
            return 1.0
        lo, hi = self.bot.original.bounds
        dg = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo)))
        return max(0.6 * dg, 1e-3)  # return 0.5 * dg

    def _strike_label(self, strike: FreeplayStrike) -> str:
        m = self.bot.total_mass() if self.bot is not None else 1.0
        f = force_from_energy(strike.energy_j, max(m, 1e-9))
        ftxt = f"{f / 1000:.1f} kN" if f >= 1000 else f"{f:.0f} N"
        return f"{ftxt}, {int(round(strike.elevation_deg))}°"

    def set_arrows_visible(self, visible: bool) -> None:
        for actors in self._actors.values():
            for actor in actors:
                if actor is not None:
                    actor.SetVisibility(bool(visible))
        self.render()

    def _draw_strike_actors(self, strike: FreeplayStrike) -> None:
        for actor in self._actors.pop(strike.id, []):
            if actor is not None:
                self.remove_actor(actor, render=False)
        tip = np.asarray(strike.world_point, dtype=float)
        base = tip - strike.direction * strike.arrow_len
        arw = self._make_arrow(base, tip, self.ARROW_COLOR)
        lbl = None
        try:
            lbl = self.add_point_labels(
                [base], [self._strike_label(strike)], font_size=11,
                text_color="#7a1008", shape=None, show_points=False,
                always_visible=True, reset_camera=False)
        except Exception:
            logger.debug("strike label failed", exc_info=True)
        self._actors[strike.id] = [arw, lbl]

    def _pixel_to_plane(self, x, y, plane_pt, plane_n):
        near = self._display_to_world(x, y, 0.0)
        far = self._display_to_world(x, y, 1.0)
        return ray_plane_intersect(near, far, plane_pt, plane_n)

    def _display_to_world(self, x, y, z) -> np.ndarray:
        r = self.renderer
        r.SetDisplayPoint(float(x), float(y), float(z))
        r.DisplayToWorld()
        wx, wy, wz, ww = r.GetWorldPoint()
        if ww != 0.0:  #homogeneous coords
            return np.array([wx / ww, wy / ww, wz / ww])
        return np.array([wx, wy, wz])

    def _make_arrow(self, tail, head, color):
        import pyvista as pv
        v = np.asarray(head, dtype=float) - np.asarray(tail, dtype=float)
        ln = float(np.linalg.norm(v))
        if ln < 1e-9:
            return None
        arw = pv.Arrow(start=tail, direction=v, scale=ln)
        return self.add_mesh(arw, color=color, reset_camera=False,
                             show_scalar_bar=False)

    def _show_preview(self, origin, end) -> None:
        self._clear_preview()
        self._preview_actor = self._make_arrow(end, origin, self.PREVIEW_COLOR)  # was backwards, swapped end/origin
        self.render()

    def _clear_preview(self) -> None:
        if self._preview_actor is not None:
            self.remove_actor(self._preview_actor, render=False)
            self._preview_actor = None
