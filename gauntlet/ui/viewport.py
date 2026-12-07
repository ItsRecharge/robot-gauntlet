from __future__ import annotations

import numpy as np
from PySide6 import QtCore
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkCellPicker

from gauntlet import viz
from gauntlet.arena.nhrl import Arena
from gauntlet.damage.model import DamageResult
from gauntlet.logging_setup import get_logger
from gauntlet.mesh.segment import BotModel
from gauntlet.sim.recorder import SimTrace

logger = get_logger(__name__)



def _matrix(pos, quat) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()  # wxyz again
    mat = np.eye(4)
    mat[:3, :3] = rot
    mat[:3, 3] = np.asarray(pos, dtype=float)
    return mat


def rest_matrix(min_z: float, clearance: float = 1e-3) -> np.ndarray:
    mat = np.eye(4)
    mat[2, 3] = -float(min_z) + clearance  # sit it on the floor not half thru it
    return mat


class BotViewport(QtInteractor):
    part_clicked = QtCore.Signal(int, bool)


    def __init__(self, parent=None):
        super().__init__(parent)
        self.bot: BotModel | None = None
        self.poly = None
        self.bot_actor = None
        self.trace: SimTrace | None = None
        self.result: DamageResult | None = None
        self._mode = "solid"
        self._face_part: np.ndarray | None = None
        self._selection: set[int] = set()
        self._highlight_actor = None
        self._feature_actor = None
        self._view_gizmo = None
        self._arena_shown = False
        self._rest_matrix = np.eye(4)
        self._last_event: str | None = None
        self._init_picking()
        self._setup_studio()

    def _setup_studio(self) -> None:
        import pyvista as pv
        self.set_background("#c7d0d9", top="#eef2f6")
        try:
            self.enable_anti_aliasing("ssaa")
        except Exception:
            logger.debug("SSAA anti-aliasing unavailable on this GL stack", exc_info=True)
        try:
            self.enable_depth_peeling(number_of_peels=8, occlusion_ratio=0.0)  # for the see thru cage walls
        except Exception:
            logger.debug("depth peeling unavailable on this GL stack", exc_info=True)
        try:
            self.enable_ssao(radius=0.05)
        except Exception:
            logger.debug("SSAO unavailable on this GL stack", exc_info=True)
        lights = (
            dict(position=(6.0, -6.0, 8.0), color=(1.0, 0.97, 0.92), intensity=1.25),
            dict(position=(-7.0, -3.0, 4.0), color=(0.90, 0.94, 1.0), intensity=0.55),
            dict(position=(0.0, 7.0, 5.0), color=(0.96, 0.98, 1.0), intensity=0.70),
        )
        self.renderer.RemoveAllLights()
        for lt in lights:
            lgt = pv.Light(position=lt["position"], focal_point=(0, 0, 0),
                             color=lt["color"], intensity=lt["intensity"])
            lgt.positional = False  #directional, positional ones looked blotchy
            self.renderer.AddLight(lgt)

    def _init_picking(self) -> None:
        self._picker = vtkCellPicker()
        self._picker.SetTolerance(0.001)  # 0.005 kept grabbing the wrong part
        self._press_xy = None
        ir = self.iren.interactor
        ir.AddObserver("LeftButtonPressEvent", self._on_press)
        ir.AddObserver("LeftButtonReleaseEvent", self._on_release)

    def _on_press(self, obj, event) -> None:
        self._press_xy = obj.GetEventPosition()

    def _pick_bot(self, x, y) -> bool:
        if self.bot_actor is None:
            return False
        self._picker.InitializePickList()
        self._picker.AddPickList(self.bot_actor)
        self._picker.PickFromListOn()
        self._picker.Pick(x, y, 0, self.renderer)
        return self._picker.GetActor() is self.bot_actor

    def _on_release(self, obj, event) -> None:
        pr, self._press_xy = self._press_xy, None
        if pr is None or self.bot is None or self.bot_actor is None \
                or self._face_part is None:
            return
        if self._mode != "solid":
            return
        x, y = obj.GetEventPosition()
        if abs(x - pr[0]) > 3 or abs(y - pr[1]) > 3:  # moved = was a camera drag not a click
            return
        if not self._pick_bot(x, y):
            return
        pidx = viz.part_at_cell(self._face_part, self._picker.GetCellId())
        if pidx is None:
            return
        add_sel = bool(obj.GetControlKey() or obj.GetShiftKey())
        self.part_clicked.emit(pidx, add_sel)

    def _set_bot_actor(self, mesh=None, **kwargs) -> None:
        if self.bot_actor is not None:
            self.remove_actor(self.bot_actor, render=False)
        self.bot_actor = self.add_mesh(mesh if mesh is not None else self.poly, **kwargs)

    def _clear_scalar_bars(self) -> None:
        try:
            for title in list(self.scalar_bars.keys()):
                self.remove_scalar_bar(title, render=False)
        except Exception:
            logger.debug("failed to clear scalar bars", exc_info=True)

    def set_bot(self, bot: BotModel) -> None:
        self.bot = bot
        self.poly = viz.bot_polydata(bot)
        self._face_part = viz.face_part_array(bot)
        self._rest_matrix = rest_matrix(float(bot.original.bounds[0][2]))
        self._last_event = None
        self.set_event_label("")
        self._clear_highlight()
        self._selection = set()
        self._mode = "solid"
        self._show_solid()
        self._ensure_view_gizmo()
        self.reset_camera()
        self.render()


    def _ensure_view_gizmo(self) -> None:
        if self._view_gizmo is not None:
            return
        try:
            w = self.add_camera_orientation_widget()
            w.GetRepresentation().AnchorToLowerLeft()
            self._view_gizmo = w
        except Exception:
            logger.debug("camera orientation widget unavailable; using axes triad",
                         exc_info=True)
            self.add_axes(color="black")


    def _show_solid(self) -> None:
        self._clear_scalar_bars()
        self.poly.cell_data["material_rgb"] = viz.face_material_colors(self.bot)
        self._set_bot_actor(scalars="material_rgb", rgb=True, preference="cell",
                            show_scalar_bar=False, show_edges=False,
                            ambient=0.15, diffuse=0.92, specular=0.5,
                            specular_power=28)
        self.bot_actor.user_matrix = self._rest_matrix
        self._show_feature_edges()

    def _show_feature_edges(self) -> None:
        self._clear_feature_edges()
        if self.poly is None:
            return
        try:
            edg = self.poly.extract_feature_edges(
                feature_angle=35, boundary_edges=True, non_manifold_edges=True,  # feature_angle=30
                feature_edges=True, manifold_edges=False)
        except Exception:
            logger.debug("feature-edge extraction failed", exc_info=True)
            return
        if edg.n_points == 0:
            return
        act = self.add_mesh(edg, color="#22303a", line_width=1, lighting=False,
                              show_scalar_bar=False, reset_camera=False)
        act.user_matrix = self._rest_matrix
        self._feature_actor = act


    def _clear_feature_edges(self) -> None:
        if self._feature_actor is not None:
            self.remove_actor(self._feature_actor, render=False)
            self._feature_actor = None

    def refresh_materials(self) -> None:
        if self.bot is None or self.poly is None or self._mode != "solid":
            return
        self._show_solid()
        self.set_selection(self._selection)


    def set_selection(self, indices) -> None:
        self._selection = {int(i) for i in indices}
        self._clear_highlight()
        if (self.bot is None or self.poly is None or self._face_part is None
                or not self._selection):
            self.render()
            return
        cells = np.nonzero(np.isin(self._face_part, list(self._selection)))[0]
        if len(cells):
            sub = self.poly.extract_cells(cells)
            act = self.add_mesh(
                sub, color="#ffcc00", show_edges=True, edge_color="#7a5b00",
                line_width=2, show_scalar_bar=False, reset_camera=False)
            if self.bot_actor is not None:
                act.user_matrix = self.bot_actor.user_matrix
            self._highlight_actor = act
        self.render()

    def _clear_highlight(self) -> None:
        if self._highlight_actor is not None:
            self.remove_actor(self._highlight_actor, render=False)
            self._highlight_actor = None

    def show_arena(self, arena: Arena) -> None:
        for g in arena.geoms:
            bx = self._box(g.center, g.half_extents)
            op = 1.0 if g.role == "floor" else 0.07  # walls mostly see thru so u can still see the bot
            col = "#5b6168" if g.role == "floor" else "#8fa6c4"
            self.add_mesh(bx, color=col, opacity=op, name=f"arena_{g.name}",
                          ambient=0.2, diffuse=0.8, specular=0.1)
        self._add_floor_grid(arena)
        self._arena_shown = True
        self.reset_camera()
        self.render()


    def _add_floor_grid(self, arena: Arena) -> None:
        import pyvista as pv
        L, W, _H = arena.interior
        flr = pv.Plane(center=(0.0, 0.0, 0.002), direction=(0.0, 0.0, 1.0),
                        i_size=L, j_size=W, i_resolution=12, j_resolution=12)
        self.add_mesh(flr, style="wireframe", color="#8b949d", opacity=0.35,
                      line_width=1, name="arena_grid", show_scalar_bar=False,
                      reset_camera=False, lighting=False)

    def hide_arena(self) -> None:
        for name in [n for n in self.renderer.actors if n.startswith("arena_")]:
            self.remove_actor(name, render=False)
        self._arena_shown = False
        self.render()

    @staticmethod
    def _box(center, half):
        import pyvista as pv
        c, h = np.asarray(center), np.asarray(half)
        return pv.Box(bounds=(c[0] - h[0], c[0] + h[0],
                              c[1] - h[1], c[1] + h[1],
                              c[2] - h[2], c[2] + h[2]))


    def set_trace(self, trace: SimTrace) -> None:
        self.trace = trace


    @property
    def n_frames(self) -> int:
        return len(self.trace.frames) if self.trace else 0

    def set_event_label(self, text: str) -> None:
        if not text:
            try:
                self.remove_actor("event_label", render=False)
            except Exception:
                logger.debug("failed to clear event label actor", exc_info=True)
            return
        self.add_text(text, position="upper_left", font_size=12,
                      color="#1b2733", name="event_label")

    def begin_live(self) -> None:
        if self.bot is None or self.poly is None:
            return
        self._mode = "solid"
        self._last_event = None
        self.set_event_label("")
        self._show_solid()
        self.render()

    def show_live_pose(self, pos, quat, event: str = "") -> None:
        if self.bot_actor is None:
            return
        mtx = _matrix(pos, quat)
        self.bot_actor.user_matrix = mtx
        if self._highlight_actor is not None:
            self._highlight_actor.user_matrix = mtx
        if self._feature_actor is not None:
            self._feature_actor.user_matrix = mtx
        if event and event != self._last_event:  # only redo the label when it changes, its slow
            self._last_event = event
            self.set_event_label(event)
        self.render()

    def show_frame(self, i: int) -> None:
        if not self.trace or self.bot_actor is None or self.n_frames == 0:
            return
        i = max(0, min(i, self.n_frames - 1))  # slider can overshoot by one
        fr = self.trace.frames[i]
        mtx = _matrix(fr.pos, fr.quat)
        self.bot_actor.user_matrix = mtx
        if self._highlight_actor is not None:
            self._highlight_actor.user_matrix = mtx
        if self._feature_actor is not None:
            self._feature_actor.user_matrix = mtx
        if fr.event != self._last_event:
            self._last_event = fr.event
            self.set_event_label(fr.event)
        self.render()

    def set_result(self, result: DamageResult) -> None:
        self.result = result

    def show_heatmap(self, mode: str) -> None:
        if self.bot is None or self.poly is None:
            return
        self._mode = mode
        if mode == "solid" or self.result is None:
            self._show_solid()
            self.set_selection(self._selection)
            return
        self._clear_highlight()
        self._clear_feature_edges()
        self._clear_scalar_bars()
        self._last_event = None
        self.set_event_label("")
        hm, cmap, clim, title, log_scale = viz.attach_field_smooth(
            self.poly, self.bot, self.result, mode)
        self._set_bot_actor(
            mesh=hm, **viz.heat_mesh_kwargs(mode, cmap, clim, title, log_scale))
        self.bot_actor.user_matrix = self._rest_matrix
        self.render()



class BotOnlyView(QtInteractor):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.bot: BotModel | None = None
        self.poly = None
        self.result: DamageResult | None = None
        self._mode = "failure"
        self._actor = None
        self._rest = np.eye(4)
        self.set_background("#c7d0d9", top="#eef2f6")
        try:
            self.enable_anti_aliasing("ssaa")
        except Exception:
            logger.debug("SSAA anti-aliasing unavailable on this GL stack", exc_info=True)
        self._spin = QtCore.QTimer(self)

        self._spin.setInterval(33)  #~30fps
        self._spin.timeout.connect(self._turntable)

    def set_bot(self, bot: BotModel) -> None:
        self._spin.stop()
        self.bot = bot
        self.poly = viz.bot_polydata(bot)
        self.result = None

        self._rest = rest_matrix(float(bot.original.bounds[0][2]))
        self._show_solid()
        self.reset_camera()
        self.render()


    def _clear_scalar_bars(self) -> None:
        try:
            for title in list(self.scalar_bars.keys()):
                self.remove_scalar_bar(title, render=False)
        except Exception:
            logger.debug("failed to clear scalar bars", exc_info=True)

    def _show_solid(self) -> None:
        if self.bot is None or self.poly is None:
            return
        if self._actor is not None:
            self.remove_actor(self._actor, render=False)
        self._clear_scalar_bars()
        self.poly.cell_data["material_rgb"] = viz.face_material_colors(self.bot)
        self._actor = self.add_mesh(
            self.poly, scalars="material_rgb", rgb=True, preference="cell",
            show_scalar_bar=False, show_edges=False,
            ambient=0.2, diffuse=0.85, specular=0.3, specular_power=18)
        self._actor.user_matrix = self._rest

    def refresh_materials(self) -> None:
        if self.bot is None or self.result is not None:
            return
        self._show_solid()
        self.render()

    def begin_live(self) -> None:
        self._spin.stop()
        self.result = None
        if self.bot is not None:
            self._show_solid()
            self.render()

    def show_final(self, result: DamageResult, mode: str = "failure") -> None:
        self.result = result
        self._mode = mode if mode in ("energy", "failure") else "failure"
        self._paint_heatmap()

        self._spin.start()

    def set_mode(self, mode: str) -> None:
        if mode == "solid" or self.result is None:
            self._spin.stop()
            if self.bot is not None:
                self._show_solid()
                self.render()
            return
        self._mode = mode
        self._paint_heatmap()
        if not self._spin.isActive():
            self._spin.start()


    def _paint_heatmap(self) -> None:
        if self.bot is None or self.poly is None or self.result is None:
            return
        if self._actor is not None:
            self.remove_actor(self._actor, render=False)
        self._clear_scalar_bars()
        hm, cmap, clim, title, log_scale = viz.attach_field_smooth(
            self.poly, self.bot, self.result, self._mode)
        self._actor = self.add_mesh(
            hm, **viz.heat_mesh_kwargs(self._mode, cmap, clim, title, log_scale))
        self._actor.user_matrix = self._rest
        self.render()

    def _turntable(self) -> None:
        try:
            self.camera.Azimuth(0.6)  # 1.0 spun way too fast
            self.render()
        except Exception:
            logger.debug("turntable spin step failed", exc_info=True)
