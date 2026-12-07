from __future__ import annotations

import os
import threading
import time

import numpy as np
from PySide6 import QtCore, QtWidgets

from gauntlet.arena.nhrl import build_arena
from gauntlet.damage.braces import apply_brace_sharing
from gauntlet.damage.model import DamageAccumulator
from gauntlet.errors import ValidationError
from gauntlet.logging_setup import get_logger
from gauntlet.materials.assign import NHRL_CLASSES, validate_weight_class
from gauntlet.materials.library import load_default_library
from gauntlet.mesh.brace_detect import auto_detect_braces
from gauntlet.mesh.segment import load_bot
from gauntlet.report.export import export_report
from gauntlet.report.verdict import summarize_result
from gauntlet.sim.battery import (
    BatteryEvent,
    StressBattery,
    Strike,
    class_strike_energy,
    iter_battery,
    run_battery,
)
from gauntlet.sim.engine import SimEngine
from gauntlet.sim.recorder import SimTrace
from gauntlet.sim.strike import FREEPLAY_STRIKE_WINDOW
from gauntlet.ui.charts import LiveCharts, MetricStreamer
from gauntlet.ui.freeplay_view import FreeplayViewport
from gauntlet.ui.pacing import pace_schedule
from gauntlet.ui.panels import (
    FreeplayPanel,
    ModelSetupPanel,
    PartsPanel,
    ResultsPanel,
    RunControlsPanel,
)
from gauntlet.ui.viewport import BotOnlyView, BotViewport
from gauntlet.validation import validate_run_params

logger = get_logger(__name__)



class StreamWorker(QtCore.QObject):
    finished = QtCore.Signal(object, object)
    failed = QtCore.Signal(str)
    chunk = QtCore.Signal(object)
    metrics = QtCore.Signal(object)
    progressed = QtCore.Signal(int, int)

    def __init__(self, bot, arena, weight_class, library,
                 n_trials=1, fps=60, speed=1.0,
                 velocity_range=None, drop_angle_range=None, seed=0):
        super().__init__()
        self.bot, self.arena = bot, arena
        self.weight_class, self.library = weight_class, library
        self.n_trials = n_trials
        self.fps = fps
        self._speed = max(0.05, float(speed))
        self.velocity_range = velocity_range
        self.drop_angle_range = drop_angle_range
        self.seed = int(seed)
        self._cancel = threading.Event()

    @QtCore.Slot(float)
    def set_speed(self, value: float) -> None:
        self._speed = max(0.05, float(value))

    @QtCore.Slot()
    def cancel(self) -> None:
        self._cancel.set()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            engine = SimEngine(self.arena, self.bot)
            bkw = {"n_trials": self.n_trials, "seed": self.seed}
            if self.velocity_range is not None:
                bkw["velocity_range"] = self.velocity_range
            if self.drop_angle_range is not None:
                bkw["drop_tilt_range_deg"] = self.drop_angle_range
            battery = StressBattery(self.arena, self.weight_class, **bkw)
            acc = DamageAccumulator(self.bot, self.arena, self.library)
            ms = MetricStreamer(self.bot)
            dt = engine.timestep
            fper = 1.0 / self.fps
            every = max(1, self.fps // 30)  # ui cant keep up with 60 signals a sec
            trace = SimTrace(dt=dt, n_parts=len(self.bot.parts))

            g = iter_battery(engine, battery, fps=self.fps)
            next_wall = time.perf_counter()
            n_recieved = 0
            while True:
                if self._cancel.is_set():
                    try:
                        stp = g.throw(GeneratorExit)  # get the partial trace back out
                    except StopIteration as stop:
                        stp = stop.value
                    except GeneratorExit:
                        stp = None
                    if stp is not None:
                        trace = stp
                    break
                try:
                    chnk = next(g)
                except StopIteration as stop:
                    if stop.value is not None:
                        trace = stop.value
                    break

                acc.ingest(chnk.new_contacts, dt)
                smp = ms.update(chnk, acc)
                if n_recieved % every == 0 or chnk.sim_done:
                    self.chunk.emit(chnk)
                    self.metrics.emit(smp)
                    self.progressed.emit(chnk.event_index, chnk.n_events)
                    ms.flush()
                n_recieved += 1

                slp, next_wall = pace_schedule(
                    next_wall, fper, self._speed, time.perf_counter())
                while slp > 0.0 and not self._cancel.is_set():  # sleep in small bits so stop still works
                    s = min(slp, 0.05)  # s = slp
                    QtCore.QThread.msleep(int(s * 1000))
                    slp -= s

            result = apply_brace_sharing(acc.finalize(), self.bot)
            self.finished.emit(trace, result)
        except Exception as exc:
            logger.exception("stream worker failed")
            self.failed.emit(f"{type(exc).__name__}: {exc}")



class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Combat Robot Stress-Test Gauntlet")
        self.resize(1280, 820)

        self.library = load_default_library()
        self.bot = None
        self._loaded_path = None
        self.arena = None
        self.trace = None
        self.result = None
        self._thread = None
        self._worker = None
        self._render_busy = False
        self._pending = None

        self.viewport = BotViewport(self)
        self.model_panel = ModelSetupPanel()
        self.run_panel = RunControlsPanel()
        self.parts_panel = PartsPanel(self.library)
        self.results_panel = ResultsPanel()
        self.graphs = LiveCharts()
        self.bot_view = BotOnlyView(self)
        self.setup_preview = BotOnlyView(self)
        self.freeplay_view = FreeplayViewport(self)
        self.freeplay_panel = FreeplayPanel()

        self._bot_consumers = [self.viewport, self.bot_view, self.setup_preview,
                               self.parts_panel, self.freeplay_view]



        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_setup_tab(), "Setup")

        self.tabs.addTab(self._build_simulate_tab(), "Simulate")
        self.tabs.addTab(self._build_freeplay_tab(), "Freeplay")
        self.setCentralWidget(self.tabs)
        self.statusBar().showMessage("Load a model to begin.")


        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(16)  #~60fps playback
        self._timer.timeout.connect(self._advance_frame)


        self._fp_timer = QtCore.QTimer(self)
        self._fp_timer.setInterval(16)
        self._fp_timer.timeout.connect(self._fp_advance)
        self._fp_frame = 0


        self.model_panel.load_requested.connect(self.load_stl)
        self.model_panel.units_changed.connect(self._on_units_changed)

        self.model_panel.class_changed.connect(self.run_panel.apply_class_speed_defaults)
        self.model_panel.cage_check.toggled.connect(self._on_cage_toggled)
        self.run_panel.run_requested.connect(self.run_simulation)
        self.run_panel.stop_requested.connect(self._on_stop_requested)

        self.run_panel.speed_changed.connect(self._on_speed_changed)
        self.run_panel.apply_class_speed_defaults(self.model_panel.current_class_key())
        self.parts_panel.changed.connect(self._update_weight_check)
        self.parts_panel.changed.connect(self.viewport.refresh_materials)
        self.parts_panel.changed.connect(self.bot_view.refresh_materials)
        self.parts_panel.changed.connect(self.setup_preview.refresh_materials)
        self.parts_panel.changed.connect(self.freeplay_view.refresh_materials)
        self.parts_panel.selection_changed.connect(self.viewport.set_selection)
        self.viewport.part_clicked.connect(self._on_part_picked)
        self.results_panel.mode_changed.connect(self._on_mode)

        self.results_panel.frame_changed.connect(self.viewport.show_frame)
        self.results_panel.play_toggled.connect(self._on_play)
        self.results_panel.export_requested.connect(self.export)

        self.freeplay_panel.arm_toggled.connect(self.freeplay_view.arm_draw)
        self.freeplay_panel.energy_changed.connect(self.freeplay_view.set_energy)
        self.freeplay_panel.strike_edited.connect(self.freeplay_view.update_strike)
        self.freeplay_panel.strike_removed.connect(self.freeplay_view.remove_strike)
        self.freeplay_panel.clear_requested.connect(self.freeplay_view.clear_arrows)
        self.freeplay_panel.run_requested.connect(self.run_freeplay)
        self.freeplay_panel.mode_changed.connect(self.freeplay_view.show_heatmap)
        self.freeplay_view.strike_added.connect(self.freeplay_panel.add_strike_row)
        self.freeplay_view.set_energy(self.freeplay_panel.current_energy())


    def _build_setup_tab(self) -> QtWidgets.QWidget:
        side = QtWidgets.QWidget()
        side_lay = QtWidgets.QVBoxLayout(side)
        side_lay.addWidget(self.model_panel)
        side_lay.addWidget(self.parts_panel, 1)
        side.setMaximumWidth(460)

        splt = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splt.addWidget(self.setup_preview)
        splt.addWidget(side)
        splt.setStretchFactor(0, 3)
        splt.setStretchFactor(1, 0)
        return splt

    def _build_simulate_tab(self) -> QtWidgets.QWidget:
        left = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        left.addWidget(self.viewport)
        left.addWidget(self.graphs)
        left.setStretchFactor(0, 3)
        left.setStretchFactor(1, 1)



        side = QtWidgets.QWidget()
        side_lay = QtWidgets.QVBoxLayout(side)
        side_lay.addWidget(self.run_panel)
        side_lay.addWidget(self.results_panel, 1)
        side.setMaximumWidth(460)

        splt = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splt.addWidget(left)
        splt.addWidget(self.bot_view)
        splt.addWidget(side)
        splt.setStretchFactor(0, 3)
        splt.setStretchFactor(1, 2)
        splt.setStretchFactor(2, 0)
        return splt

    def _build_freeplay_tab(self) -> QtWidgets.QWidget:
        side = QtWidgets.QWidget()
        side_lay = QtWidgets.QVBoxLayout(side)
        side_lay.addWidget(self.freeplay_panel, 1)
        side.setMaximumWidth(460)

        splt = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splt.addWidget(self.freeplay_view)
        splt.addWidget(side)
        splt.setStretchFactor(0, 3)
        splt.setStretchFactor(1, 0)
        return splt

    @QtCore.Slot(str, float)
    def load_stl(self, path: str, scale_to_m: float) -> None:
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        self._begin_load_progress()
        try:
            bot = load_bot(path, scale_to_m=scale_to_m,
                           max_parts=self.model_panel.current_max_parts())
            self._loaded_path = path
            self._install_bot(bot, path)
        except Exception as exc:
            self._fail_load(path, exc)
        finally:
            self._end_load_progress()
            QtWidgets.QApplication.restoreOverrideCursor()

    def _begin_load_progress(self) -> None:
        pb = self.model_panel.progress
        pb.setRange(0, 0)
        pb.show()
        QtWidgets.QApplication.processEvents()

    def _on_load_progress(self, i: int, n: int) -> None:
        pb = self.model_panel.progress
        pb.setRange(0, max(1, n))
        pb.setValue(min(i, n))
        QtWidgets.QApplication.processEvents()

    def _end_load_progress(self) -> None:
        pb = self.model_panel.progress
        pb.hide()
        pb.setRange(0, 1)
        pb.setValue(0)

    @QtCore.Slot()
    def _on_units_changed(self) -> None:
        from gauntlet.mesh.segment import sample_bot_path
        if not self._loaded_path or self._loaded_path == sample_bot_path():
            return
        self.load_stl(self._loaded_path, self.model_panel.current_scale_to_m())

    def _install_bot(self, bot, path: str) -> None:
        self.bot = bot
        self.result = self.trace = None
        self.results_panel.set_enabled(False)
        self.results_panel.solid_btn.setChecked(True)

        wclass = NHRL_CLASSES[self.model_panel.current_class_key()]
        self.arena = build_arena(wclass)
        self.viewport.clear()  # wipe old bot + cage actors
        for c in self._bot_consumers:
            c.set_bot(self.bot)
        auto_detect_braces(self.bot, progress=self._on_load_progress)  # auto_detect_braces(self.bot)
        self.parts_panel.refresh_braces()
        if self.model_panel.cage_check.isChecked():
            self.viewport.show_arena(self.arena)
        else:
            self.viewport.hide_arena()
        self._update_weight_check()
        self.run_panel.run_btn.setEnabled(True)

        self.freeplay_view.show_arena(self.arena)
        self.freeplay_panel.clear_rows()
        self.freeplay_panel.set_strike_scale(self.bot.total_mass())
        self.freeplay_panel.set_suggested_energy(class_strike_energy(wclass))
        nparts = len(self.bot.parts)
        nfrag = getattr(self.bot, "source_fragments", nparts)
        if nfrag > nparts:
            msg = (f"Loaded {os.path.basename(path)} — simplified "
                   f"{nfrag} → {nparts} parts.")
        else:
            msg = f"Loaded {os.path.basename(path)} — {nparts} parts."
        self.statusBar().showMessage(msg)

    def _fail_load(self, path: str, exc: Exception) -> None:
        import traceback
        self.bot = self.arena = self.result = self.trace = None
        self.run_panel.run_btn.setEnabled(False)
        self.results_panel.set_enabled(False)
        self.statusBar().showMessage("Load failed.")
        mb = QtWidgets.QMessageBox(self)
        mb.setIcon(QtWidgets.QMessageBox.Icon.Critical)
        mb.setWindowTitle("Load failed")
        mb.setText(f"Could not load {os.path.basename(path)}.\n\n"
                    f"{type(exc).__name__}: {exc}")
        mb.setDetailedText(traceback.format_exc())
        mb.exec()

    def _update_weight_check(self) -> None:
        if self.bot is None:
            return
        wc = NHRL_CLASSES[self.model_panel.current_class_key()]
        check = validate_weight_class(self.bot.total_mass(), wc)
        self.parts_panel.update_weight_check(check.message, check.ok)

    @QtCore.Slot(int, bool)
    def _on_part_picked(self, idx: int, additive: bool) -> None:
        cur_sel = set(self.parts_panel.selected_indices())
        if additive:
            cur_sel ^= {idx}  # ctrl click toggles
        else:
            cur_sel = {idx}
        sel = sorted(cur_sel)
        self.parts_panel.select_parts(sel)
        self.viewport.set_selection(sel)
        if not additive and len(sel) == 1:
            self.parts_panel.focus_material_editor(sel[0])

    @QtCore.Slot(bool)
    def _on_cage_toggled(self, on: bool) -> None:
        if self.bot is None or self.arena is None:
            return
        if on:
            self.viewport.show_arena(self.arena)
        else:
            self.viewport.hide_arena()

    @QtCore.Slot()
    def run_simulation(self) -> None:
        if self.bot is None:
            return
        if self._thread is not None and self._thread.isRunning():
            return
        wc = NHRL_CLASSES[self.model_panel.current_class_key()]
        ntr = self.run_panel.current_trials()
        speed = self.run_panel.current_speed()
        vrange = self.run_panel.current_velocity_range()
        drange = self.run_panel.current_drop_angle_range()
        seed = self.run_panel.current_seed()
        try:
            ntr, fps = validate_run_params(ntr, 60)  # fps fixed at 60 for now
        except ValidationError as exc:
            logger.warning("invalid run settings: %s", exc)
            QtWidgets.QMessageBox.critical(self, "Invalid run settings", str(exc))
            self.statusBar().showMessage("Invalid run settings.")
            return
        self.arena = build_arena(wc)
        self.viewport.show_arena(self.arena)
        self.viewport.begin_live()
        self.bot_view.begin_live()
        self.graphs.reset()
        self.results_panel.set_enabled(False)
        self.results_panel.solid_btn.setChecked(True)
        self._set_running(True)
        self.run_panel.progress.setRange(0, 1)
        self.run_panel.progress.setValue(0)
        self._render_busy = False
        self._pending = None
        self.statusBar().showMessage(
            f"Running stress battery ({ntr} trial(s)) — live…")

        self._thread = QtCore.QThread(self)
        self._worker = StreamWorker(self.bot, self.arena, wc, self.library,
                                    ntr, fps=fps, speed=speed,
                                    velocity_range=vrange,
                                    drop_angle_range=drange, seed=seed)

        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.chunk.connect(self._on_chunk)
        self._worker.metrics.connect(self._on_metrics)
        self._worker.progressed.connect(self._on_progress)
        self._worker.finished.connect(self._on_sim_done)

        self._worker.failed.connect(self._on_sim_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._on_thread_finished)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()


    def _set_running(self, running: bool) -> None:
        self.run_panel.show_running(running)
        self.model_panel.set_locked(running)


    @QtCore.Slot()
    def _on_stop_requested(self) -> None:
        if self._worker is not None:
            self._worker.cancel()

    @QtCore.Slot(float)
    def _on_speed_changed(self, value: float) -> None:
        if self._worker is not None:
            self._worker.set_speed(value)


    @QtCore.Slot(object)
    def _on_chunk(self, chunk) -> None:
        if self._render_busy:  # vtk still drawing the last one, just keep the newest
            self._pending = chunk
            return
        self._render_busy = True
        try:
            frm = chunk.frame
            self.viewport.show_live_pose(frm.pos, frm.quat, frm.event)
        finally:
            self._render_busy = False
        if self._pending is not None:
            nxt, self._pending = self._pending, None
            QtCore.QTimer.singleShot(0, lambda c=nxt: self._on_chunk(c))  # c=nxt so the lambda doesnt grab the wrong one

    @QtCore.Slot(object)
    def _on_metrics(self, sample) -> None:
        self.graphs.append(sample)

    @QtCore.Slot(int, int)
    def _on_progress(self, event_index: int, n_events: int) -> None:
        self.run_panel.progress.setRange(0, max(1, n_events))
        self.run_panel.progress.setValue(min(event_index + 1, n_events))

    @QtCore.Slot()
    def _on_thread_finished(self) -> None:
        self._thread = None
        self._worker = None

    @QtCore.Slot(object, object)
    def _on_sim_done(self, trace, result) -> None:
        if trace.total_contacts() == 0 and not trace.frames:  # stopped before anything happened
            self._set_running(False)
            self.statusBar().showMessage("Cancelled — no data collected.")
            return
        self.trace, self.result = trace, result

        self.viewport.set_trace(trace)
        self.viewport.set_result(result)
        self.results_panel.configure_slider(self.viewport.n_frames)
        self.results_panel.set_enabled(True)
        self._set_running(False)
        self._write_summary()
        self.statusBar().showMessage(
            f"Done: {trace.total_contacts()} contacts, {self.viewport.n_frames} frames.")

        self.bot_view.show_final(result, "failure")
        if self.results_panel.failure_btn.isChecked():
            self._on_mode("failure")
        else:
            self.results_panel.failure_btn.setChecked(True)

    @QtCore.Slot(str)
    def _on_sim_failed(self, message: str) -> None:
        self._set_running(False)
        QtWidgets.QMessageBox.critical(self, "Simulation failed", message)
        self.statusBar().showMessage("Simulation failed.")

    def _write_summary(self) -> None:
        if self.result is None:
            return
        out = summarize_result(self.bot, self.result)
        self.results_panel.summary.setPlainText("\n".join(out))


    @QtCore.Slot(str)
    def _on_mode(self, mode: str) -> None:
        self.viewport.show_heatmap(mode)
        self.bot_view.set_mode(mode)

    @QtCore.Slot(bool)
    def _on_play(self, playing: bool) -> None:
        if playing and self.viewport.n_frames:
            self.results_panel.solid_btn.setChecked(True)
            if self.results_panel.slider.value() >= self.viewport.n_frames - 1:
                self.results_panel.slider.setValue(0)
            self._timer.start()
        else:
            self._timer.stop()

    def _advance_frame(self) -> None:
        cur = self.results_panel.slider.value()
        if cur >= self.viewport.n_frames - 1:
            self._timer.stop()
            self.results_panel.play_btn.setChecked(False)
            return
        self.results_panel.slider.setValue(cur + 1)

    @QtCore.Slot()
    def run_freeplay(self) -> None:
        if self.bot is None or not self.freeplay_view.strikes:
            return
        wc = NHRL_CLASSES[self.model_panel.current_class_key()]
        if self.arena is None:
            self.arena = build_arena(wc)
        rest = self.freeplay_view.rest_translation()
        zmin = float(self.bot.original.bounds[0][2])
        p0 = np.array([0.0, 0.0, -zmin + 1e-3])  # rest on the floor
        stks = [
            Strike(t_start=0.10, t_end=0.10 + FREEPLAY_STRIKE_WINDOW,
                   direction=np.asarray(s.direction, dtype=float),
                   energy_j=s.energy_j,
                   local_point=np.asarray(s.world_point, dtype=float) - rest)
            for s in self.freeplay_view.strikes
        ]
        ev = BatteryEvent(name="freeplay", duration=2.0, init_pos=p0,
                             init_quat=np.array([1.0, 0, 0, 0]), strikes=stks)
        batt = StressBattery(self.arena, wc, n_trials=1)
        batt.events = [ev]  # reuse the battery runner w just one event

        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)

        try:
            engine = SimEngine(self.arena, self.bot)
            trace = run_battery(engine, batt, fps=60)  # trace = run_battery(engine, batt)
            acc = DamageAccumulator(self.bot, self.arena, self.library)
            acc.ingest(trace.contacts, engine.timestep)
            result = apply_brace_sharing(acc.finalize(), self.bot)
        except Exception as exc:
            logger.exception("freeplay run failed")
            QtWidgets.QMessageBox.critical(
                self, "Freeplay failed", f"{type(exc).__name__}: {exc}")
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

        self.freeplay_view.set_trace(trace)
        self.freeplay_view.set_result(result)
        self.freeplay_panel.set_summary("\n".join(summarize_result(self.bot, result)))
        self.statusBar().showMessage(
            f"Freeplay: fired {len(stks)} strike(s), {trace.total_contacts()} contacts.")
        self._fp_play_bounce()

    def _fp_play_bounce(self) -> None:
        self._fp_frame = 0
        if self.freeplay_view.n_frames <= 1:
            self._fp_show_result()
            return
        self.freeplay_view.begin_live()
        self.freeplay_view.set_arrows_visible(False)
        self._fp_timer.start()


    def _fp_advance(self) -> None:
        if self._fp_frame >= self.freeplay_view.n_frames - 1:
            self._fp_timer.stop()
            self._fp_show_result()
            return
        self.freeplay_view.show_frame(self._fp_frame)
        self._fp_frame += 1


    def _fp_show_result(self) -> None:
        if self.freeplay_panel.failure_btn.isChecked():
            self.freeplay_view.show_heatmap("failure")
        else:
            self.freeplay_panel.failure_btn.setChecked(True)
        self.freeplay_view.set_arrows_visible(True)

    @QtCore.Slot()
    def export(self) -> None:
        if self.result is None:
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose output folder")
        if not folder:
            return
        wc = NHRL_CLASSES[self.model_panel.current_class_key()]
        try:
            outs = export_report(self.bot, self.result, wc, folder, trace=self.trace)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Export failed", str(exc))
            return
        QtWidgets.QMessageBox.information(
            self, "Report exported", f"Wrote:\n{outs['report']}")


    def closeEvent(self, event) -> None:
        self._timer.stop()
        self._fp_timer.stop()
        self.bot_view._spin.stop()  #turntable timer keeps going otherwise
        wk, th = self._worker, self._thread
        if wk is not None:
            for sig, slot in (
                (wk.chunk, self._on_chunk),
                (wk.metrics, self._on_metrics),
                (wk.progressed, self._on_progress),
                (wk.finished, self._on_sim_done),
                (wk.failed, self._on_sim_failed),
            ):
                try:
                    sig.disconnect(slot)  # or late signals hit a dead window
                except (RuntimeError, TypeError):
                    pass
            wk.cancel()
        if th is not None and th.isRunning():
            th.quit()
            th.wait(3000)  # dont hang forever on close
        super().closeEvent(event)
