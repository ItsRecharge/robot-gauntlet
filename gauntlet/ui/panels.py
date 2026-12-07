from __future__ import annotations

import random
from contextlib import contextmanager

from PySide6 import QtCore, QtGui, QtWidgets

from gauntlet import viz
from gauntlet.materials.assign import NHRL_CLASSES
from gauntlet.materials.library import MaterialLibrary
from gauntlet.mesh.segment import DEFAULT_MAX_PARTS, BotModel
from gauntlet.sim.battery import (
    DEFAULT_DROP_TILT_RANGE_DEG,
    DEFAULT_VELOCITY_CEILING,
    class_speed,
)
from gauntlet.sim.strike import energy_from_force, force_from_energy


@contextmanager
def _blocked(*widgets):
    for w in widgets:
        w.blockSignals(True)
    try:
        yield
    finally:
        for w in widgets:
            w.blockSignals(False)



class PartsPanel(QtWidgets.QGroupBox):
    changed = QtCore.Signal()
    selection_changed = QtCore.Signal(list)


    def __init__(self, library: MaterialLibrary, parent=None):
        super().__init__("Parts & Materials", parent)
        self.library = library
        self.bot: BotModel | None = None
        self._syncing = False


        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Part", "Material", "Brace", "Mass (kg)"])
        self.table.horizontalHeader().setSectionResizeMode(
            1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)



        self.hint = QtWidgets.QLabel(
            "Tip: click a part in the 3D view to open its material dropdown, or "
            "Ctrl/Shift-click to multi-select then “Assign to selected”. "
            "Type in a dropdown to search materials.")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#57606a")

        self.bulk_combo = self._make_material_combo()
        self.assign_sel_btn = QtWidgets.QPushButton("Assign to selected")
        self.assign_all_btn = QtWidgets.QPushButton("Assign to all")
        self.assign_sel_btn.clicked.connect(self._assign_to_selected)
        self.assign_all_btn.clicked.connect(self._assign_to_all)
        bulk_row = QtWidgets.QHBoxLayout()
        bulk_row.addWidget(self.bulk_combo, 1)
        bulk_row.addWidget(self.assign_sel_btn)
        bulk_row.addWidget(self.assign_all_btn)

        self.recalc_btn = QtWidgets.QPushButton("Recalculate weight")
        self.recalc_btn.clicked.connect(self._recalculate)

        self.total_label = QtWidgets.QLabel("Total mass: —")
        self.class_label = QtWidgets.QLabel("")
        self.class_label.setWordWrap(True)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.hint)
        lay.addWidget(self.table)

        lay.addLayout(bulk_row)
        lay.addWidget(self.recalc_btn)
        lay.addWidget(self.total_label)
        lay.addWidget(self.class_label)

    def set_bot(self, bot: BotModel) -> None:
        self.bot = bot

        self.blockSignals(True)
        try:
            self.table.clearSelection()
            self.table.setRowCount(len(bot.parts))
            for p in bot.parts:
                nm_item = QtWidgets.QTableWidgetItem(p.name)
                nm_item.setToolTip(f"Part {p.index}: {p.name}")
                self.table.setItem(p.index, 0, nm_item)


                cb = self._make_material_combo()
                cb.currentTextChanged.connect(
                    lambda name, idx=p.index: self._on_material(idx, name))  # idx=p.index or every row edits the last part
                self.table.setCellWidget(p.index, 1, cb)

                chk = QtWidgets.QCheckBox()
                chk.setChecked(bool(p.is_brace))
                chk.setToolTip(
                    "Structural brace: bridges and stiffens other parts. "
                    "Auto-detected on import; tick/untick to override.")
                chk.stateChanged.connect(
                    lambda state, idx=p.index: self._on_brace(idx, state))
                hold = QtWidgets.QWidget()  # wrapper just to center the checkbox
                hl = QtWidgets.QHBoxLayout(hold)
                hl.addWidget(chk)
                hl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                hl.setContentsMargins(0, 0, 0, 0)
                self.table.setCellWidget(p.index, 2, hold)

                self.table.setItem(p.index, 3, QtWidgets.QTableWidgetItem("—"))
                self._on_material(p.index, cb.currentText())  # apply the default (first) material right away
        finally:
            self.blockSignals(False)
        self.changed.emit()

    def _make_material_combo(self) -> QtWidgets.QComboBox:
        cb = QtWidgets.QComboBox()
        cb.addItems(self.library.names())
        for i, name in enumerate(self.library.names()):
            mtl = self.library.get(name)
            tip = "\n".join(t for t in (mtl.note, mtl.source) if t)
            if tip:
                cb.setItemData(i, tip, QtCore.Qt.ItemDataRole.ToolTipRole)
        cb.setEditable(True)
        cb.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
        comp = cb.completer()
        comp.setCompletionMode(
            QtWidgets.QCompleter.CompletionMode.PopupCompletion)
        comp.setFilterMode(QtCore.Qt.MatchFlag.MatchContains)  # type ti -> titanium, not just prefix
        comp.setCaseSensitivity(QtCore.Qt.CaseSensitivity.CaseInsensitive)
        return cb


    def focus_material_editor(self, idx: int) -> None:
        it = self.table.item(idx, 0)
        if it is not None:
            self.table.scrollToItem(it)
        cb = self.table.cellWidget(idx, 1)
        if cb is not None:
            cb.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
            cb.showPopup()  # open it so u can pick right away

    def _recalculate(self) -> None:
        self._refresh_masses()
        self.changed.emit()

    def _on_material(self, idx: int, name: str) -> None:
        if self.bot is None or name not in self.library:
            return
        self.bot.assign_material(idx, self.library.get(name))
        self._apply_swatch(idx)
        self._refresh_masses()
        self.changed.emit()

    def _on_brace(self, idx: int, state) -> None:
        if self.bot is None:
            return
        self.bot.set_brace(idx, bool(state))
        self.changed.emit()

    def refresh_braces(self) -> None:
        if self.bot is None:
            return
        for p in self.bot.parts:
            hold = self.table.cellWidget(p.index, 2)
            chk = hold.findChild(QtWidgets.QCheckBox) if hold else None
            if chk is None:
                continue
            chk.blockSignals(True)
            chk.setChecked(bool(p.is_brace))
            chk.blockSignals(False)


    def _refresh_masses(self) -> None:
        if self.bot is None:
            return
        for p in self.bot.parts:
            it = self.table.item(p.index, 3)
            if it:
                it.setText(f"{p.mass_kg:.3f}")
        self.total_label.setText(f"Total mass: {self.bot.total_mass():.3f} kg")


    def update_weight_check(self, message: str, ok: bool) -> None:
        color = "#1a7f37" if ok else "#cf222e"
        self.class_label.setText(f"<span style='color:{color}'>{message}</span>")

    def _apply_swatch(self, idx: int) -> None:
        it = self.table.item(idx, 0)
        if it is None or self.bot is None:
            return
        mtl = self.bot.parts[idx].material
        if mtl is None:
            return
        r, g, b = viz.material_color(mtl.name)
        it.setBackground(QtGui.QColor(int(r * 255), int(g * 255), int(b * 255)))

    def _assign_to_selected(self) -> None:
        self._assign_material_to(self.selected_indices(), self.bulk_combo.currentText())


    def _assign_to_all(self) -> None:
        if self.bot is not None:
            self._assign_material_to([p.index for p in self.bot.parts],
                                     self.bulk_combo.currentText())

    def _assign_material_to(self, indices, name: str) -> None:
        if self.bot is None or not indices or name not in self.library:
            return
        mtl = self.library.get(name)
        for idx in indices:
            cb = self.table.cellWidget(idx, 1)
            if cb is not None:
                cb.blockSignals(True)  # dont fire _on_material for every row
                cb.setCurrentText(name)
                cb.blockSignals(False)
            self.bot.assign_material(idx, mtl)
            self._apply_swatch(idx)
        self._refresh_masses()
        self.changed.emit()


    def selected_indices(self) -> list[int]:
        return sorted({ix.row() for ix in self.table.selectionModel().selectedRows()})


    def _on_selection_changed(self) -> None:
        if not self._syncing:
            self.selection_changed.emit(self.selected_indices())


    def select_parts(self, indices) -> None:
        selm = self.table.selectionModel()
        mdl = self.table.model()
        self._syncing = True  # stop the table -> viewport -> table loop
        try:
            selm.clearSelection()
            if indices:
                isel = QtCore.QItemSelection()
                last = self.table.columnCount() - 1
                for idx in indices:
                    isel.select(mdl.index(idx, 0), mdl.index(idx, last))
                selm.select(isel, QtCore.QItemSelectionModel.SelectionFlag.Select)
                self.table.scrollToItem(self.table.item(indices[0], 0))
        finally:
            self._syncing = False



class ModelSetupPanel(QtWidgets.QGroupBox):
    load_requested = QtCore.Signal(str, float)
    units_changed = QtCore.Signal()
    class_changed = QtCore.Signal(str)

    UNIT_SCALES_M = {
        "millimetres": 1e-3,
        "centimetres": 1e-2,
        "metres": 1.0,
        "inches": 0.0254,
        "feet": 0.3048,
    }

    def __init__(self, parent=None):
        super().__init__("Model", parent)

        self.class_combo = QtWidgets.QComboBox()
        for key, wc in NHRL_CLASSES.items():
            self.class_combo.addItem(wc.name, key)
        self.class_combo.currentIndexChanged.connect(self._emit_class_changed)

        self.unit_combo = QtWidgets.QComboBox()
        self.unit_combo.addItems(list(self.UNIT_SCALES_M))
        self.unit_combo.currentIndexChanged.connect(self.units_changed.emit)

        self.load_btn = QtWidgets.QPushButton("Load model…")
        self.sample_btn = QtWidgets.QPushButton("Load sample bot")
        self.sample_btn.setToolTip(
            "Load the bundled demo bot to try the full pipeline immediately.")

        self.maxparts_spin = QtWidgets.QSpinBox()
        self.maxparts_spin.setRange(8, 512)  # was 256, not enough for big stls
        self.maxparts_spin.setValue(DEFAULT_MAX_PARTS)
        self.maxparts_spin.setToolTip(
            "Maximum number of parts a model is split into. A messy mesh that fragments "
            "past this is simplified (smallest fragments merged) so it still loads.")

        self.cage_check = QtWidgets.QCheckBox("Show arena cage during setup")
        self.cage_check.setToolTip(
            "Off by default so parts are easy to see and click; the cage always "
            "appears when you run the battery.")
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.hide()

        frm = QtWidgets.QFormLayout(self)
        frm.addRow("Weight class:", self.class_combo)

        frm.addRow("Model units:", self.unit_combo)
        frm.addRow(self.load_btn)
        frm.addRow(self.sample_btn)
        frm.addRow("Max parts:", self.maxparts_spin)
        frm.addRow(self.cage_check)
        frm.addRow(self.progress)

        self.load_btn.clicked.connect(self._choose_file)
        self.sample_btn.clicked.connect(self._load_sample)


    def _emit_class_changed(self, *_) -> None:
        key = self.class_combo.currentData()
        if key is not None:
            self.class_changed.emit(key)

    def _scale_to_m(self) -> float:
        return self.UNIT_SCALES_M[self.unit_combo.currentText()]

    def current_scale_to_m(self) -> float:
        return self._scale_to_m()

    def current_class_key(self) -> str:
        return self.class_combo.currentData()


    def current_max_parts(self) -> int:
        return int(self.maxparts_spin.value())

    def _choose_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open model", "",
            "Models (*.stl *.3mf *.gltf *.glb *.obj);;"
            "STL (*.stl);;3MF (*.3mf);;glTF (*.gltf *.glb);;OBJ (*.obj);;"
            "All files (*)")

        if path:
            self.load_requested.emit(path, self._scale_to_m())


    def _load_sample(self) -> None:
        from gauntlet.mesh.segment import SAMPLE_SCALE_TO_M, sample_bot_path
        self.load_requested.emit(sample_bot_path(), SAMPLE_SCALE_TO_M)

    def set_locked(self, locked: bool) -> None:
        for w in (self.load_btn, self.sample_btn, self.class_combo,
                  self.unit_combo, self.maxparts_spin):
            w.setEnabled(not locked)


class RunControlsPanel(QtWidgets.QGroupBox):
    run_requested = QtCore.Signal()
    stop_requested = QtCore.Signal()
    speed_changed = QtCore.Signal(float)

    def __init__(self, parent=None):
        super().__init__("Stress battery", parent)
        self.trials_spin = QtWidgets.QSpinBox()
        self.trials_spin.setRange(1, 50)
        self.trials_spin.setValue(1)
        self.trials_spin.setToolTip(
            "More trials test more impact angles and orientations (a systematic "
            "sweep plus seeded random extras). Damage accumulates across every "
            "trial into one worst-case map. Higher = more thorough but slower.")

        self.vel_min_spin = QtWidgets.QDoubleSpinBox()
        self.vel_min_spin.setRange(0.5, 40.0)
        self.vel_min_spin.setSingleStep(0.5)
        self.vel_min_spin.setSuffix(" m/s")
        self.vel_min_spin.setToolTip(
            "Lowest impact speed a trial may use. Set equal to the max for a fixed speed.")
        self.vel_max_spin = QtWidgets.QDoubleSpinBox()
        self.vel_max_spin.setRange(0.5, 40.0)
        self.vel_max_spin.setSingleStep(0.5)
        self.vel_max_spin.setSuffix(" m/s")
        self.vel_max_spin.setToolTip(
            "Highest impact speed a trial may use (drag the slider to tune).")
        self.vel_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.vel_slider.setRange(1, 40)
        self.vel_slider.setToolTip("Manual impact-speed control — sets the maximum speed.")
        vel_row = QtWidgets.QHBoxLayout()
        vel_row.addWidget(self.vel_min_spin)
        vel_row.addWidget(QtWidgets.QLabel("to"))
        vel_row.addWidget(self.vel_max_spin)
        self.vel_min_spin.valueChanged.connect(self._on_vel_min_changed)
        self.vel_max_spin.valueChanged.connect(self._on_vel_max_changed)
        self.vel_slider.valueChanged.connect(self._on_vel_slider_changed)

        self.drop_min_spin = QtWidgets.QSpinBox()
        self.drop_min_spin.setRange(0, 90)
        self.drop_min_spin.setValue(int(DEFAULT_DROP_TILT_RANGE_DEG[0]))
        self.drop_min_spin.setSuffix(" °")
        self.drop_max_spin = QtWidgets.QSpinBox()
        self.drop_max_spin.setRange(0, 90)
        self.drop_max_spin.setValue(int(DEFAULT_DROP_TILT_RANGE_DEG[1]))

        self.drop_max_spin.setSuffix(" °")
        for s in (self.drop_min_spin, self.drop_max_spin):
            s.setToolTip("Range of drop tilt angles tested (0° = flat, higher = on an edge).")
        drop_row = QtWidgets.QHBoxLayout()
        drop_row.addWidget(self.drop_min_spin)
        drop_row.addWidget(QtWidgets.QLabel("to"))
        drop_row.addWidget(self.drop_max_spin)

        self.seed_spin = QtWidgets.QSpinBox()
        self.seed_spin.setRange(0, 2_147_483_647)  # int32 max, spinbox limit
        self.seed_spin.setToolTip(
            "Random seed for the trial sweep. Same seed → identical battery; change it "
            "(or click New seed) to explore a different set of impacts.")
        self.new_seed_btn = QtWidgets.QPushButton("New seed")
        self.new_seed_btn.setToolTip("Roll a fresh random seed.")
        self.new_seed_btn.clicked.connect(self._roll_seed)
        seed_row = QtWidgets.QHBoxLayout()
        seed_row.addWidget(self.seed_spin, 1)
        seed_row.addWidget(self.new_seed_btn)


        self.speed_spin = QtWidgets.QDoubleSpinBox()
        self.speed_spin.setRange(0.25, 4.0)
        self.speed_spin.setSingleStep(0.25)
        self.speed_spin.setValue(1.0)
        self.speed_spin.setSuffix(" ×")
        self.speed_spin.setToolTip(
            "Live playback speed of the fly-around (1× = real time). Adjustable "
            "while the battery runs.")
        self.speed_spin.valueChanged.connect(self.speed_changed.emit)



        self.run_btn = QtWidgets.QPushButton("Run stress battery")
        self.run_btn.setEnabled(False)
        self.run_btn.setToolTip("Load a model first.")
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setToolTip("Cancel the running battery; partial results are kept.")
        self.stop_btn.hide()

        self.stop_btn.clicked.connect(self.stop_requested.emit)
        run_row = QtWidgets.QHBoxLayout()
        run_row.addWidget(self.run_btn, 1)
        run_row.addWidget(self.stop_btn)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.hide()

        frm = QtWidgets.QFormLayout(self)
        frm.addRow("Trials:", self.trials_spin)
        frm.addRow("Impact speed:", vel_row)
        frm.addRow("", self.vel_slider)
        frm.addRow("Drop angle:", drop_row)
        frm.addRow("Seed:", seed_row)
        frm.addRow("Playback speed:", self.speed_spin)
        frm.addRow(run_row)
        frm.addRow(self.progress)

        self.run_btn.clicked.connect(self.run_requested.emit)

    def apply_class_speed_defaults(self, key: str) -> None:
        if key is None or key not in NHRL_CLASSES:
            return
        base = class_speed(NHRL_CLASSES[key])
        lo = round(base, 1)
        hi = round(min(base * DEFAULT_VELOCITY_CEILING, self.vel_max_spin.maximum()), 1)  # hi = round(base * 2, 1)

        with _blocked(self.vel_min_spin, self.vel_max_spin, self.vel_slider):  # or they all fight each other
            self.vel_min_spin.setValue(lo)
            self.vel_max_spin.setValue(hi)
            self.vel_slider.setValue(int(round(hi)))

    def _on_vel_min_changed(self, value: float) -> None:
        if value > self.vel_max_spin.value():
            with _blocked(self.vel_max_spin, self.vel_slider):
                self.vel_max_spin.setValue(value)
                self.vel_slider.setValue(int(round(value)))


    def _on_vel_max_changed(self, value: float) -> None:
        with _blocked(self.vel_slider):
            self.vel_slider.setValue(int(round(value)))
        if value < self.vel_min_spin.value():
            with _blocked(self.vel_min_spin):
                self.vel_min_spin.setValue(value)


    def _on_vel_slider_changed(self, value: int) -> None:
        with _blocked(self.vel_max_spin):
            self.vel_max_spin.setValue(float(value))
        if float(value) < self.vel_min_spin.value():
            with _blocked(self.vel_min_spin):
                self.vel_min_spin.setValue(float(value))

    def _roll_seed(self) -> None:
        self.seed_spin.setValue(random.randrange(0, 2_147_483_647))

    def current_trials(self) -> int:
        return int(self.trials_spin.value())

    def current_speed(self) -> float:
        return float(self.speed_spin.value())


    def current_velocity_range(self) -> tuple[float, float]:
        lo, hi = float(self.vel_min_spin.value()), float(self.vel_max_spin.value())
        return (lo, hi) if lo <= hi else (hi, lo)

    def current_drop_angle_range(self) -> tuple[float, float]:
        lo, hi = float(self.drop_min_spin.value()), float(self.drop_max_spin.value())
        return (lo, hi) if lo <= hi else (hi, lo)

    def current_seed(self) -> int:
        return int(self.seed_spin.value())


    def show_running(self, running: bool) -> None:
        self.run_btn.setEnabled(not running)
        self.stop_btn.setVisible(running)
        self.trials_spin.setEnabled(not running)
        for w in (self.vel_min_spin, self.vel_max_spin, self.vel_slider,
                  self.drop_min_spin, self.drop_max_spin, self.seed_spin,
                  self.new_seed_btn):
            w.setEnabled(not running)
        self.progress.setVisible(running)


class ResultsPanel(QtWidgets.QGroupBox):
    mode_changed = QtCore.Signal(str)
    frame_changed = QtCore.Signal(int)

    play_toggled = QtCore.Signal(bool)
    export_requested = QtCore.Signal()


    def __init__(self, parent=None):
        super().__init__("Results", parent)
        self.solid_btn = QtWidgets.QRadioButton("Solid")
        self.energy_btn = QtWidgets.QRadioButton("Impact energy")
        self.failure_btn = QtWidgets.QRadioButton("Failure margin")
        self.solid_btn.setChecked(True)
        for b, mode in ((self.solid_btn, "solid"),
                        (self.energy_btn, "energy"),
                        (self.failure_btn, "failure")):
            b.toggled.connect(lambda on, m=mode: on and self.mode_changed.emit(m))

        self.play_btn = QtWidgets.QPushButton("Play replay")
        self.play_btn.setCheckable(True)
        self.play_btn.toggled.connect(self.play_toggled.emit)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self.frame_changed.emit)

        self.summary = QtWidgets.QTextEdit()
        self.summary.setReadOnly(True)
        self.export_btn = QtWidgets.QPushButton("Export report…")
        self.export_btn.clicked.connect(self.export_requested.emit)

        self.set_enabled(False)

        lay = QtWidgets.QVBoxLayout(self)
        modes = QtWidgets.QHBoxLayout()
        for b in (self.solid_btn, self.energy_btn, self.failure_btn):
            modes.addWidget(b)
        lay.addLayout(modes)
        lay.addWidget(self.play_btn)
        lay.addWidget(self.slider)
        lay.addWidget(self.summary)
        lay.addWidget(self.export_btn)


    def set_enabled(self, on: bool) -> None:
        for w in (self.energy_btn, self.failure_btn, self.play_btn,
                  self.slider, self.export_btn):
            w.setEnabled(on)


    def configure_slider(self, n_frames: int) -> None:
        self.slider.setRange(0, max(0, n_frames - 1))  # off by one before
        self.slider.setValue(0)


class FreeplayPanel(QtWidgets.QGroupBox):
    _ID = QtCore.Qt.ItemDataRole.UserRole
    _ENERGY = QtCore.Qt.ItemDataRole.UserRole + 1  #stash stuff on the list items
    _ELEV = QtCore.Qt.ItemDataRole.UserRole + 2

    arm_toggled = QtCore.Signal(bool)
    energy_changed = QtCore.Signal(float)
    strike_edited = QtCore.Signal(int, float, float)
    strike_removed = QtCore.Signal(int)
    clear_requested = QtCore.Signal()
    run_requested = QtCore.Signal()
    mode_changed = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__("Freeplay impacts", parent)
        self._mass = 1.0
        self._loading = False

        self.hint = QtWidgets.QLabel(
            "Click a point on the bot and drag to aim an incoming impact, then add a "
            "few and Run impacts. Select a strike to change its force or angle.")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#57606a")

        self.add_btn = QtWidgets.QPushButton("Add impact")
        self.add_btn.setCheckable(True)
        self.add_btn.setToolTip("Arm the draw tool, then click-drag on the bot.")
        self.add_btn.toggled.connect(self.arm_toggled.emit)

        self.force_spin = self._force_spin(
            "Peak contact force the next strike delivers.")

        self.force_spin.valueChanged.connect(self._on_default_force)



        self.list = QtWidgets.QListWidget()
        self.list.setToolTip("Placed impacts. Select one to edit it, Delete to remove.")
        self.list.currentItemChanged.connect(self._on_row_changed)


        self.delete_btn = QtWidgets.QPushButton("Delete selected")
        self.delete_btn.clicked.connect(self._delete_selected)
        self.clear_btn = QtWidgets.QPushButton("Clear all")
        self.clear_btn.clicked.connect(self._clear_all)
        btns = QtWidgets.QHBoxLayout()
        btns.addWidget(self.delete_btn)
        btns.addWidget(self.clear_btn)

        self.edit_force = self._force_spin("Force of the selected strike.")
        self.edit_angle = QtWidgets.QSpinBox()

        self.edit_angle.setRange(-90, 90)
        self.edit_angle.setSuffix(" °")
        self.edit_angle.setToolTip(
            "Angle of the selected strike below horizontal: 90 straight down, 0 level.")
        self.edit_force.valueChanged.connect(self._on_edit)
        self.edit_angle.valueChanged.connect(self._on_edit)
        ef = QtWidgets.QFormLayout()
        ef.addRow("Selected force:", self.edit_force)
        ef.addRow("Selected angle:", self.edit_angle)
        self.edit_box = QtWidgets.QGroupBox("Edit selected impact")
        self.edit_box.setLayout(ef)

        self.run_btn = QtWidgets.QPushButton("Run impacts")
        self.run_btn.setEnabled(False)
        self.run_btn.setToolTip("Add at least one impact first.")
        self.run_btn.clicked.connect(self.run_requested.emit)


        self.solid_btn = QtWidgets.QRadioButton("Solid")
        self.energy_btn = QtWidgets.QRadioButton("Impact energy")
        self.failure_btn = QtWidgets.QRadioButton("Failure margin")
        self.solid_btn.setChecked(True)
        for b, mode in ((self.solid_btn, "solid"),
                        (self.energy_btn, "energy"),
                        (self.failure_btn, "failure")):
            b.toggled.connect(lambda on, m=mode: on and self.mode_changed.emit(m))
        modes = QtWidgets.QHBoxLayout()
        for b in (self.solid_btn, self.energy_btn, self.failure_btn):
            modes.addWidget(b)

        self.summary = QtWidgets.QTextEdit()
        self.summary.setReadOnly(True)



        for btn in (self.add_btn, self.delete_btn, self.clear_btn, self.run_btn):
            btn.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            btn.setAutoDefault(False)  # enter key kept clicking add impact
            btn.setDefault(False)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.hint)
        frm = QtWidgets.QFormLayout()
        frm.addRow(self.add_btn)
        frm.addRow("New impact force:", self.force_spin)
        lay.addLayout(frm)
        lay.addWidget(self.list, 1)
        lay.addLayout(btns)
        lay.addWidget(self.edit_box)
        lay.addWidget(self.run_btn)
        lay.addLayout(modes)
        lay.addWidget(self.summary, 1)
        self._set_results_enabled(False)
        self._on_row_changed(None, None)


    @staticmethod
    def _force_spin(tooltip: str) -> QtWidgets.QDoubleSpinBox:
        sp = QtWidgets.QDoubleSpinBox()
        sp.setRange(10.0, 200000.0)  #50k max was too low
        sp.setSingleStep(100.0)
        sp.setValue(1000.0)
        sp.setSuffix(" N")
        sp.setToolTip(tooltip)
        return sp

    def set_strike_scale(self, mass_kg: float) -> None:
        self._mass = max(float(mass_kg), 1e-9)  # self._mass = float(mass_kg)

    def set_suggested_energy(self, energy_j: float) -> None:
        f = force_from_energy(energy_j, self._mass)
        with _blocked(self.force_spin):
            self.force_spin.setValue(self._clamp_force(f))
        self.energy_changed.emit(self.current_energy())

    def current_energy(self) -> float:
        return energy_from_force(self.force_spin.value(), self._mass)

    def add_strike_row(self, strike) -> None:
        f = force_from_energy(strike.energy_j, self._mass)
        it = QtWidgets.QListWidgetItem(
            self._row_text(strike.id, f, strike.elevation_deg))
        it.setData(self._ID, int(strike.id))
        it.setData(self._ENERGY, float(strike.energy_j))
        it.setData(self._ELEV, float(strike.elevation_deg))
        self.list.addItem(it)
        self.run_btn.setEnabled(True)

    def clear_rows(self) -> None:
        self.list.clear()
        self.run_btn.setEnabled(False)
        self.summary.clear()
        self._set_results_enabled(False)

        self.solid_btn.setChecked(True)
        self._on_row_changed(None, None)


    def set_summary(self, text: str) -> None:
        self.summary.setPlainText(text)
        self._set_results_enabled(True)

    def _clamp_force(self, force: float) -> float:
        return max(self.force_spin.minimum(), min(force, self.force_spin.maximum()))


    def _row_text(self, sid: int, force: float, elev: float) -> str:
        ftxt = f"{force / 1000:.1f} kN" if force >= 1000 else f"{force:.0f} N"
        return f"#{sid + 1}: {ftxt}, {int(round(elev))}°"


    def _on_default_force(self, _value: float) -> None:
        self.energy_changed.emit(self.current_energy())

    def _on_row_changed(self, current, _previous) -> None:
        self.edit_box.setEnabled(current is not None)
        if current is None:
            return
        self._loading = True  # so the spinboxes dont trigger _on_edit
        f = force_from_energy(current.data(self._ENERGY), self._mass)
        with _blocked(self.edit_force, self.edit_angle):
            self.edit_force.setValue(self._clamp_force(f))
            self.edit_angle.setValue(int(round(current.data(self._ELEV))))
        self._loading = False


    def _on_edit(self, _value) -> None:
        it = self.list.currentItem()
        if self._loading or it is None:
            return
        sid = int(it.data(self._ID))
        energy = energy_from_force(self.edit_force.value(), self._mass)
        elev = float(self.edit_angle.value())
        it.setData(self._ENERGY, energy)
        it.setData(self._ELEV, elev)
        it.setText(self._row_text(sid, self.edit_force.value(), elev))
        self.strike_edited.emit(sid, energy, elev)

    def _set_results_enabled(self, on: bool) -> None:
        for w in (self.energy_btn, self.failure_btn):
            w.setEnabled(on)

    def _delete_selected(self) -> None:
        for it in self.list.selectedItems():
            sid = it.data(self._ID)
            self.list.takeItem(self.list.row(it))  # dont use current row, can be a diff item
            self.strike_removed.emit(int(sid))
        if self.list.count() == 0:
            self.run_btn.setEnabled(False)

    def _clear_all(self) -> None:
        self.clear_rows()
        self.clear_requested.emit()
