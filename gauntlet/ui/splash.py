from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets


class StartupSplash(QtWidgets.QWidget):
    def __init__(self, icon: QtGui.QIcon) -> None:
        super().__init__(
            None,
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.SplashScreen,
        )
        self.setFixedSize(420, 180)  # was 400x160, text got cut off
        self.setStyleSheet("background:#1b1f24; border:1px solid #30363d; border-radius:8px;")

        ico_lbl = QtWidgets.QLabel()
        ico_lbl.setPixmap(icon.pixmap(48, 48))
        ico_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        ttl = QtWidgets.QLabel("Combat-Robot-Gauntlet")
        ttl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        ttl.setStyleSheet("color:#f0f6fc; font-size:18px; font-weight:600; border:none;")

        self._status = QtWidgets.QLabel("Starting…")
        self._status.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._status.setStyleSheet("color:#8b949e; font-size:12px; border:none;")

        self._bar = QtWidgets.QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(8)
        self._bar.setStyleSheet(
            "QProgressBar{background:#30363d; border:none; border-radius:4px;}"
            "QProgressBar::chunk{background:#2f81f7; border-radius:4px;}"
        )

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(12)
        lay.addWidget(ico_lbl)
        lay.addWidget(ttl)
        lay.addStretch(1)
        lay.addWidget(self._status)
        lay.addWidget(self._bar)

        self._center_on_screen()

    def _center_on_screen(self) -> None:
        scr = QtWidgets.QApplication.primaryScreen()
        if scr is not None:
            g = scr.availableGeometry()
            self.move(g.center().x() - self.width() // 2,
                      g.center().y() - self.height() // 2)


    def step(self, pct: int, text: str) -> None:
        self._bar.setValue(max(0, min(100, pct)))
        self._status.setText(text)
        QtWidgets.QApplication.processEvents()  # or the bar never repaints during the imports


    def finish(self, window: QtWidgets.QWidget) -> None:
        self.close()
