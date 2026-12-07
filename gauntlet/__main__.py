from __future__ import annotations

import sys
from pathlib import Path


def _sample_bot_path() -> Path:
    from gauntlet.mesh.segment import sample_bot_path
    return Path(sample_bot_path())


def app_icon_path() -> str:
    if sys.platform == "darwin":
        icon_file = "gauntlet.icns"
    elif sys.platform == "win32":
        icon_file = "gauntlet.ico"
    else:
        icon_file = "gauntlet.png"
    if getattr(sys, "frozen", False):
        return str(Path(sys._MEIPASS) / "assets" / icon_file)  # frozen exe keeps icons in assets/
    return str(Path(__file__).resolve().parents[1] / "build" / icon_file)


def _run_selftest() -> int:
    import os
    import tempfile
    import traceback

    logp = os.path.join(tempfile.gettempdir(), "gauntlet_selftest.log")


    def log(msg: str) -> None:
        with open(logp, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    try:
        open(logp, "w").close()  #wipe old log
        smpl = _sample_bot_path()
        log(f"sample: {smpl} exists={smpl.exists()}")

        if not smpl.exists():
            return 2

        from gauntlet import viz
        from gauntlet.arena.nhrl import build_arena
        from gauntlet.damage.model import compute_damage
        from gauntlet.materials.assign import NHRL_CLASSES
        from gauntlet.materials.library import load_default_library
        from gauntlet.mesh.segment import SAMPLE_SCALE_TO_M, load_bot
        from gauntlet.sim.battery import StressBattery, run_battery
        from gauntlet.sim.engine import SimEngine

        library = load_default_library()
        bot = load_bot(str(smpl), scale_to_m=SAMPLE_SCALE_TO_M)
        bot.assign_material_to_all(library.get("Aluminum 6061-T6"))
        log(f"loaded bot: {len(bot.parts)} parts, mass={bot.total_mass():.3f} kg")
        if len(bot.parts) == 0:
            return 3

        wc = NHRL_CLASSES["3lb"]
        arena = build_arena(wc)

        engine = SimEngine(arena, bot)
        trace = run_battery(engine, StressBattery(arena, wc), fps=30)  # fps=60
        result = compute_damage(trace, bot, arena, library)
        log(f"sim OK: {trace.total_contacts()} contacts")

        if os.environ.get("GAUNTLET_SELFTEST_SKIP_RENDER"):  # ci has no display
            log("render SKIPPED (GAUNTLET_SELFTEST_SKIP_RENDER set — headless CI)")
        else:
            png_path = os.path.join(tempfile.gettempdir(), "gauntlet_selftest.png")
            viz.render_heatmap_png(bot, result, "failure", png_path)
            log(f"render OK: {png_path} ({os.path.getsize(png_path)} bytes)")



        log("SELFTEST OK")
        return 0
    except Exception:
        log("SELFTEST FAILED:\n" + traceback.format_exc())
        return 1


def _parse_log_args(argv: list[str]) -> tuple[str, str | None]:
    def _opt(flag: str, default):
        if flag in argv and argv.index(flag) + 1 < len(argv):
            return argv[argv.index(flag) + 1]
        return default

    return _opt("--log-level", "INFO"), _opt("--log-file", None)


def main() -> int:
    from gauntlet._bootstrap import preload_native_libraries
    from gauntlet.logging_setup import configure_logging

    level, logfile = _parse_log_args(sys.argv)
    configure_logging(level=level, logfile=logfile)

    if "--selftest" in sys.argv:
        preload_native_libraries()
        return _run_selftest()

    from PySide6 import QtGui, QtWidgets

    from gauntlet.ui.splash import StartupSplash

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    if sys.platform == "darwin":
        app.setStyle("Fusion")  # native mac style looks off with the dark panels
    ico = QtGui.QIcon(app_icon_path())
    app.setWindowIcon(ico)

    spl = StartupSplash(ico)
    spl.show()
    app.processEvents()

    try:
        import pyi_splash  # type: ignore[import-not-found]

        pyi_splash.close()  # only exists in the frozen build
    except Exception:
        pass

    spl.step(15, "Loading physics engine…")
    preload_native_libraries()

    spl.step(70, "Building interface…")
    from gauntlet.ui.main_window import MainWindow

    win = MainWindow()
    win.setWindowIcon(ico)
    spl.step(100, "Ready")
    win.show()
    spl.finish(win)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
