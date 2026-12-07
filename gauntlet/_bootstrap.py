from __future__ import annotations

_PRELOAD_ORDER = (
    "numpy",
    "scipy",
    "scipy.spatial",
    "scipy.spatial.transform",
    "PIL.Image",
    "vtkmodules.all",
    "mujoco",
)


def preload_native_libraries() -> None:
    for name in _PRELOAD_ORDER:
        try:
            __import__(name)  # load the dlls in this order or windows picks the wrong ones
        except Exception:
            pass
