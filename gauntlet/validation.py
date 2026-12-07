from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gauntlet.errors import ValidationError

if TYPE_CHECKING:
    import trimesh

_MAX_EXTENT_M = 1.0e3
_MIN_EXTENT_M = 1.0e-6
_MAX_TRIALS = 1000
_MAX_FPS = 1000


def validate_scale(scale_to_m: float) -> float:
    sc = float(scale_to_m)
    if not np.isfinite(sc) or sc <= 0.0:  # if sc <= 0:
        raise ValidationError(
            f"scale_to_m must be a finite positive number, got {scale_to_m!r}"
        )

    return sc


def validate_mesh(mesh: trimesh.Trimesh) -> None:
    if len(getattr(mesh, "faces", [])) == 0:
        raise ValidationError("mesh has no faces")
    vts = np.asarray(mesh.vertices, dtype=float)
    if vts.size == 0:
        raise ValidationError("mesh has no vertices")
    if not np.all(np.isfinite(vts)):
        raise ValidationError("mesh has non-finite (NaN/inf) vertices")
    ext = float(np.max(vts.max(axis=0) - vts.min(axis=0)))
    if not np.isfinite(ext) or ext <= 0.0:
        raise ValidationError("mesh is degenerate (zero-size bounding box)")
    if not (_MIN_EXTENT_M <= ext <= _MAX_EXTENT_M):  # usually means mm vs m mixup
        raise ValidationError(
            f"mesh bounding box {ext:.3g} m is outside the sane range "
            f"[{_MIN_EXTENT_M:g}, {_MAX_EXTENT_M:g}] m — check the scale / units"
        )


def validate_run_params(n_trials: int, fps: int) -> tuple[int, int]:
    for name, val, hi in (("n_trials", n_trials, _MAX_TRIALS), ("fps", fps, _MAX_FPS)):
        try:
            iv = int(val)
        except (TypeError, ValueError):
            raise ValidationError(f"{name} must be an integer, got {val!r}") from None
        if iv != val or not (1 <= iv <= hi):  #catches 2.5 too
            raise ValidationError(
                f"{name} must be an integer in [1, {hi}], got {val!r}"
            )
    return int(n_trials), int(fps)



def validate_mass(mass_kg: float) -> float:
    mkg = float(mass_kg)
    if not np.isfinite(mkg) or mkg < 0.0:
        raise ValidationError(f"mass must be finite and non-negative, got {mass_kg!r}")
    return mkg
