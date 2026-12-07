from __future__ import annotations

from collections.abc import Callable

import numpy as np

from gauntlet.config import DEFAULT_CONFIG, BraceConfig, BraceDetectConfig
from gauntlet.damage import structural as st
from gauntlet.damage.braces import _aabb_adjacent, _brace_k
from gauntlet.logging_setup import get_logger
from gauntlet.mesh.segment import BotModel, Part

logger = get_logger(__name__)


def _bridges_two_sides(part: Part, nbrs: list[Part], axis: np.ndarray) -> bool:
    c0 = part.centroid
    pos = neg = False
    for nb in nbrs:
        d = float(np.dot(nb.centroid - c0, axis))
        if d > 1e-9:  # if d > 0:
            pos = True
        elif d < -1e-9:
            neg = True
        if pos and neg:
            return True
    return False


def auto_detect_braces(
    bot: BotModel,
    cfg: BraceConfig = DEFAULT_CONFIG.brace,
    detect_cfg: BraceDetectConfig = DEFAULT_CONFIG.brace_detect,
    progress: Callable[[int, int], None] | None = None,
) -> list[int]:
    parts = bot.parts
    n = len(parts)

    flagged: list[int] = []
    for i, part in enumerate(parts):
        if progress is not None:
            progress(i, n)
        if part.is_brace:
            continue
        mat = part.material
        if mat is None:
            continue
        vts = np.asarray(part.mesh.vertices, dtype=float)
        sect = st.section_from_vertices(vts)
        long_enough = (sect.L / max(sect.t, 1e-9)) >= detect_cfg.min_aspect
        stiff_enough = (mat.youngs_pa >= detect_cfg.min_modulus_pa
                 and mat.yield_pa >= detect_cfg.min_yield_pa)
        if not (long_enough and stiff_enough):
            continue
        nbrs = [q for q in parts
                      if q.index != part.index
                      and _aabb_adjacent(part, q, cfg.adjacency_tol)]
        if len(nbrs) < 2:  # needs something on both ends to be a brace
            continue
        if not _bridges_two_sides(part, nbrs, st.long_axis(vts)):
            continue

        if _brace_k(part, cfg.k_ref) < detect_cfg.min_k:  #too floppy to count
            continue
        bot.set_brace(part.index, True)  # flagged.append(part.index)
        flagged.append(part.index)
    if progress is not None:
        progress(n, n)
    if flagged:
        logger.info("auto-detected %d brace(s): %s", len(flagged), flagged)
    return flagged
