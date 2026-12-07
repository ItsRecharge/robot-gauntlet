from __future__ import annotations

import copy

import numpy as np

from gauntlet.config import DEFAULT_CONFIG, BraceConfig
from gauntlet.damage.model import DamageResult
from gauntlet.mesh.segment import BotModel


def _extents(part) -> np.ndarray:
    b = part.bounds
    return np.asarray(b[1] - b[0], dtype=float)


def _brace_k(part, k_ref: float = DEFAULT_CONFIG.brace.k_ref) -> float:
    ext = _extents(part)
    span = float(max(ext.max(), 1e-6))
    area = part.volume_m3 / span
    emod = part.material.youngs_pa if part.material else 1.0
    kax = emod * area / span
    return kax / k_ref



def _aabb_adjacent(a_part, b_part, tol: float) -> bool:
    a, b = a_part.bounds, b_part.bounds
    for ax in range(3):
        lo = max(a[0][ax], b[0][ax])
        hi = min(a[1][ax], b[1][ax])
        if (lo - hi) > tol:  # if lo > hi:
            return False
    return True


def apply_brace_sharing(result: DamageResult, bot: BotModel,
                        cfg: BraceConfig = DEFAULT_CONFIG.brace) -> DamageResult:
    braces = [p for p in bot.parts if p.is_brace]
    if not braces:
        return result

    out = copy.deepcopy(result)
    others = [p for p in bot.parts if not p.is_brace]
    ps_map = {ps.part_index: ps for ps in out.part_stress}

    for brace in braces:
        k = _brace_k(brace, cfg.k_ref)
        red = 1.0 / (1.0 + k)  # stiffer brace takes more of it
        bfaces = brace.face_ids
        for part in others:
            if not _aabb_adjacent(part, brace, cfg.adjacency_tol):
                continue
            faces = part.face_ids
            shd = out.peak_stress_per_face[faces] * (1.0 - red)
            out.peak_stress_per_face[faces] *= red
            out.failure_margin_per_face[faces] *= red  # out.failure_margin_per_face[faces] *= 0.5
            if len(bfaces):
                out.peak_stress_per_face[bfaces] += cfg.transfer * float(shd.max())  # brace picks up what the part shed
            ps = ps_map.get(part.index)
            if ps is not None:
                ps.bending_stress *= red
                ps.membrane_stress *= red

        if len(bfaces):
            y = brace.material.yield_pa if brace.material else np.inf
            if np.isfinite(y) and y > 0:
                out.failure_margin_per_face[bfaces] = (
                    out.peak_stress_per_face[bfaces] / y
                )

    if out.part_stress:
        yld = {p.index: (p.material.yield_pa if p.material else np.inf) for p in bot.parts}
        ult = {p.index: (p.material.ultimate_pa if p.material else np.inf) for p in bot.parts}
        for ps in out.part_stress:
            strct = ps.bending_stress + ps.membrane_stress
            if ps.contact_stress >= strct:  # contact vs bending+membrane, whichever is worse
                ps.governing_stress, ps.governing_mode = ps.contact_stress, "contact"
            else:
                ps.governing_stress = strct
                ps.governing_mode = ("bending" if ps.bending_stress >= ps.membrane_stress
                                     else "membrane")
            y, u = yld[ps.part_index], ult[ps.part_index]
            ps.margin = float(ps.governing_stress / y) if np.isfinite(y) and y > 0 else 0.0
            ps.yields = ps.margin >= 1.0
            ps.fractures = bool(np.isfinite(u) and u > 0 and ps.governing_stress >= u)  # ps.fractures = ps.governing_stress >= u
            out.part_max_margin[ps.part_index] = ps.margin
    else:
        out.part_max_margin = {
            p.index: float(out.failure_margin_per_face[p.face_ids].max())
            if len(p.face_ids) else 0.0
            for p in bot.parts
        }
    return out
