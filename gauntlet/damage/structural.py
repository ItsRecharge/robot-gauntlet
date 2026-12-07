from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def vm_factor_from_poisson(nu: float) -> float:
    zz = np.linspace(1.0e-3, 3.0, 6000)
    s_z = -1.0 / (1.0 + zz**2)
    s_r = -((1.0 + nu) * (1.0 - zz * np.arctan2(1.0, zz)) - 1.0 / (2.0 * (1.0 + zz**2)))
    return float(np.max(np.abs(s_z - s_r)))  # should come out ~0.62 for nu=0.3


def contact_von_mises_peak(p0: float, vm_factor: float) -> float:
    return vm_factor * p0



def effective_contact_radius(r_indenter: float, r_surface: float) -> float:
    inv = 1.0 / max(r_indenter, 1.0e-6) + 1.0 / max(r_surface, 1.0e-6)  # 1/r = 1/r1 + 1/r2
    return 1.0 / inv if inv > 0.0 else np.inf



@dataclass(frozen=True)
class Section:
    t: float
    w: float
    L: float

    @property
    def area(self) -> float:
        return self.w * self.t


def long_axis(verts: np.ndarray) -> np.ndarray:
    pts = np.asarray(verts, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return np.array([1.0, 0.0, 0.0])
    ctr = pts - pts.mean(axis=0)
    try:
        _, evecs = np.linalg.eigh(np.cov(ctr, rowvar=False))
        prj = ctr @ evecs
        ext = prj.max(axis=0) - prj.min(axis=0)
        return np.asarray(evecs[:, int(np.argmax(ext))], dtype=float)
    except np.linalg.LinAlgError:  # pragma: no cover
        return np.array([1.0, 0.0, 0.0])


def section_from_vertices(verts: np.ndarray, min_extent: float = 1.0e-4) -> Section:
    pts = np.asarray(verts, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return Section(min_extent, min_extent, min_extent)
    ctr = pts - pts.mean(axis=0)
    try:
        _, evecs = np.linalg.eigh(np.cov(ctr, rowvar=False))
        prj = ctr @ evecs
        ext = prj.max(axis=0) - prj.min(axis=0)
    except np.linalg.LinAlgError:  # pragma: no cover - covariance ill-conditioned
        ext = ctr.max(axis=0) - ctr.min(axis=0)
    t, w, L = np.sort(np.maximum(np.abs(ext), min_extent))  # smallest = thickness
    return Section(float(t), float(w), float(L))



def bending_stress(force: float, span: float, t: float, w: float,
                   bc_factor: float) -> float:
    zmod = max(w * t * t / 6.0, 1.0e-18)  # section modulus wt^2/6
    return bc_factor * force * span / zmod  # return force * span / (4 * zmod)


def membrane_stress(force: float, area: float) -> float:
    return force / max(area, 1.0e-12)



def governing_stress(contact_vm: float, bending: float, membrane: float
                     ) -> tuple[float, str]:
    strct = bending + membrane
    if contact_vm >= strct:
        return contact_vm, "contact"
    return strct, ("bending" if bending >= membrane else "membrane")



@dataclass
class PartStress:
    part_index: int
    contact_stress: float
    bending_stress: float
    membrane_stress: float
    governing_stress: float
    governing_mode: str
    span_used: float
    thickness_used: float
    margin: float
    yields: bool
    fractures: bool
