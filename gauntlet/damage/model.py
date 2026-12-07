from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from gauntlet.arena.nhrl import Arena
from gauntlet.config import DEFAULT_CONFIG, DamageConfig
from gauntlet.damage import structural as st
from gauntlet.materials.library import MaterialLibrary
from gauntlet.mesh.segment import BotModel
from gauntlet.sim.recorder import SimTrace

ENERGY_FALLOFF_FRAC = 0.012
STRESS_RADIUS_FRAC = 0.4



@dataclass
class DamageResult:
    energy_per_face: np.ndarray
    peak_stress_per_face: np.ndarray
    failure_margin_per_face: np.ndarray
    face_part: np.ndarray
    part_max_margin: dict[int, float]
    part_total_energy: dict[int, float]
    part_stress: list = field(default_factory=list)
    true_peak_stress_per_face: np.ndarray | None = None


    def parts_that_fail(self, threshold: float = 1.0) -> list[int]:
        return [i for i, m in self.part_max_margin.items() if m >= threshold]



def _effective_modulus(bot_E: float, other_E: float,
                       poisson: float = DEFAULT_CONFIG.damage.poisson) -> float:
    inv = (1 - poisson**2) / max(bot_E, 1.0) + (1 - poisson**2) / max(other_E, 1.0)  # 1/e* = (1-v1^2)/e1 + (1-v2^2)/e2
    return 1.0 / inv



def _part_radius(volume_m3: float) -> float:
    r = (3.0 * max(volume_m3, 1e-12) / (4.0 * np.pi)) ** (1.0 / 3.0)
    return max(r, 2e-3)  # return r



def _hertzian_peak_pressure(force: float, eff_modulus: float, radius: float) -> float:
    return (6.0 * force * eff_modulus**2 / (np.pi**3 * radius**2)) ** (1.0 / 3.0)  # hertz p0, sphere on flat


def _hertzian_patch_radius(force: float, eff_modulus: float, radius: float) -> float:
    return (3.0 * max(force, 0.0) * radius / (4.0 * max(eff_modulus, 1.0))) ** (1.0 / 3.0)


def _other_modulus(
    other: str, arena: Arena, library: MaterialLibrary,
    opponent_modulus_pa: float = DEFAULT_CONFIG.damage.opponent_modulus_pa,
) -> float:
    if other == "opponent_weapon":
        return opponent_modulus_pa
    try:
        return library.get(arena.material_of(other)).youngs_pa
    except KeyError:
        return opponent_modulus_pa



def _indenter_radius(other: str, cfg: DamageConfig = DEFAULT_CONFIG.damage) -> float:
    if other == "opponent_weapon":
        return cfg.weapon_tip_radius_m
    return cfg.flat_surface_radius_m



class DamageAccumulator:
    def __init__(
        self,
        bot: BotModel,
        arena: Arena,
        library: MaterialLibrary,
        energy_falloff: float | None = None,
        cfg: DamageConfig = DEFAULT_CONFIG.damage,
    ):
        self.bot = bot
        self.arena = arena
        self.library = library
        self.cfg = cfg

        msh = bot.original
        self.mesh = msh
        self.n_faces = len(msh.faces)
        self.centroids = msh.triangles_center
        self.tree = cKDTree(self.centroids)  # kdtree bc brute force was way too slow on big stls

        self.face_part = np.zeros(self.n_faces, dtype=np.int64)
        self.part_radius: dict[int, float] = {}
        self.part_yield: dict[int, float] = {}
        self.part_modulus: dict[int, float] = {}
        self.part_char_len: dict[int, float] = {}
        self.part_section: dict[int, st.Section] = {}
        self.part_surface_radius: dict[int, float] = {}
        self.part_ultimate: dict[int, float] = {}
        self.part_bends: dict[int, bool] = {}
        for p in bot.parts:
            self.face_part[p.face_ids] = p.index
            self.part_radius[p.index] = _part_radius(p.volume_m3)
            ext = np.asarray(p.bounds[1] - p.bounds[0], dtype=float)
            self.part_char_len[p.index] = float(max(ext.max(), 1e-3))
            mtl = p.material
            self.part_yield[p.index] = mtl.yield_pa if mtl else np.inf
            self.part_modulus[p.index] = mtl.youngs_pa if mtl else 1.0
            sct = st.section_from_vertices(np.asarray(p.mesh.vertices, dtype=float))
            self.part_section[p.index] = sct
            is_plate = (sct.t / max(sct.L, 1e-9)) < cfg.plate_flat_threshold  # plates get r=inf so its a flat contact
            self.part_surface_radius[p.index] = (
                np.inf if is_plate else self.part_radius[p.index])
            self.part_ultimate[p.index] = mtl.ultimate_pa if mtl else np.inf
            self.part_bends[p.index] = (
                sct.t >= cfg.bending_min_thickness_m
                and sct.L / max(sct.t, 1e-9) >= cfg.bending_min_aspect)
        self.vm_factor = (cfg.contact_vm_factor if cfg.contact_vm_factor > 0
                          else st.vm_factor_from_poisson(cfg.poisson))
        self.part_contact_vm = {p.index: 0.0 for p in bot.parts}
        self.part_bending = {p.index: 0.0 for p in bot.parts}
        self.part_membrane = {p.index: 0.0 for p in bot.parts}
        self.part_struct = {p.index: 0.0 for p in bot.parts}

        self.diag = float(np.linalg.norm(msh.bounds[1] - msh.bounds[0]))
        self._fixed_sigma = energy_falloff
        self.sigma_floor = max(cfg.sigma_min_frac * self.diag, cfg.sigma_abs_min)  # self.sigma_floor = 0.01 * self.diag

        self.energy = np.zeros(self.n_faces)
        self.peak_stress = np.zeros(self.n_faces)
        self.true_peak_stress = np.zeros(self.n_faces)
        self.yield_per_face = np.array(
            [self.part_yield[int(self.face_part[f])] for f in range(self.n_faces)]
        )

    def _contact_sigma(self, force: float, eff_E: float, pidx: int) -> float:
        if self._fixed_sigma is not None:
            return float(self._fixed_sigma)
        cfg = self.cfg
        patch_r = _hertzian_patch_radius(force, eff_E, self.part_radius[pidx])
        sig = cfg.sigma_patch_factor * patch_r  # sig = 3 * patch_r
        sig = max(sig, self.sigma_floor)
        sig = min(sig, cfg.sigma_part_frac * self.part_char_len[pidx])
        return max(sig, cfg.sigma_abs_min)

    def ingest(self, contacts, dt: float) -> None:
        for c in contacts:
            pi = int(c.part_index)
            frc = abs(c.normal_force)
            e_eff = _effective_modulus(
                self.part_modulus[pi],
                _other_modulus(c.other, self.arena, self.library,
                               self.cfg.opponent_modulus_pa),
                self.cfg.poisson,
            )
            p0 = _hertzian_peak_pressure(frc, e_eff, self.part_radius[pi])
            sig_e = self._contact_sigma(frc, e_eff, pi)
            sig_s = self.cfg.stress_sigma_frac * sig_e


            wrk = frc * max(c.rel_speed, 0.0) * dt  # f*v*dt, not exact but close enough
            if wrk > 0:
                near = self.tree.query_ball_point(
                    c.local_pos, self.cfg.kernel_radius_sigmas * sig_e)
                if not near:
                    near = [int(self.tree.query(c.local_pos)[1])]  # nothing in radius, use nearest face
                d = np.linalg.norm(self.centroids[near] - c.local_pos, axis=1)
                w = np.exp(-(d**2) / (2.0 * sig_e**2))
                wsum = float(w.sum())
                if wsum > 0:
                    self.energy[near] += wrk * (w / wsum)  # self.energy[near] += wrk

            snear = self.tree.query_ball_point(
                c.local_pos, self.cfg.kernel_radius_sigmas * sig_s)
            if not snear:
                snear = [int(self.tree.query(c.local_pos)[1])]
            ds = np.linalg.norm(self.centroids[snear] - c.local_pos, axis=1)
            ws = np.exp(-(ds**2) / (2.0 * sig_s**2))
            self.peak_stress[snear] = np.maximum(self.peak_stress[snear], p0 * ws)  # peak not sum!!

            sct = self.part_section[pi]
            reff = st.effective_contact_radius(
                _indenter_radius(c.other, self.cfg), self.part_surface_radius[pi])
            p0t = _hertzian_peak_pressure(frc, e_eff, reff)  # p0t = _hertzian_peak_pressure(frc, e_eff, self.part_radius[pi])
            cvm = st.contact_von_mises_peak(p0t, self.vm_factor)
            sb = (st.bending_stress(
                frc, sct.L, sct.t, sct.w, self.cfg.bending_bc_factor)
                if self.part_bends[pi] else 0.0)  #only long skinny parts bend
            sm = st.membrane_stress(frc, sct.area)
            strct = sb + sm
            self.part_contact_vm[pi] = max(self.part_contact_vm[pi], cvm)
            self.part_bending[pi] = max(self.part_bending[pi], sb)
            self.part_membrane[pi] = max(self.part_membrane[pi], sm)
            self.part_struct[pi] = max(self.part_struct[pi], strct)
            nf = int(self.tree.query(c.local_pos)[1])
            self.true_peak_stress[nf] = max(
                self.true_peak_stress[nf], max(cvm, strct))

    def _failure_margin(self) -> np.ndarray:
        return np.divide(
            self.peak_stress, self.yield_per_face,
            out=np.zeros_like(self.peak_stress), where=np.isfinite(self.yield_per_face),
        )


    def snapshot_face_fields(self) -> tuple[np.ndarray, np.ndarray]:
        return self.energy.copy(), self._failure_margin()


    def current_max_margin(self) -> float:
        mx = 0.0

        for p in self.bot.parts:
            y = self.part_yield[p.index]
            if not (np.isfinite(y) and y > 0):
                continue
            g = max(self.part_contact_vm[p.index], self.part_struct[p.index])
            mx = max(mx, g / y)  # same as finalize just cheaper, for the live graph
        return float(mx)


    def finalize(self) -> DamageResult:
        fm = self._failure_margin()
        ps_list: list[st.PartStress] = []
        maxm: dict[int, float] = {}
        for p in self.bot.parts:
            i = p.index
            cvm = self.part_contact_vm[i]

            sb, sm, strct = (self.part_bending[i], self.part_membrane[i],
                              self.part_struct[i])
            if cvm >= strct:
                gov, mode = cvm, "contact"
            else:
                gov, mode = strct, ("bending" if sb >= sm else "membrane")
            y, ult = self.part_yield[i], self.part_ultimate[i]
            mrg = float(gov / y) if np.isfinite(y) and y > 0 else 0.0  # no material = cant fail
            sct = self.part_section[i]
            ps_list.append(st.PartStress(
                part_index=i, contact_stress=cvm, bending_stress=sb,
                membrane_stress=sm, governing_stress=gov, governing_mode=mode,
                span_used=sct.L, thickness_used=sct.t, margin=mrg,
                yields=mrg >= 1.0,
                fractures=bool(np.isfinite(ult) and ult > 0 and gov >= ult)))
            maxm[i] = mrg
        tot_e = {
            p.index: float(self.energy[p.face_ids].sum()) for p in self.bot.parts
        }
        return DamageResult(
            energy_per_face=self.energy,
            peak_stress_per_face=self.peak_stress,
            failure_margin_per_face=fm,
            face_part=self.face_part,
            part_max_margin=maxm,
            part_total_energy=tot_e,
            part_stress=ps_list,
            true_peak_stress_per_face=self.true_peak_stress.copy(),
        )


def compute_damage(
    trace: SimTrace,
    bot: BotModel,
    arena: Arena,
    library: MaterialLibrary,
    energy_falloff: float | None = None,
    cfg: DamageConfig = DEFAULT_CONFIG.damage,
) -> DamageResult:
    accum = DamageAccumulator(bot, arena, library, energy_falloff, cfg=cfg)
    accum.ingest(trace.contacts, trace.dt)

    return accum.finalize()
