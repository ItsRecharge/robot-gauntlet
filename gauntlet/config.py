from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class SimConfig:
    timestep: float = 5.0e-4  # timestep: float = 1.0e-3


@dataclass(frozen=True)
class BatteryConfig:
    strike_dv_cap_factor: float = 1.5
    contain_restitution: float = 0.3
    strike_energy_per_kg: float = 200.0  # j per kg of bot, roughly
    default_class_speed: float = 7.0
    class_speed: dict = field(
        default_factory=lambda: {"3lb": 6.0, "12lb": 8.0, "30lb": 10.0}
    )


@dataclass(frozen=True)
class DamageConfig:
    poisson: float = 0.3
    opponent_modulus_pa: float = 200e9
    sigma_patch_factor: float = 8.0
    sigma_min_frac: float = 0.025

    sigma_abs_min: float = 3.0e-3
    sigma_part_frac: float = 0.5
    stress_sigma_frac: float = 0.4
    kernel_radius_sigmas: float = 3.0

    contact_vm_factor: float = 0.62  # hertz w/ nu=0.3
    weapon_tip_radius_m: float = 4.0e-3
    flat_surface_radius_m: float = 1.0
    bending_bc_factor: float = 0.25
    bending_min_aspect: float = 8.0
    bending_min_thickness_m: float = 1.0e-3
    plate_flat_threshold: float = 0.25


@dataclass(frozen=True)
class BraceConfig:
    k_ref: float = 5.0e6  # n/m
    adjacency_tol: float = 5.0e-3
    transfer: float = 0.5


@dataclass(frozen=True)
class BraceDetectConfig:
    min_aspect: float = 4.0
    min_modulus_pa: float = 60e9
    min_yield_pa: float = 150e6
    min_k: float = 0.5


@dataclass(frozen=True)
class ContactConfig:
    gravity: float = -9.81
    material_friction_bounce: dict = field(
        default_factory=lambda: {
            "metal": (0.6, 0.2),
            "plastic": (0.4, 0.1),
            "composite": (0.5, 0.15),
        }
    )


@dataclass(frozen=True)
class AppConfig:
    sim: SimConfig = field(default_factory=SimConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    damage: DamageConfig = field(default_factory=DamageConfig)
    brace: BraceConfig = field(default_factory=BraceConfig)
    brace_detect: BraceDetectConfig = field(default_factory=BraceDetectConfig)
    contact: ContactConfig = field(default_factory=ContactConfig)


DEFAULT_CONFIG = AppConfig()

_SECTIONS = ("sim", "battery", "damage", "brace", "brace_detect", "contact")



def load_config(path: str | Path, base: AppConfig = DEFAULT_CONFIG) -> AppConfig:
    try:
        import tomllib as _toml
    except ModuleNotFoundError:          # pragma: no cover - 3.10 fallback
        import tomli as _toml  # type: ignore[no-redef]

    with open(path, "rb") as fp:
        raw = _toml.load(fp)

    cfg = base
    for section, values in raw.items():
        if section not in _SECTIONS:
            raise ValueError(f"unknown config section [{section}]")
        sec = getattr(cfg, section)
        ok_keys = {f for f in sec.__dataclass_fields__}
        bad = set(values) - ok_keys
        if bad:
            raise ValueError(f"unknown keys in [{section}]: {sorted(bad)}")
        cfg = replace(cfg, **{section: replace(sec, **values)})  # frozen so rebuild it
    return cfg
