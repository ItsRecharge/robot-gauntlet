from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gauntlet.arena.nhrl import Arena
from gauntlet.config import DEFAULT_CONFIG
from gauntlet.materials.assign import WeightClass
from gauntlet.sim.engine import SimEngine
from gauntlet.sim.recorder import (
    ContactEvent,
    FrameSample,
    SimTrace,
    StreamChunk,
)
from gauntlet.sim.strike import battery_strike_contact, quat_matrix


@dataclass
class Strike:
    t_start: float
    t_end: float
    direction: np.ndarray
    energy_j: float

    local_point: np.ndarray | None = None


@dataclass
class BatteryEvent:
    name: str
    duration: float
    init_pos: np.ndarray
    init_quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0, 0, 0]))

    init_linvel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    init_angvel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    strike: Strike | None = None
    strikes: list[Strike] = field(default_factory=list)
    trial_speed: float | None = None
    trial_tilt_deg: float | None = None


STRIKE_DV_CAP_FACTOR = DEFAULT_CONFIG.battery.strike_dv_cap_factor
CONTAIN_RESTITUTION = DEFAULT_CONFIG.battery.contain_restitution

DEFAULT_VELOCITY_CEILING = 2.5
DEFAULT_DROP_TILT_RANGE_DEG = (0.0, 60.0)


def class_speed(wc: WeightClass) -> float:
    cfg = DEFAULT_CONFIG.battery
    return cfg.class_speed.get(wc.key, cfg.default_class_speed)



def class_strike_energy(wc: WeightClass) -> float:
    return DEFAULT_CONFIG.battery.strike_energy_per_kg * wc.max_mass_kg


def _random_unit(rng: np.random.Generator) -> np.ndarray:
    vec = rng.normal(size=3)
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])  # random dir for opponent hits


def _random_quats(rng: np.random.Generator, n: int) -> list[np.ndarray]:
    from scipy.spatial.transform import Rotation
    qs = np.atleast_2d(Rotation.random(n, random_state=rng).as_quat())
    return [np.array([row[3], row[0], row[1], row[2]]) for row in qs]  # xyzw -> wxyz for mujoco



def _tilt_quat(tilt_deg: float, azimuth_rad: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    ax = np.array([np.cos(azimuth_rad), np.sin(azimuth_rad), 0.0])
    x, y, z, w = Rotation.from_rotvec(ax * np.radians(tilt_deg)).as_quat()
    return np.array([w, x, y, z])


class StressBattery:
    def __init__(self, arena: Arena, weight_class: WeightClass,
                 n_trials: int = 1, seed: int = 0,
                 velocity_range: tuple[float, float] | None = None,
                 drop_tilt_range_deg: tuple[float, float] | None = None):
        self.arena = arena
        self.weight_class = weight_class
        self.n_trials = max(1, int(n_trials))
        self.rng = np.random.default_rng(seed)
        spd0 = class_speed(weight_class)
        if velocity_range is None:
            velocity_range = (spd0, spd0)
        lo, hi = float(velocity_range[0]), float(velocity_range[1])
        self.velocity_range = (lo, hi) if lo <= hi else (hi, lo)  # let ppl type it backwards
        if drop_tilt_range_deg is None:
            self.drop_tilt_range_deg = None
        else:
            tlo, thi = float(drop_tilt_range_deg[0]), float(drop_tilt_range_deg[1])
            self.drop_tilt_range_deg = (tlo, thi) if tlo <= thi else (thi, tlo)
        self.events = self._build()

    def _draw_speed(self) -> float:
        lo, hi = self.velocity_range
        return float(self.rng.uniform(lo, hi)) if hi > lo else float(lo)

    def _draw_drop(self) -> tuple[np.ndarray, float]:
        lo, hi = self.drop_tilt_range_deg
        tilt = float(self.rng.uniform(lo, hi)) if hi > lo else float(lo)
        azimuth = float(self.rng.uniform(0.0, 2.0 * np.pi))
        return _tilt_quat(tilt, azimuth), tilt


    def _build(self) -> list[BatteryEvent]:
        L, W, H = self.arena.interior
        e_hit = class_strike_energy(self.weight_class)
        dz = max(H * 0.85, 0.2)  #drop from just under the roof
        n = self.n_trials
        events: list[BatteryEvent] = []

        orients = {
            "flat": np.array([1.0, 0, 0, 0]),
            "tilted": np.array([0.92, 0.38, 0, 0]),
            "corner": np.array([0.88, 0.33, 0.33, 0.0]),
        }
        for name, quat in orients.items():
            events.append(BatteryEvent(
                name=f"drop_{name}", duration=1.2,
                init_pos=np.array([0.0, 0.0, dz]),
                init_quat=quat / np.linalg.norm(quat),
            ))
        if self.drop_tilt_range_deg is None:
            for k, quat in enumerate(_random_quats(self.rng, n)):
                events.append(BatteryEvent(
                    name=f"drop_rand{k}", duration=1.0,
                    init_pos=np.array([0.0, 0.0, dz]), init_quat=quat,
                ))
        else:
            for k in range(n):
                quat, tilt = self._draw_drop()
                events.append(BatteryEvent(
                    name=f"drop_rand{k}", duration=1.0,
                    init_pos=np.array([0.0, 0.0, dz]), init_quat=quat,
                    trial_tilt_deg=tilt,
                ))

        n_wall = 3 + n
        angs = np.linspace(0.0, 50.0, n_wall)  # 0 = head on, past 50ish it just skims
        for k, ang_deg in enumerate(angs):
            a = np.radians(ang_deg)
            az = 2.0 * np.pi * k / n_wall
            hdir = np.array([np.cos(az), np.sin(az), 0.0])

            speed = self._draw_speed()
            v0 = (np.cos(a) * hdir + np.sin(a) * np.array([0, 0, 1.0])) * speed
            p0 = np.array([-0.25 * L * np.cos(az), -0.25 * W * np.sin(az), H * 0.4])
            events.append(BatteryEvent(
                name=f"wall_slam_{int(round(ang_deg))}deg_az{int(round(np.degrees(az)))}",
                duration=0.9, init_pos=p0, init_linvel=v0, trial_speed=speed,
            ))

        vt = self._draw_speed()
        events.append(BatteryEvent(
            name="tumble", duration=1.8,
            init_pos=np.array([-L * 0.25, -W * 0.2, H * 0.5]),
            init_linvel=np.array([vt * 0.7, vt * 0.4, 0.0]),
            init_angvel=np.array([8.0, 12.0, 5.0]),
            trial_speed=vt,
        ))
        for k in range(n):
            speed = self._draw_speed()
            lv = self.rng.uniform(-1.0, 1.0, 3) * speed * 0.6
            lv[2] = abs(lv[2]) * 0.3  #mostly sideways, a little up
            events.append(BatteryEvent(
                name=f"tumble_rand{k}", duration=1.5,
                init_pos=np.array([0.0, 0.0, H * 0.5]),
                init_linvel=lv, init_angvel=self.rng.uniform(-15.0, 15.0, 3),
                trial_speed=speed,
            ))


        for name, d in (("side", np.array([-1.0, 0, 0])), ("top", np.array([0, 0, -1.0]))):
            events.append(BatteryEvent(
                name=f"opponent_{name}", duration=1.0,
                init_pos=np.array([0.0, 0.0, H * 0.25]),
                strike=Strike(t_start=0.15, t_end=0.16, direction=d, energy_j=e_hit),
            ))
        for k in range(n):
            events.append(BatteryEvent(
                name=f"opponent_rand{k}", duration=1.0,
                init_pos=np.array([0.0, 0.0, H * 0.25]),
                strike=Strike(t_start=0.15, t_end=0.16,
                              direction=_random_unit(self.rng), energy_j=e_hit),
            ))
        return events



def _contain(engine: SimEngine, lo, hi, bmin, bmax,
             restitution: float = CONTAIN_RESTITUTION) -> None:
    pos, quat = engine.get_pose()
    lin, ang = engine.get_velocity()
    moved = False
    for ax in range(3):
        if bmax[ax] - bmin[ax] >= hi[ax] - lo[ax]:  # bot bigger than cage on this axis?? just center it
            pos[ax] = 0.5 * (lo[ax] + hi[ax]) - 0.5 * (bmin[ax] + bmax[ax])
            lin[ax] = 0.0
            moved = True
        elif pos[ax] + bmin[ax] < lo[ax]:
            pos[ax] = lo[ax] - bmin[ax]
            if lin[ax] < 0.0:
                lin[ax] = -restitution * lin[ax]
            moved = True
        elif pos[ax] + bmax[ax] > hi[ax]:
            pos[ax] = hi[ax] - bmax[ax]
            if lin[ax] > 0.0:
                lin[ax] = -restitution * lin[ax]
            moved = True
    if moved:
        engine.set_velocity(lin, ang)
        engine.set_pose(pos, quat)


def iter_battery(engine: SimEngine, battery: StressBattery, fps: int = 60):
    dt = engine.timestep
    bot = engine.bot
    trace = SimTrace(dt=dt, n_parts=len(bot.parts))

    rec_every = max(1, int(round((1.0 / fps) / dt)))

    half = (bot.original.bounds[1] - bot.original.bounds[0]) / 2.0
    ctr_local = bot.original.centroid
    mass = max(bot.total_mass(), 1e-6)

    dvcap = STRIKE_DV_CAP_FACTOR * class_speed(battery.weight_class)

    L, W, H = battery.arena.interior
    lo = np.array([-L / 2.0, -W / 2.0, 0.0])
    hi = np.array([L / 2.0, W / 2.0, H])
    bmin, bmax = bot.original.bounds[0], bot.original.bounds[1]


    n_events = len(battery.events)
    pend: list[ContactEvent] = []
    t_global = 0.0
    try:
        for ei, ev in enumerate(battery.events):
            engine.reset()
            engine.clear_applied()
            engine.set_pose(ev.init_pos, ev.init_quat)
            engine.set_velocity(ev.init_linvel, ev.init_angvel)

            nsteps = int(round(ev.duration / dt))
            for s in range(nsteps):
                tl = s * dt
                engine.clear_applied()

                pos, quat = engine.get_pose()
                rot = quat_matrix(quat)

                for strike in ([ev.strike] if ev.strike is not None else []) + ev.strikes:
                    if not (strike.t_start <= tl < strike.t_end):
                        continue
                    ce, world_point, dv = battery_strike_contact(
                        bot, strike, rot, pos, quat, half, ctr_local, mass, dt,
                        time=t_global + tl, event=ev.name)
                    window = max(strike.t_end - strike.t_start, dt)  # window = strike.t_end - strike.t_start
                    fphys = mass * min(dv, dvcap) / window  # cap it or light bots go to the moon
                    engine.apply_impulse(strike.direction * fphys, world_point)
                    trace.contacts.append(ce)
                    pend.append(ce)


                engine.step()
                _contain(engine, lo, hi, bmin, bmax)  # fast hits tunnel thru the walls, this keeps it in


                for c in engine.read_contacts():
                    lpos = rot.T @ (c["pos"] - pos)  # world -> bot frame
                    ce = ContactEvent(
                        time=t_global + tl, event=ev.name,
                        pos=c["pos"], local_pos=lpos, normal=c["normal"],
                        normal_force=c["normal_force"],
                        tangential_force=c["tangential_force"],
                        rel_speed=c["rel_speed"],
                        part_index=c["part_index"], other=c["other"],
                    )
                    trace.contacts.append(ce)
                    pend.append(ce)

                if s % rec_every == 0:  # if s % 10 == 0:
                    frm = FrameSample(
                        time=t_global + tl, pos=pos, quat=quat, event=ev.name)
                    trace.frames.append(frm)
                    chnk = StreamChunk(
                        frame=frm, new_contacts=pend,
                        event_index=ei, n_events=n_events,
                        t_global=t_global + tl, sim_done=False)
                    pend = []
                    yield chnk

            t_global += ev.duration

        if pend and trace.frames:
            yield StreamChunk(
                frame=trace.frames[-1], new_contacts=pend,
                event_index=n_events - 1, n_events=n_events,
                t_global=t_global, sim_done=True)
            pend = []
    except GeneratorExit:  # stop button closes the gen
        return trace
    return trace



def run_battery(engine: SimEngine, battery: StressBattery, fps: int = 30) -> SimTrace:
    gen = iter_battery(engine, battery, fps=fps)
    try:
        while True:
            next(gen)
    except StopIteration as stop: # return value rides on the stopiteration
        return stop.value
