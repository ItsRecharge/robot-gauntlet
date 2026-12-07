from __future__ import annotations

import numpy as np

from gauntlet.mesh.segment import BotModel
from gauntlet.sim.recorder import ContactEvent

FREEPLAY_STRIKE_WINDOW = 0.01


def force_from_energy(energy_j: float, mass: float,
                      window: float = FREEPLAY_STRIKE_WINDOW) -> float:
    return float(np.sqrt(2.0 * energy_j * mass) / window)  # impulse spread over the window



def energy_from_force(force_n: float, mass: float,
                      window: float = FREEPLAY_STRIKE_WINDOW) -> float:
    return float((force_n * window) ** 2 / (2.0 * max(mass, 1e-9)))


def quat_matrix(quat) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()  # mujoco is wxyz, scipy wants xyzw


def nearest_part(bot: BotModel, world_point: np.ndarray, pos, quat) -> int:
    rot = quat_matrix(quat)
    best, bestd = 0, np.inf
    for p in bot.parts:
        c = rot @ p.centroid + pos

        d = np.linalg.norm(c - world_point)
        if d < bestd:
            best, bestd = p.index, d
    return best



def strike_contact(*, world_point, local_point, direction, energy_j, mass, window,
                   part_index, time, event, other="opponent_weapon"):
    dv = np.sqrt(2.0 * energy_j / mass)
    fmag = mass * dv / window  # fmag = mass * dv / dt
    direction = np.asarray(direction, dtype=float)
    contact = ContactEvent(
        time=time, event=event,
        pos=np.asarray(world_point, dtype=float),
        local_pos=np.asarray(local_point, dtype=float),
        normal=-direction, normal_force=fmag, tangential_force=0.0,
        rel_speed=dv, part_index=part_index, other=other,
    )
    return contact, dv


def battery_strike_contact(bot, strike, R, pos, quat, half, center_local, mass, dt,
                           time, event):
    window = max(strike.t_end - strike.t_start, dt)
    lp_override = getattr(strike, "local_point", None)
    if lp_override is not None:
        local_point = np.asarray(lp_override, dtype=float)
    else:
        axis = int(np.argmax(np.abs(strike.direction)))
        off = np.zeros(3)
        off[axis] = -np.sign(strike.direction[axis]) * half[axis]  #hit the face that faces the strike
        local_point = center_local + off
    world_point = R @ local_point + pos
    contact, dv = strike_contact(
        world_point=world_point, local_point=local_point, direction=strike.direction,
        energy_j=strike.energy_j, mass=mass, window=window,
        part_index=nearest_part(bot, world_point, pos, quat), time=time, event=event,
    )
    return contact, world_point, dv



def freeplay_strike(bot, rest_translation, world_point, part_index, direction,
                    energy_j, dt):
    m = max(bot.total_mass(), 1e-6)  # m = bot.total_mass()
    world_point = np.asarray(world_point, dtype=float)
    local_point = world_point - np.asarray(rest_translation, dtype=float)
    contact, _dv = strike_contact(
        world_point=world_point, local_point=local_point, direction=direction,
        energy_j=energy_j, mass=m, window=dt, part_index=part_index,
        time=0.0, event="freeplay",
    )
    return contact
