from __future__ import annotations

import mujoco
import numpy as np

from gauntlet.arena.nhrl import Arena
from gauntlet.config import DEFAULT_CONFIG
from gauntlet.logging_setup import get_logger
from gauntlet.mesh.segment import BotModel
from gauntlet.sim.mjcf import build_mjcf

logger = get_logger(__name__)


class SimEngine:
    def __init__(self, arena: Arena, bot: BotModel,
                 timestep: float = DEFAULT_CONFIG.sim.timestep):
        self.arena = arena
        self.bot = bot
        self.timestep = timestep
        self.model, self.geom_map = self._compile(arena, bot, timestep)
        self.data = mujoco.MjData(self.model)
        self._bot_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name): idx
            for name, idx in self.geom_map.items()
        }
        self._qadr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bot_free")
        ]
        self._vadr = self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bot_free")
        ]


    @staticmethod
    def _compile(arena, bot, timestep):
        xml, geom_map = build_mjcf(arena, bot, timestep, use_explicit_inertia=True)
        try:
            return mujoco.MjModel.from_xml_string(xml), geom_map
        except Exception:
            logger.info("explicit-inertia MJCF compile failed; retrying with "
                        "geom-derived inertia", exc_info=True)
            xml, geom_map = build_mjcf(arena, bot, timestep, use_explicit_inertia=False)  # fallback, let mujoco work out inertia itself
            try:
                return mujoco.MjModel.from_xml_string(xml), geom_map
            except Exception as e2:
                raise RuntimeError(
                    "MuJoCo could not compile this bot's geometry "
                    f"({len(bot.parts)} parts): {e2}"
                ) from e2

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)


    def set_pose(self, pos, quat=(1.0, 0.0, 0.0, 0.0)) -> None:
        qa = self._qadr
        self.data.qpos[qa:qa + 3] = np.asarray(pos, dtype=float)
        qn = np.asarray(quat, dtype=float)
        self.data.qpos[qa + 3:qa + 7] = qn / (np.linalg.norm(qn) or 1.0)  # normalize or mujoco gets weird
        mujoco.mj_forward(self.model, self.data)

    def set_velocity(self, linear=(0, 0, 0), angular=(0, 0, 0)) -> None:
        v = self._vadr
        self.data.qvel[v:v + 3] = np.asarray(linear, dtype=float)
        self.data.qvel[v + 3:v + 6] = np.asarray(angular, dtype=float)


    def get_velocity(self):
        v = self._vadr
        return (np.array(self.data.qvel[v:v + 3]),
                np.array(self.data.qvel[v + 3:v + 6]))


    def apply_impulse(self, force, point) -> None:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "bot")
        torque = np.zeros(3)
        mujoco.mj_applyFT(
            self.model, self.data,
            np.asarray(force, dtype=float), torque,
            np.asarray(point, dtype=float), bid, self.data.qfrc_applied,
        )

    def clear_applied(self) -> None:
        self.data.qfrc_applied[:] = 0.0


    def get_pose(self):
        a = self._qadr
        pos = np.array(self.data.qpos[a:a + 3])
        quat = np.array(self.data.qpos[a + 3:a + 7])
        return pos, quat

    def step(self) -> None:
        mujoco.mj_step(self.model, self.data)

    def read_contacts(self):
        d, m = self.data, self.model
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            bgeom = part = ogeom = None
            if g1 in self._bot_geom_ids:
                bgeom, part, ogeom = g1, self._bot_geom_ids[g1], g2
            elif g2 in self._bot_geom_ids:
                bgeom, part, ogeom = g2, self._bot_geom_ids[g2], g1
            else:
                continue

            f6 = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, f6)  # contact frame, normal comes first
            fn = float(f6[0])
            ft = float(np.linalg.norm(f6[1:3]))
            if fn <= 0.0:  # if fn < 1e-6:
                continue


            normal = np.array(c.frame[0:3])
            if bgeom == g1:
                normal = -normal  #flip so it points into the bot
            rel_speed = self._closing_speed(bgeom, c.pos, normal)

            oname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, ogeom) or ""
            yield {
                "pos": np.array(c.pos),
                "normal": normal,
                "normal_force": fn,
                "tangential_force": ft,
                "rel_speed": rel_speed,
                "part_index": part,
                "other": oname,
            }

    def _closing_speed(self, geom_id, point, normal) -> float:
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, geom_id, v6, 0
        )
        ang, lin = v6[0:3], v6[3:6]
        gp = self.data.geom_xpos[geom_id]
        vpt = lin + np.cross(ang, np.asarray(point) - gp)
        return float(-np.dot(vpt, normal))  # positive = closing
