from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ContactEvent:
    time: float
    event: str
    pos: np.ndarray
    local_pos: np.ndarray
    normal: np.ndarray
    normal_force: float
    tangential_force: float
    rel_speed: float
    part_index: int
    other: str


    @property
    def impact_angle_deg(self) -> float:
        n, t = abs(self.normal_force), abs(self.tangential_force)
        if n <= 0 and t <= 0:
            return 0.0
        return float(np.degrees(np.arctan2(t, max(n, 1e-12))))  # 0 = straight on



@dataclass
class FrameSample:
    time: float
    pos: np.ndarray
    quat: np.ndarray
    event: str = ""


@dataclass
class SimTrace:
    dt: float
    n_parts: int
    frames: list[FrameSample] = field(default_factory=list)
    contacts: list[ContactEvent] = field(default_factory=list)


    def contacts_for_part(self, part_index: int) -> list[ContactEvent]:
        return [c for c in self.contacts if c.part_index == part_index]

    def peak_normal_force(self) -> float:
        return max((abs(c.normal_force) for c in self.contacts), default=0.0)

    def total_contacts(self) -> int:
        return len(self.contacts)


@dataclass
class StreamChunk:
    frame: FrameSample
    new_contacts: list[ContactEvent]
    event_index: int
    n_events: int
    t_global: float
    sim_done: bool = False
