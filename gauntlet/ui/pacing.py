from __future__ import annotations


def pace_schedule(
    next_wall: float,
    frame_period: float,
    speed: float,
    now: float,
    max_lag: float = 0.25,
) -> tuple[float, float]:
    per = frame_period / max(float(speed), 1e-6)  # per = frame_period / speed
    if now - next_wall > max_lag:  # way behind, just resync instead of catching up
        return 0.0, now + per
    slp = next_wall - now
    if slp < 0.0:
        slp = 0.0
    return slp, next_wall + per
