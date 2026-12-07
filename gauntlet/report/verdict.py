from __future__ import annotations

from gauntlet.damage.model import DamageResult
from gauntlet.damage.structural import PartStress
from gauntlet.mesh.segment import BotModel


def verdict_label(part_stress: PartStress | None, margin: float) -> str:
    if part_stress is not None and part_stress.fractures:  # fracture wins over fail
        return "FRACTURE"
    if margin >= 1.0:  # if margin > 1.0:
        return "FAIL"
    return "ok"


def summarize_result(bot: BotModel, result: DamageResult) -> list[str]:
    ps_map = {ps.part_index: ps for ps in result.part_stress}
    failing = result.parts_that_fail()
    frac = [ps.part_index for ps in result.part_stress if ps.fractures]

    out: list[str] = []
    if frac:
        nms = ", ".join(bot.parts[i].name for i in frac)
        out.append(f"{len(frac)} part(s) predicted to FRACTURE: {nms}")
    if failing:
        nms = ", ".join(bot.parts[i].name for i in failing)
        out.append(f"{len(failing)} part(s) predicted to yield: {nms}")
    if not failing and not frac:
        out.append("No part exceeded its material yield.")
    out.append("")

    for p in bot.parts:
        ps = ps_map.get(p.index)  #none if part never got hit
        mrg = result.part_max_margin.get(p.index, 0.0)
        if ps is not None:
            label = verdict_label(ps, mrg)
            tag = "" if label == "ok" else f"  {label}"
            out.append(
                f"{p.name}: margin {mrg:.2f} "
                f"[{ps.governing_mode}, t={ps.thickness_used * 1e3:.1f} mm]{tag}")
        else:
            out.append(f"{p.name}: max margin {mrg:.2f}"
                         + ("  FAIL" if mrg >= 1.0 else ""))
    return out
