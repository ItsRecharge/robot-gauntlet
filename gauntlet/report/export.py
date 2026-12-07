from __future__ import annotations

import os
from datetime import datetime

from gauntlet import viz
from gauntlet.damage.model import DamageResult
from gauntlet.materials.assign import WeightClass, validate_weight_class
from gauntlet.mesh.segment import BotModel
from gauntlet.report.verdict import verdict_label
from gauntlet.sim.recorder import SimTrace


def _worst_contacts(trace: SimTrace, n: int = 8):
    return sorted(trace.contacts, key=lambda c: abs(c.normal_force), reverse=True)[:n]



def export_report(
    bot: BotModel,
    result: DamageResult,
    weight_class: WeightClass,
    out_dir: str,
    trace: SimTrace | None = None,
) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    energy_png = viz.render_heatmap_png(bot, result, "energy", os.path.join(out_dir, "heatmap_energy.png"))
    failure_png = viz.render_heatmap_png(bot, result, "failure", os.path.join(out_dir, "heatmap_failure.png"))

    total_mass = bot.total_mass()
    com = bot.center_of_mass()
    check = validate_weight_class(total_mass, weight_class)  # recheck here, the ui one can be stale


    md: list[str] = []
    md.append(f"# Combat Robot Stress-Test Gauntlet Damage Report — {weight_class.name}")
    md.append("")
    md.append(f"_Generated {datetime.now():%Y-%m-%d %H:%M}_")
    md.append("")
    md.append("## Bot summary")
    md.append("")

    md.append(f"- **Total mass:** {total_mass:.3f} kg ({total_mass / 0.45359237:.2f} lb)")
    md.append(f"- **Centre of mass:** ({com[0]:.3f}, {com[1]:.3f}, {com[2]:.3f}) m")
    status = "within limit" if check.ok else "OVER WEIGHT"
    md.append(f"- **Weight class:** {status} — {check.message}")
    md.append(f"- **Parts:** {len(bot.parts)}")
    md.append("")

    md.append("## Per-part damage")
    md.append("")
    md.append("Margin is the absolute governing stress over yield (≥ 1 yields); "
                 "the mode says whether contact, bending or membrane stress drives it.")

    md.append("")
    md.append("| # | Part | Material | Brace | Mass (kg) | Margin | Mode | Thickness (mm) | Verdict | Impact energy (J) |")
    md.append("|---|------|----------|-------|-----------|--------|------|----------------|---------|-------------------|")
    ps_map = {ps.part_index: ps for ps in result.part_stress}
    for p in bot.parts:
        margin = result.part_max_margin.get(p.index, 0.0)
        energy = result.part_total_energy.get(p.index, 0.0)
        ps = ps_map.get(p.index)
        verdict = verdict_label(ps, margin)
        mode = ps.governing_mode if ps is not None else "—"
        thk = f"{ps.thickness_used * 1e3:.1f}" if ps is not None else "—"
        mat = p.material.name if p.material else "—"
        md.append(
            f"| {p.index} | {p.name} | {mat} | {'yes' if p.is_brace else ''} | "
            f"{p.mass_kg:.3f} | {margin:.2f} | {mode} | {thk} | {verdict} | {energy:.2f} |"
        )
    md.append("")


    failing = result.parts_that_fail()
    fracturing = [ps.part_index for ps in result.part_stress if ps.fractures]
    md.append("## Verdict")
    md.append("")
    if fracturing:
        nms = ", ".join(bot.parts[i].name for i in fracturing)
        md.append(f"**{len(fracturing)} part(s) predicted to fracture:** {nms}.")
    if failing:
        nms = ", ".join(bot.parts[i].name for i in failing)

        md.append(f"**{len(failing)} part(s) predicted to yield:** {nms}.")
        md.append("Consider a stronger material, thicker section, or added bracing there.")
    if not failing and not fracturing:
        md.append("No part exceeded its material yield in this battery.")
    md.append("")


    if trace is not None:
        md.append("## Worst impacts")
        md.append("")
        md.append("| Event | Part | Normal force (N) | Impact angle (deg) | Hit |")
        md.append("|-------|------|------------------|--------------------|-----|")
        for c in _worst_contacts(trace):  # for c in trace.contacts[:8]:
            md.append(
                f"| {c.event} | {bot.parts[c.part_index].name} | "
                f"{abs(c.normal_force):.0f} | {c.impact_angle_deg:.0f} | {c.other} |"
            )
        md.append("")

    md.append("## Heatmaps")
    md.append("")
    md.append("![Failure margin](heatmap_failure.png)")
    md.append("")
    md.append("![Impact energy](heatmap_energy.png)")
    md.append("")
    md.append("---")
    md.append("_Analytic absolute model: subsurface von-Mises contact yield "
                 "(first yield at p0 ~ 1.6x yield) + beam/plate bending and membrane "
                 "stress + brace load-sharing. Hand-calc grade, not FEA. See "
                 "docs/model_assumptions.md._")



    rpt_path = os.path.join(out_dir, "report.md")
    with open(rpt_path, "w", encoding="utf-8") as f:  #utf8 bc of the dashes
        f.write("\n".join(md))

    return {"report": rpt_path, "energy_png": energy_png, "failure_png": failure_png}
