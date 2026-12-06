# Damage model: assumptions, scope & limitations

Combat Robot Stress-Test Gauntlet predicts an **absolute** per-part failure margin — read it as a
yield/fracture prediction, not merely a ranking — to help you reason about material
and geometry choices. It is a *hybrid* tool: rigid-body physics for the motion,
classical mechanics of materials for the stress. It is hand-calc grade, **not** a
finite-element or certification-grade analysis. Read this before trusting a number.

## What the model computes

For every contact recorded during the stress battery, two per-face fields are
accumulated over the whole run:

1. **Impact energy (J)** — `work = normal_force × closing_speed × dt`, spread over
   nearby faces with a conserved Gaussian (the weights sum to 1, so total energy
   is preserved; see `tests/validation/test_energy_conservation.py`).
2. **Failure margin** — `governing_stress / yield_strength`, the larger of two
   physically distinct drivers (`damage/structural.py`); a margin ≥ 1 means the
   material is predicted to yield:
   - **Contact:** the Hertzian peak pressure `p0 = (6 F E*² / (π³ R²))^(1/3)`
     (validated in `tests/validation/test_hertzian.py`) taken to its **subsurface
     von Mises peak** `σ_vm,max = 0.62·p0`. First yield in contact is subsurface, so
     it occurs at `p0 ≈ 1.60·yield`, not at `p0 = yield`.
   - **Structural:** the impact also **bends** the part — `σ_b = 6·b·F·L/(w·t²)` for
     a plate of thickness `t`, width `w`, span `L` — and **crushes** it — `σ_m = F/A`.

   The margin is read at the **true contact point** with the un-attenuated stress,
   so it is independent of the heatmap-spread constants (see `uncertainty.md`). A
   separate **fracture** flag trips when the governing stress exceeds the ultimate
   strength.

## Key assumptions

- **Absolute, but first-order.** Margins are calibrated to first yield (and the
  fracture flag to ultimate strength), so they read as predictions — but they come
  from closed-form hand calculations, not a full-field solve. Treat them as a
  conservative engineering screen, not a certification.
- **Combined-curvature contact.** The contact radius combines the struck part's
  local curvature with the *indenter*: the opponent weapon is a sharp striker
  (`weapon_tip_radius_m`, default 4 mm), the arena floor/wall near-flat, via
  `1/R_eff = 1/R_indenter + 1/R_surface`. A flat plate struck by a sharp weapon now
  reads its true high contact stress instead of looking artificially safe.
- **Beam/plate structural model.** Each part is reduced to an oriented rectangular
  section (thickness = its thinnest principal extent, found by PCA) and loaded as a
  simply-supported beam (`M = bc·F·L`, `bc = 0.25`, configurable). Bending is applied
  **only** to genuinely beam-like parts — slender (`L/t ≥ 8`) and not a sub-millimetre
  shell/sliver; stubby, blocky, or shell parts are governed by contact and membrane
  stress instead, so a thick block never reports an impossible bending stress. A brace
  *relieves* the bending of the parts it bridges (its own margin still comes from the
  contacts it takes). Real parts are not ideal beams; treat this as a conservative
  first-order screen.
- **Effective modulus.** `1/E* = (1−ν²)/E_bot + (1−ν²)/E_other` with Poisson's
  ratio ν = 0.3 for both bodies. The opponent weapon and unmaterialed surfaces are
  treated as steel (`opponent_modulus_pa = 200 GPa`).
- **Convex-hull collision.** MuJoCo collides each part as its convex hull, so
  concavities don't catch and interlock; degenerate slivers are padded to a tiny
  tetrahedron so the solver accepts them.
- **Heatmap spread is appearance only.** The Gaussian blob sizes (`sigma_*`
  constants) control how the rendered hotspot *looks*; the failure verdict is read
  from the un-attenuated stress at the true contact point, so tuning the sigmas
  never changes whether a part is reported as failing (proven in
  `tests/validation/test_true_peak.py`).
- **Deterministic & seeded.** The stress battery is fully seeded, so a given bot +
  class + seed always produces the same numbers (pinned by the golden baseline).

## Valid input ranges

Enforced at the boundary (`gauntlet/validation.py`):

- **Mesh:** finite vertices, ≥ 1 face, bounding box within `[1 µm, 1 km]` after
  scaling. Outside this is treated as a units mistake.
- **Scale:** finite and strictly positive.
- **Mass:** finite and non-negative.
- **Run params:** `n_trials` and `fps` integers in `[1, 1000]`.

Geometry is SI metres throughout; an STL exported in millimetres needs
`scale_to_m = 0.001`.

## Not captured (do not rely on the model for these)

- Fatigue / repeated-load failure, crack growth, or fracture mechanics.
- Plastic deformation and energy absorbed by permanent bending (only the *onset*
  of yield is flagged).
- Fastener / joint / weld failure and load paths through them.
- Strain-rate, thermal, or material-nonlinearity effects.
- Dynamic stress-wave propagation through the structure.
- Anisotropic materials (composites are treated with isotropic properties).

## Tuning constants

Every constant above lives on typed dataclasses in
[`gauntlet/config.py`](../gauntlet/config.py) with documented defaults,
overridable via a TOML file (`load_config`). Their influence on the verdict is
quantified in [uncertainty.md](uncertainty.md).

## Material data sources

Every preset in [`data/materials.json`](../data/materials.json) carries a
`source` (the datasheet the numbers came from) and a `note` (condition and
caveats). Hover a material in the picker to see both. Values are typical or
minimum datasheet values, not design allowables.

| Material | Yield / UTS (MPa) | E (GPa) | Source |
|---|---|---|---|
| Aluminum 6061-T6 | 276 / 310 | 68.9 | ASM Aerospace Specification Metals (MatWeb MA6061T6) |
| Aluminum 7075-T6 | 503 / 572 | 71.7 | ASM Aerospace Specification Metals (MatWeb MA7075T6) |
| Aluminum 5052-H32 | 193 / 228 | 70.3 | ASM Aerospace Specification Metals (MatWeb MA5052H32) |
| Mild Steel (A36) | 250 / 400 | 200 | ASTM A36 minimums via SSAB |
| 4140 Steel (Q&T) | 740 / 930 | 205 | voestalpine 4140 Q&T supply sheet (10-100 mm) |
| 4140 Steel (normalized) | 655 / 1020 | 205 | MatWeb "AISI 4140, normalized 870C" (Elgin copy) |
| S7 Tool Steel (55 HRC) | 2034 / 2034 | 200 | Ellwood ExELL S-7 (compressive yield, see below) |
| AR500 Steel | 1289 / 1703 | 200 | Chapel Steel AR500F typicals |
| Titanium Ti-6Al-4V | 880 / 950 | 113.8 | ASM Aerospace Specification Metals, Grade 5 annealed |
| UHMW-PE | 21.0 / 40.0 | 0.83 | Protolabs UHMW-PE sheet |
| HDPE | 28.3 / 28.3 | 1.76 | Protolabs (King KPC HDPE) sheet |
| Polycarbonate (Lexan) | 62.1 / 65.5 | 2.38 | SABIC Lexan 9034 sheet datasheet |
| Nylon 6/6 | 82.7 / 82.7 | 2.93 | Mitsubishi Chemical Nylon 101 |
| TPU (95A) | 23.7 / 23.7 | 0.067 | UltiMaker TPU 95A TDS v2.01 (printed XY) |
| PLA (printed) | 51 / 51 | 2.3 | Prusament PLA TDS (printed horizontal) |
| PETG (printed) | 47 / 47 | 1.5 | Prusament PETG TDS (printed horizontal) |
| Carbon Fiber (quasi-iso) | 600 / 600 | 70 | typical value, no single datasheet |

Caveats worth knowing:

- **4140 (Q&T)** used to hold 655 / 1020 MPa, which are MatWeb's *normalized*
  4140 numbers. Those now live under "4140 Steel (normalized)"; the Q&T entry
  uses the quenched-and-tempered supply condition.
- **S7** has no published tensile data in the sheets checked, so both yield and
  ultimate use the 55 HRC compressive yield (295 ksi). Treat S7 margins as
  optimistic.
- **3D-printed plastics** are much weaker across layers: TPU breaks at 6.4 MPa
  and PETG yields at 30 MPa in the Z direction. The presets use the in-plane
  (horizontal / XY) numbers.
- Where a sheet gives one tensile value (HDPE, Nylon 6/6, the printed plastics),
  ultimate is set equal to yield.
- MatWeb itself could not be read directly when these were checked (it blocks
  automated access), so the ASM numbers come from ASM's own PDF datasheets.
