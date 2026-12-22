# ADR 0003 — P3: second solver, post-processing, margins (Proposed)

Date: 2026-11-21

## Context
G3 asks that one gusset script runs unchanged on a Nastran-family solver and on CalculiX, that NAFEMS
benchmarks pass on both, and that the margin-of-safety report is usable in a review package.

## Decisions

1. **Couplings are written as explicit MPCs** (`*EQUATION`), not CalculiX `*RIGID BODY`/`*DISTRIBUTING
   COUPLING`. RBE2: `u_i - u_ref + [r_i]x θ = 0`; RBE3: the Nastran RBE3 kinematic definition with
   `S = Σ w_i(|r|²I − r rᵀ)`. Rotations of a reference point live on an auxiliary rotation node. Reason:
   identical formulation on both solvers → results agree to ~1e-8, so differences mean a bug, not a
   formulation choice.
2. **Reactions are true reactions on every solver.** CalculiX `RF` is the internal force; at constrained
   nodes gusset subtracts the external load applied there (nodal/pressure loads and the consistent gravity
   share, `fem/body.py`). Reaction fields are restricted to constrained nodes for all solvers.
3. **Rotations at solid-only nodes are zeroed** for every solver (MYSTRAN reports RBE2-dependent rotations
   on solid grids). Results must not depend on the solver's DOF bookkeeping.
4. **Shells on CalculiX use `OUTPUT=2D`**: displacements and reactions on the shell nodes are exact;
   stresses are mid-surface only. `validate()` warns; result metadata says so. Through-thickness shell
   stresses are a later item (gusset recovery or `OUTPUT=3D` mapping).
5. **`stress_nodal` is the best nodal stress each solver can give**, labelled with its source:
   MYSTRAN → gusset recovery from displacements (MYSTRAN's own CTETRA(10) corner stresses are wrong);
   CalculiX → CalculiX's nodal stress (extrapolated + averaged; recovering from its 6-digit FRD
   displacements is noisy on slender parts). For tet10 both are the same linear field per element, so
   margins agree between solvers (LE10 −5.386 vs −5.380 MPa).
6. **Margins**: `MoS = allowable / (FOS · Π factors · applied) − 1` per check and load case, with the
   governing case, node and location; singular regions excluded by selection + distance, and the count of
   excluded nodes is always reported. Allowables come from the material card (`yield_strength`,
   `ultimate_strength`) or a stated value. The report is one self-contained HTML file (print to PDF);
   CSV/Markdown tables for pasting into a document.
7. **Curved-element validity is checked by gusset**, not left to the solver (MYSTRAN rejects, CalculiX
   silently integrates). gmsh: high-order optimiser when `minSJ < 0.1`; badly parametrised surfaces
   re-meshed with MeshAdapt; core: straighten what still folds; `validate()` errors on what remains.
8. **Every solution is checked before it is returned** (`fem/checks.py`): force and moment equilibrium of
   the reactions against all applied loads incl. consistent gravity (fail > 1e-3, warn > 1e-5), and six
   rigid-body modes for free-free modal steps, and displacements larger than the model (a mechanism, even
   where moment reactions are unknown). Known solver traps are refused by `validate()` instead of
   returning wrong numbers: MYSTRAN free-free modal and RBE3 with partial reference DOFs off the centroid;
   CalculiX rigid couplings on (nearly) straight shell nodes — CalculiX ties only shell translations,
   so the weakest second moment of the coupled nodes must be ≥ 10 % of the strongest — nodes shared by
   shells and solids, (until round 18, ADR 0004 item 142) point masses on RBE3 references, shell models
   whose steps use different constraint
   sets; on every solver, loads or masses on reference DOFs no coupling connects. Constraints common to
   all steps are written at model level for CalculiX.
   Margins evaluate every (node, material) pair with that material's own (unaveraged element-node)
   stress, so a check across a bonded interface is never averaged across materials.
9. **NAFEMS FV52**: run as specified (uz on the bottom edges, 3 rigid modes) the converged solid sits
   2–4 % below the published thick-plate values on both solvers (vendor manuals report −2.8…−3.0 %);
   the in-plane mode matches to 0.01 %. Accuracy is gated on a hard-simple-support variant, which
   reproduces the flexural values to 0.2–0.75 %. Both are in the G3 suite.

## Consequences
- Nastran and CalculiX results can be compared with `post.compare()` to ~1e-5 or better; any larger
  difference is a defect to investigate.
- CalculiX limitations recorded in `backends/capabilities.py`: shell stresses mid-surface only (isotropic
  rotary inertia only until round 18, ADR 0004 item 143).
