# ADR 0002 — P1/P2 decisions

Status: **Accepted (implementer)**, open to owner override. Date: 2026-11-20

1. **Selections carry recipes.** Every query result records how it was made (JSON). Recipes replay on a
   new CAD revision and render back to code (pick-to-code). Literal ids are allowed but are mapped
   geometrically across revisions and flagged when they can't be.
2. **Revision replay is the CAD-update model.** `replace_geometry` re-imports, replays the geometry-operation
   log and re-resolves patches, domains, named sets and attribute assignments *in script order* at the stage
   where they were defined. Survive = the query agrees with the geometric correspondence; otherwise flag.
   Transactional, with `dry_run`. Matching tolerances scale with each feature, never with the whole part;
   ties are refused rather than guessed.
3. **Split/merge with identical surface coverage is not a flag** — it is an info note visible in
   `check()` and in the revision report.
4. **Neutral FE vocabulary with Nastran aliases:** `rigid_coupling`/`distributing_coupling` (= `rbe2`/`rbe3`),
   `fix` (= `spc`), dofs as `"xyz"`, `"all"` or `"123456"`. RBE3 reference DOFs default to all six.
5. **Stresses are recovered by gusset** from displacements (σ = D·B·u at element nodes, nodal averaging), so
   stress post-processing is identical across solvers. Solver-written stresses are kept alongside.
   Trigger: MYSTRAN's CTETRA(10) corner stresses were wrong for nodal use (NAFEMS LE10 −2.4 vs −5.38 MPa).
6. **MYSTRAN is the test solver** (open source, Nastran input). Dialect differences live in the capability
   matrix: no PLOAD4 on solid faces (consistent nodal forces instead), one SPC set per run.
7. **Varying (Field) pressure is always written as consistent nodal forces**, uniform pressure as PLOAD4 where
   the dialect supports it — every dialect then gets an identical load.
8. **gmsh runs in a worker subprocess** (`python -I -m gusset_gmsh._worker`): crash/timeout safe, no option
   leakage, and user scripts need no `__main__` guard.
