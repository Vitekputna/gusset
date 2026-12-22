# Build status

Updated 2026-11-26. Phases follow `claude/build-plan.md` (project doc). Every feature was reviewed by an
independent agent on its own generated parts; findings were fixed and locked in with regression tests
(`tests/test_*_review_fixes.py`) before moving on.

## Gates

| Gate | Criterion | Status |
|---|---|---|
| G0 | STEP → gmsh mesh → view; CI green; mock workflow reviewed; licence chosen | **Pass (technical)**. Licence ADR still *Proposed* (owner to confirm); CI config written but never run (repo not on GitHub yet) — local suite green |
| G1 | 3 parts fully patched by script; CAD revision → survive or flag; select/grow on 5k faces < 1 s | **Conditional pass (7/10) → conditions fixed.** 0 silent-wrong in the reviewer's final 37 scenarios / 346 entities after the fixes; queries 17–120 ms on 5006 faces (index build 3.2 s once per revision) |
| G2 | Past Femap model rebuilt by script, ≤1 % disp/freq, 1–2 % stress | **Ready to run, needs a Femap model.** Without Femap: cantilever 0.8 % (Timoshenko), f1 0.3 %, NAFEMS LE10 σyy −5.3797 vs −5.38 MPa, Lamé σθ −0.14 %, Kirsch +0.2 %, free-free and tip-mass frequencies equal to CalculiX |
| G3 | Same script on Nastran and CalculiX; NAFEMS set passes on both; MoS report usable in a review package | **Pass** — third review: conditional pass 7.5/10 with one condition (shallow curved shell-edge RBE2 on CalculiX), fixed afterwards with a regression test (not re-reviewed). NAFEMS LE1, LE10, FV52 (as specified + hard-SS), FV16 on both solvers; FV12 on CalculiX (refused on MYSTRAN, which cannot do free-free). Solver-to-solver ≤ 1e-3 on solids. Table: `docs/g3_nafems.md` (from `examples/g3_nafems.py`) |
| G4 | Real part defeatured to mesh-ready without Femap; midsurface shell model of a plate part within ~5 % of solid (stiffness, first modes) | **Pass** (re-review 8/10 by area). `machined_bracket` (counterbored, drilled, countersunk, chamfered holes, fillets, a 0.05 mm step) goes `mesh_blockers` → defeature → clean tet10 mesh. Shell vs solid, CalculiX: L-bracket tip stiffness −4.4 %, modes 1–4 within 3.4 %; reviewer's ribbed plate: stiffness ≤ 1.5 % (Fz), 5.3 % (Fy, RBE3) / 0.1 % (rigid), modes 1–3 within 3.4 %, modes 4–6 −5.5…−6.3 % (rib-junction idealisation), mass +2.3 % |

## What exists

- **core**: OCP geometry wrapper (STEP/BREP, 1-based IDs, face/edge tables, tessellation-free interior points),
  adjacency graph with dihedral angles/convexity (non-manifold aware), query selections with replayable recipes,
  patches/domains with `check()`, operation history (modified/generated/deleted maps), washers, pads, heal
  (sew → solid, keeps patch boundaries), glue (conformal multi-solid), transactional CAD revision replay,
  mesh SoA (VTK order), sets, coordinate systems (Nastran chains), units (pint, offset temperatures, rpm),
  fields, materials, HDF5 native format (atomic, persists patches/ops/stages).
- **gusset-gmsh** (GPL plugin): runs in a worker subprocess (crash/timeout safe, no `__main__` guard needed);
  core-side entity matcher handles degenerated edges.
- **fem**: neutral problem (sections, RBE2/RBE3, masses, fixes, force/moment/pressure/Field pressure/gravity,
  static + modal), consistent isoparametric surface loads, `validate()`.
- **backends/nastran**: strict writer (MSC/NX/MYSTRAN dialects, PLOAD4 or nodal forces), runner, OP2 → Fields.
- **backends/calculix**: writer (couplings as explicit MPCs identical to the Nastran RBE2/RBE3 definition,
  rotation nodes for reference points, point masses with gravity, shells with `OUTPUT=2D`), runner, FRD/.dat
  reader, true reactions (incl. loads on constrained nodes, RBE2 references, RBE3 spiders).
- **solution checks on every run, both solvers**: force + moment equilibrium (incl. consistent gravity),
  six rigid-body modes for free-free; `results.meta` carries solver/version/deck hashes.
- **post**: stress recovery (tet4/tet10, patch-test exact), principal/von Mises/Tresca, envelopes, `compare()`
  between result sets (NaN = unknown, never "agrees"), margins of safety per (node, material) with each
  material's own unaveraged stress at interfaces, factor breakdown, singularity exclusion with the excluded
  peak reported; self-contained HTML review report (traceability + sign-off, model/BC/load definition with
  patch names, mass/CG/inertia, equilibrium, modes, margins, two-view figures); CSV/Markdown tables.
- **mesh validity**: curved quadratic elements checked by Jacobian sampling (gmsh high-order optimiser,
  MeshAdapt re-mesh of badly parametrised faces, straightening as last resort); exact mass/CG/inertia.
- **validate()** catches before the solver: missing material data, empty regions, unconstrained statics (RBE2
  no longer hides it), loads/masses on unconnected reference DOFs, fixes on RBE3 references or RBE2
  dependents, overlapping RBE2s, floating masses, dialect limits, and every solver set-up the reviews found
  to give wrong numbers silently (MYSTRAN free-free / RBE3 offsets; CalculiX shell-edge RBE2, shell/solid
  shared nodes, shell steps with different constraints). After the solve, every run
  is checked for equilibrium, rigid-mode count and mechanism-size displacements.
- **geometry editing (P4)**: `geo.features` recognisers — holes (through/blind, counterbore, countersink,
  drill point, ball/filleted bottoms, grooves, inclined entries), fillet chains (cylinder/torus/sphere),
  chamfers (planar and conical), steps, slivers, short edges, small faces, `mesh_blockers(size)`; every
  result is a replayable selection. `m.defeature`, `m.fill_holes`, `m.resize_holes` (all-or-nothing, patches
  follow, replayed on CAD revisions); mesh-level virtual topology `mesh_geometry(merge=[...])`;
  `m.midsurface()` → shell `Model` with thickness per face, conformal L/T/cross/box junctions, cylindrical
  walls and bends, `map()` from solid faces to mid faces/edges; RBE3 edge weights = length × thickness.
- **P4+ (engineer audit, two re-reviews)**: linear-time removal of island features (holes, bosses,
  pockets, slots), straight fillets between planes and new bores (volume-checked, rotation-proof),
  box-local OCC for many separate blends, OCC on a reduced body for the rest, imprints restored after
  OCC unification; KD-tree/sweep pair search, batched midsurface trimming, KD-tree `mid.map()`.
  `m.make_mesh_ready(size)` (rule set, one replayable step; keeps patch and patch-rim features; warns on
  volume change, concave fillets, unit slips) + `mesh_geometry(merge="auto")` (never over sharp edges,
  retried without merging); `on_patch=` / `dry_run=` (preview marks what goes) on every op, patch area
  changes reported; unit-aware, strictly validated finders; `slots()`, `notches()`, `holes_at()`; drawing
  callouts and hole charts (drill segments merged, entry point, axis, depth from the entry plane);
  refusals name the obstacle; `mid.map()` oriented, `mid.report`, patches carried, `Problem.to_shells(mid)`
  (resultants kept, side pressure refused, `match_mass`); `Model.to_script()`; `gusset.batch.run()` (fresh
  process per part, timeout, ok/warn/failed/timeout, unique folders); timed logging under `gusset.ops`;
  revision replay hints `transform=`, gone features make patches `lost`, protecting patches lost →
  refused unless `allow_lost=True`; moved-vs-gone judged by the recorded feature's own size, the same
  in replays and generated scripts (single features as `feature_at`, gone/resized → `RevisionWarning`,
  batch `warn`); `holes.drillings` (blind cross-drills as one); batch parts time out after 1 h by
  default (whole process group); OCC defeaturing time-boxed; `mesh_geometry(min_per_circle=6)`;
  rigidly moved revisions replayed with the transform found.
  Guide: `docs/geometry_prep.md`.
  Timings (2 shared cores): 1000-hole plate — recognise 0.8 s, fill 0.1 s, resize 1.0 s, corner fillets
  1.4 s, midsurface 2.0 s, map 0.13 s; 2500-hole perforated plate — fill 0.3 s, resize 2.9 s, midsurface
  7.9 s; 300-rib panel — 600 root fillets 4 s; 30 ribs with end blends — 2.1 s (rotated ~4 s);
  4800-hole plate, every third hole — fill 0.9 s, resize 7.2 s; 2400 mixed holes — resize 800 4.0 s,
  same-part replay 18 s.
- **viz**: debug viewer, pick-to-code (`PickSession`, `pick()`).

## Review log

| Feature | Score | Main findings | Fixed |
|---|---|---|---|
| P0 foundations | 5.5/10, G0 conditional | degenerated edges unmeshable (spheres, cones, domes); `1/degC` wrong ×274; stale mesh on re-import; touching solids disconnected; gmsh segfault kills Python; options leak; non-atomic save; BREP bloat | all, with tests |
| P1 selection | 6/10 | `where()` tolerances ×1000 off; non-manifold edges invisible; `to_code()` not exact; `similar()` too weak; bad args silently ignored | all, with tests |
| P1 patches/history/imprints | 4/10, **G1 FAIL** | silent wrong results on revision swap (body reorder, split faces, sets/attrs); washer/pad misclassification; heal undid imprints; sew lost history; non-transactional replay | all, with tests |
| G1 re-check #1 | 4/10, FAIL | heal lost attribute boundaries during replay; part-size tolerances swapped small bodies / jumped to nearby holes; `move=True` replay crash; sets/attributes not re-queried | all, with tests |
| G1 re-check #2 | 7/10, conditional pass | replay order (sets/attrs vs patches); attribute values stringified on save; `m.sets[...] =` bypassed recording | all three conditions, with tests |
| P2 FEM → Nastran | 6.5/10, G2 not ready | numbers accurate, but: RBE3 default dropped moments/rotary inertia; multi-step static failed on MYSTRAN; unsupported structures passed validation; floating masses dropped; Field pressure averaged on PLOAD4 | all, with tests (moment on RBE3 now 0.3 % from theory; inertia restored f1 38.9→36.3 Hz) |
| P3 CalculiX + post + MoS | solids 9/10, shells 2/10, margins 5/10, edge cases 4/10 — **G3 FAIL** | CalculiX: shell rotational fixes dropped (clamp → hinge), reactions missed RBE3-carried load into a clamp, shell rotations silently 0, noisy stresses from 6-digit FRD; MYSTRAN: free-free modes wrong, RBE3 `dofs="123"` offset moment dropped; margins: one allowable for mixed materials, `+nan` on empty table, 4e297 imbalance on pure moment; report lacked traceability, BC/load definition, factor breakdown | all, with tests (`test_p3_review_fixes.py`); post-run equilibrium/rigid-mode checks added; FV16/FV12 shell benchmarks added |
| G3 re-check #1 | 6/10, conditional pass (solids only) | all 11 P3 defects fixed; new: CalculiX RBE2 on a straight shell edge cannot carry the edge rotation; shell+solid shared nodes give wrong stress/reactions; point mass on an RBE3 reference crashes CalculiX; nodal stress averaged across materials at interfaces (unconservative); NaN hidden by `compare()`; moments checked about the global origin; report lacked patch names | refused by `validate()` where CalculiX cannot do it (edge RBE2 rotations, shell/solid shared nodes, mass on RBE3 reference, shell steps with different constraints); unaveraged element-node stresses on both solvers, margins per (node, material); NaN = unknown everywhere; moments about the model centre; patch/set names in the report |
| G3 re-check #2 | 7.5/10, conditional pass | all re-check #1 conditions fixed or refused before solving; per-material margins within 0.1 % of hand values on both solvers (3 bonded materials); open: CalculiX RBE2 on a *slightly curved* shell edge (1 mm sag: rotation 3.2× MYSTRAN, only a warning); minor: hex/wedge interfaces on CalculiX fall back to averaged stress (noted), raw "OP2 empty" error when MYSTRAN runs out of memory, report wording | refused when the coupled nodes' weakest second moment is < 10 % of the strongest (sag-parametrised test: 0.5/1/2 mm refused, 10 mm accepted, ry within 1 %); clear "no results — possibly out of memory" error; report wording, validate warnings in the report, round-off in locations |
| P4 geometry editing | recognition 6, ops 7, virtual topology 5, midsurface 8 — G4 conditional | blind holes with filleted/ball bottoms reported as through; edge loads mapped to shells ignored thickness (Fy +15 %); negative OCC cone angles crashed resize; non-plate chunk dropped without warning; merge groups unchecked (mesh crack); 360° torus fillets, boss chamfers missed; groove taken for a counterbore; single features not replayable | all, with tests (`test_p4_review_fixes.py`) |
| G4 re-check | recognition 8, ops 7, virtual topology 8, midsurface 8.5 — **G4 pass** | replay of picked/carried hole ids could silently skip a moved hole; flat-floor resize moved the floor; second counterbore not listed; inclined-entry depths +0.9 % | holes re-found by recorded position on replay (or refused); floor kept; `counterbores` list; depths from sampled edges (−0.05 %) |
| P4 engineer audit | ease of use 6, scalability 3.5, automation 5 | feature removal O(n²) in OCC (100 holes 45 s, 2500 ≈ 8 h); recognition and midsurface O(n²); shell pressure sign flipped through `map()`; finders ignored units; patches emptied silently; no one-call prep, hole table, dry run, solid→shell converter, batch, logging, slots/notches; bad arguments accepted | all (P4+, ADR 0004 items 7–15, `test_p4_plus.py`); 1000 holes fill 0.1 s, perforated plate midsurface 9.5 s, shell tip displacement −0.1 % of solid with the right sign |
| P4+ re-review | ease of use 7, scalability 7, automation 6.5, correctness 6.5 | fast paths matched OCC on 40+ adversarial cases; but SI midsurface scaled twice; `merge="auto"` folded faces over sharp edges (gmsh hang); rim patches not protected; `to_shells` dropped side pressure / inflated it +6.4 %; fast paths lost on rotated parts; `map()` O(n²); batch folder collisions, lost patch counted ok; bad args; hole chart; messages | all, with tests (`test_p4_rereview_fixes.py`) |
| P4+ verification | ease of use 8.5, scalability 8, automation 8.5, correctness 8.5 | all earlier items confirmed; left: patch on a gone hole re-pointed to a unique neighbour; straight fillets quadratic with shared end faces; boxed OCC not on rotated parts; replay continued after a protecting patch was lost; scripts kept picked ids; resultant note silent on the moment; stderr noise, long repr, invisible tiny features in preview, `size=inf` | all, with tests; 300-rib panel 4 s (n^1.0), rotated end-blend panel boxed |
| P4+ final verification | ease of use 9.5, scalability 9, automation 9.5, correctness 9.5 | left: script and replay disagreed on a deleted picked hole (skip vs raise); "gone" limit taken from the matched hole's size; hole count (segments) ≠ chart rows; one connected blend network fell back to whole-part OCC; no default timeout for unattended batches | all (ADR 0004 items 20–23, `test_p4_final_fixes.py`): one `match_feature` rule everywhere, `holes.drillings`, single-region boxed path on big parts (967 faces 4.9 s vs 9.4 s), batch `timeout="auto"` = 1 h/part |
| P4 second final review | ease of use 9, scalability 7.5, automation 7.5, correctness 9 | ~30 adversarial cases equal to OCC; but scripts crashed on single-feature patches; editing a third of the holes ~n² (4800: 19 s fill / 91 s resize); a Ø3 taken for a deleted Ø10; batch `ok` on skipped holes, mesher left running after a timeout; Ø2.5 bores failed gmsh after one-call prep; OCC looped > 8 min on a filleted pocket; single-region boxing slower on a small ring; CalculiX shell reactions wrong on a 3D-tilted plate; blind cross-drill charted as 3; `"0.354 in"` found nothing; rotated revision flagged `changed` | all (ADR 0004 items 24–32, `test_p4_final2_fixes.py`): `feature_at` in scripts, size identity, linear partial edits (0.9 s / 7 s), `RevisionWarning` → batch `warn`, process-group kill, `min_per_circle`, time-boxed OCC (refused with the faces named), CalculiX tilted-clamp Fz reported unknown instead of failing the run, drillings, drawing tolerance + unit-slip hints, automatic rigid-move replay |
| P4 third final review | ease of use 8, scalability 6.5, automation 7, correctness 8.5 | stricter reviewer, before the box rescale: OCC time box killed legitimate runs and the fallback went one by one (~105 min on a 20 x 20 waffle); coaxial holes merged across material/air (`through=True` lost a hole); `min_per_circle` blew meshes up 23x; scripts ignored rigid moves; symmetric / moved-and-edited parts unhandled; a lost patch that kept nothing failed the replay; thicker plate lost its through holes; rounded hole entries refused | all (ADR 0004 items 33–40, `test_p4_final3_fixes.py`): tiled defeaturing (waffle 20 x 20: 443 → 59 s), box ∝ faces × removed, halving fallback, coaxial join through a bore only, graded local sizes (627k → 76k tets), `recorded_frame` in scripts, placement ranking + symmetric hints, `kept_by`, axis-distance matching, entry rounds |
| P4 fourth final review | ease of use 7.5, scalability 6, automation 6, correctness 8 | 28 OCC comparisons identical; but: square/round parts moved not recognised; OCC box unbounded on big parts (looping ring > 25 min); rotated waffle boxed, 9.5x slower; gone picked hole aborted the replay; near-symmetric moved+edited parts in scripts; picked washer ring became the plate face; mesh not replayed/scripted; cross bore between blind holes joined them; counterbores with edge breaks misread; single Feature rejected; chamfer legs; orphaned OCC worker | all but STEP import speed (ADR 0004 items 41–48, `test_p4_final4_fixes.py`) |
| P4 fifth final review | ease of use 7.5, scalability 6.5, automation 6, correctness 7.5 | scripts kept picked face ids (wrong face on a file with another face order); a bore on a thicker plate lost; gone picks aborted keep/washers/local sizes; moved + thicker / longer parts not found, a shifted hole pattern taken for a move; touching unglued solids meshed silently; countersinks not filterable; looping ring 371 s; STEP import slow; B-spline recognition and sheet-metal bends (left out by decision) | all but the two left out (ADR 0004 items 49–59, `test_p4_final5_fixes.py`): picks by position, merge+area rule, skip-gone everywhere, hull/support placement ranking, filters only make the pick, end faces follow a longer part, countersink seats, touching-solid warning, network-split fallback (190 s), STEP cache (18 → 0.5 s) |
| P4 sixth final review | ease of use 7.5, scalability 8, automation 6, correctness 7 | 19 OCC comparisons identical, scaling near linear, batch robust; but scripts took another face at a picked point (inner flange face) and one piece of a split face, silently; `resize_holes` filled counterbores/countersinks; a bracket moved and made longer not found; `replace_geometry` silent on lost rows, scripts exit 0; `local=` rejected a FeatureList; 1 µm gap not flagged; callouts in metres; summary counted hole edges and plate thickness; U-notch not recognised | all but square keyways, per-body assembly moves and the thick-base fit bias (ADR 0004 items 60–65, `test_p4_final6_fixes.py`): face signatures in scripts, split faces taken whole, seats kept, crossing-axis placements, summary warning + exit status 3, open slots |
| P4 seventh final review | ease of use 7.5, scalability 7, automation 5, correctness 8 | ~25 OCC comparisons and every resize exact; but scripts did not check query-defined patches (a protecting patch emptied, pins filled, exit 0); a second replay after a moved one lost the picked features (and raised with allow_lost); a plate moved and made longer not found; isogrid pocket fillets on whole-part OCC (80 s at 8 x 16); inclined-hole chart entries off the part; batch `warn` on an unchanged file; summary depends on orientation; angled U-notches; keyholes called edge notches | all (ADR 0004 items 66–72, `test_p4_final7_fixes.py`): LOG.expect / LOG.protecting in scripts, recipes moved into the new frame, parallel-hole placements, tiles between regions (22 s), axis-face entry points, batch baseline, rotation-invariant summary |
| P4 eighth final review | ease of use 8, scalability 8, automation 6.5, correctness 7.5 | all 15 fixes confirmed, ~30 OCC comparisons identical, chains exact; but `resize_holes` merged overlapping new bores; scripts did not check where a query patch is (pin/vent swap filled the pin); a partly emptied protecting patch or a lost keep= pick did not stop; moved + two edits not placed; unequal edge breaks called equal; shallow spot faces not blockers; raw OpResult print; fillet recognition 3.5x slower on aligned panels | all (ADR 0004 items 73–80, `test_p4_final8_fixes.py`): bore clearance check, `kept_at`/`was_kept`, positions in `LOG.expect`, re-drilled supports, per-end callouts, spot faces, readable results, sampled torus boxes (8.6 → 1.3 s) |
| P4 ninth final review | ease of use 8, scalability 6.5, automation 6, correctness 8 | all 8 fixes confirmed, 17 OCC comparisons identical; but `face_at` patches unchecked in scripts; a lost patch reported ok on later revisions; a deleted boss top's pick taken as the plate top; a hole kept by the size rule filled silently on a revision; hole edge breaks on OCC (1600 holes 497 s), counterbored resize time-out; depths from the break, not the entry plane; kidney slots as fillets; round-off in messages | all (ADR 0004 items 81–88, `test_p4_final9_fixes.py`): re-drilled edge breaks (9.4 s), positional expects, lost stays lost, renewed ids, area guard on outermost picks, `left_at` / `was_left`, entry-plane depths, arc slots |
| P4 tenth final review | ease of use 7.5, scalability 8.5, automation 7, correctness 7.5 | all 8 fixes confirmed; re-drilled edge breaks 3200 in 3.2 s, every OCC comparison identical; but a script did not notice an operation emptying a patch (exit 0); survivors far above the size limit removed silently; radial chamfers read as drill points, cross-drilled chamfers not recognised; stepped bores as grooves; counterbored depths not from the entry plane; `max_depth` on another depth; `face_at` took a moved bore; grown fillet chains lost; STEP spindle tori not fillets | all (ADR 0004 items 89–96, `test_p4_final10_fixes.py`): `LOG.after`, all survivors recorded (packed), cone radii from the boundary, freeform rim breaks, curved-entry depths, counterbore steps, entry-plane depths, charted-depth filter, kind-checked `face_at`, probe points for chains, revolved-circle tori |
| P4 eleventh final review | ease of use 7, scalability 8.5, automation 7, correctness 5.5 | tenth fixes confirmed; tube sheet 2500 holes / 5000 chamfers mesh-ready 6.1 s, 100 holes 0.2 s vs OCC 38.6 s identical; but re-drilling drilled a hole that ends in a bore on through the far wall (silent); cross-drilled blind drillings deep to the tip without their breaks; radial holes split in 8 rows by round-off, entry flipped; seats at both ends repeated; a 32° break called C; run-out spot faces, inclined depths, external grooves; `face_at` end faces lost on a longer part; replay and script judged areas differently; `where()` coordinates did not follow a moved part; a dry run as slow as the real one | all (ADR 0004 items 97–104, `test_p4_final11_fixes.py`): crossing-hole guard + volume check (OCC fallback), drilling callouts, sizes at the entry point, refined trims, end tests by where faces meet, `both ends` / `far side`, angled breaks, run-out spot faces, external grooves, end-face following for `face_at` and ids, replay area checks, `Frame.where`, dry-run reuse |
| P4 twelfth final review | ease of use 7, scalability 7.5, automation 6.5, correctness 7 | eleventh fixes confirmed, no wrong defeatured geometry (1e-13 to OCC and re-models); but picked-feature patches unchecked (script silent on a grown seat); inclined counterbore depths from the uphill rim; a plugged gallery left as a sealed void; chained `where()` queries in the old frame; crossing drills refused a resize; cavity floor pieces; no candidates when no placement fits; hole recognition quadratic (3200 holes 54 s); `defeature()` of chamfers at OCC speed; C1 as CSK; spot face into a counterbore; small callouts | all (ADR 0004 items 105–111, `test_p4_final12_fixes.py`) |
| P4 thirteenth final review | ease of use 7, scalability 8, automation 6, correctness 7.5 | twelfth fixes confirmed; ~25 defeatures identical to OCC and re-models; 3000-hole plate resize 9.4 s; but a part grown at both ends was guessed moved and a pick re-pointed (silent); a moved-then-edited floor pick took the next floor; IndexError on a manifold; replay/script verdicts differed (countersink angle, keep= pick); knife-edge countersinks, inclined spot faces, segment rows in reports, empty patches | all (ADR 0004 items 112–116, `test_p4_final13_fixes.py`) |

## Midsurface round 16 (2026-12-11)

From the enclosure bug report of 2026-12-10 (ADR 0004 items 117–128): fixes B1–B5, self-checks (lost
area, false holes), per-body report, stepped plates as one offset plate (ZOFFS / CalculiX OFFSET),
chunky regions left out and given back as masses, offset-surface mids for drafted/toroidal/freeform
pairs, tangent chains, junction-side overhang rule, contacts and `connect="merge"`, springs and
screws, `fill_seats` / `imprint_washers`, `rerun` / `exclude_pairs` / `show(dropped=)`, STEP with
thickness names + sidecar, shell decks, environment checks, CI on OCCT 7.8 and 8.0, CalculiX tests
skipped without ccx. Benchmarks: `tests/test_midsurface_benchmarks.py`.

| Check (CalculiX, tet10 vs shells) | Result |
|---|---|
| stepped cantilever with offsets | tip Fz 0.5 %, Fx 1.5 %, modes ≤ 0.8 % (no offset: Fx 29 %) |
| enclosure lid, bosses left out | stiffness +4.5 %, modes −1.0…−1.8 % |
| enclosure lid, bosses as masses | stiffness −4.8 %, modes −0.7…−6.5 % |
| lid on base, merged, on the ears | stiffness −2.3 %, modes 2–6 within 3.4 %, mode 1 +13.7 % |
| lid on base, merged, base clamped | stiffness −5.6 %, modes −1.5…−7.1 %, mass +0.2 % |
| drafted box 1°/2°, torus elbow | mass 100.0 %, conformal junctions, no check findings |

## Round 17 (2026-12-21)

Fixes the silent errors F1–F4, F6–F8, F17, F19 and the shell errors F5, F11, F12, F14, F15 of the bracket evaluation
(ADR 0004 items 129–141; `tests/test_round17_silent.py`, `tests/test_round17_shells.py`). build123d is capped below
0.15 (no OCP there); CI has a job that installs as the README says.

## Round 18 (2026-12-21)

Point masses on CalculiX (F9; ADR 0004 items 142–147; `tests/test_round18_calculix_masses.py`): on RBE3 references,
with full inertia tensors, on springs. The evaluation's bracket runs on CalculiX alone, unedited, in 127 s against
640 s for MYSTRAN, with margins within 1.1 % (the two solvers' nodal stresses are extrapolated differently).

## Known limitations / next

- MYSTRAN's own CTETRA(10) corner stresses are not nodal stresses (LE10: −2.4 vs −5.38 MPa); gusset recovers
  stresses itself (`results[step].stress_nodal`). MYSTRAN has no PLOAD4 on solid faces → consistent nodal forces.
- pyNastran 1.4.1 needs a numpy-2.5 shim (`backends/nastran/op2.py`); its pip metadata pins numpy<2, install with
  `--no-deps`.
- STEP import of a face with thousands of inner wires is slow on first read (OCC reader, ~40 s on the 5k-face plate);
  the translation is cached as BREP by file content, so re-reads take a fraction of a second.
- Recognition does not cover B-spline (NURBS) fillets/features or sheet-metal bends (left out by decision,
  2026-12-06).
- `transform=` on `replace_geometry` remaps `face_at` recipes only; `in_box`/`axis_through` recipes come back
  flagged (never silently wrong).
- CalculiX shells: displacements/reactions exact, stresses mid-surface only (no bending), rotations not
  output (NaN). MYSTRAN: no CTRIA6, no free-free modal, no RBE3 partial-DOF offsets (all refused by
  `validate()`). CalculiX: averaging spiders on shell edges are soft in the plane of the plate (ADR 0004 item 147).
- Solid bosses without a bore are not recognised as chunks: the shell loses their mass (warned by the mass ratio,
  not listed in `excluded_chunky`, so `chunky_masses` does not give it back).
- NAFEMS FV52 as specified (bottom-edge support) sits 2–4 % below the published thick-plate values on both
  solvers (vendor manuals: −2.8…−3.0 %); the hard-simple-support variant reproduces them to ≤ 0.75 %.
- `stress_nodal` source differs per solver (MYSTRAN: gusset recovery; CalculiX: its own extrapolated
  stress); on the bracket demo they differ by up to ~4 % of peak at a few curved-boundary nodes, margins
  identical to 3 decimals. CalculiX has no unaveraged stress for hex/wedge elements: material interfaces
  there fall back to the averaged stress (noted in the margin table).
- CalculiX rigid couplings on shells: closed flat hole rims are held in rotation too (stiff discs), other
  edges in translation only (warning); MYSTRAN memory limits large models
  (~70k hex8 failed on 7 GB; reported as such).
- Midsurface: chunky regions (bosses, standoffs) come back as point masses, not stiffness (enclosure
  lid modes up to −6.5 % vs tet10); rib junctions make higher modes ~6 % low vs solid, compact parts with
  fillets 9–10 % low from the first mode on;
  thick ears under a merged assembly make the first (rocking) mode ~+14 %. Shell offsets are refused on
  MYSTRAN. Countersinks/counterbores make the shell heavier unless filled first (`fill_seats`).
- Feature removal that is neither an island, a straight fillet between planes nor a bore goes to OCC
  (`BRepAlgoAPI_Defeaturing`, ~0.75 s per feature on a 200-face part, roughly ×2 with history); islands
  are set aside first, so its cost does not grow with the number of holes.
- Recognition is rule-based (documented in `core/features.py`): spline/variable-radius fillets and
  freeform features are not recognised.
- Not yet: beams, shell through-thickness stresses, hex/wedge stress recovery for MYSTRAN, CFD (P5+),
  GUI (P8).
