# ADR 0004 — P4: feature recognition, defeaturing, midsurface (Proposed)

Date: 2026-11-26

## Decisions

1. **Recognition is rule-based on the B-rep and documented in the module docstring**
   (`core/features.py`). Every finder returns a `FeatureList` whose `.faces`/`.edges` selection
   carries the recipe `["feature", kind, args]`, so "all fillets below 2 mm" is re-evaluated on a new
   CAD revision instead of replaying stale face ids.
2. **Defeaturing uses OCC's `BRepAlgoAPI_Defeaturing`** and is all-or-nothing: if any requested face
   survives, the solid count changes or the result is invalid, the operation is refused and the model is
   untouched. Features whose faces cannot be removed alone (a 0.05 mm pad's side faces) are recognised as
   a whole (`features.steps`).
3. **Hole resize = defeature + cut**, with a guard: only the hole's entry/exit faces may change. A new
   bore that would cut anything else on the axis is refused. The new bore faces are recorded as the image
   of the old bore, so patches, sets and attributes follow the hole.
4. **Virtual topology is mesh-level** (`mesh_geometry(merge=[...])` → gmsh compounds with
   re-classification): the B-rep stays exact and elements keep their original face association, so loads
   and patches still apply.
5. **Midsurface**: pair → extend → trim to the solid → general fuse → keep the pieces that overlap their
   own mid face. Trimming to the solid makes free edges end at the side faces and brings holes back;
   keeping only pieces that overlap the original removes overhangs past a junction. The result is a new
   `Model` (the solid is untouched), with a `thickness` face attribute and `map()` to carry supports and
   loads (pair faces → mid faces; side faces and bores → mid edges).
6. **Known limit**: stepped thickness (several parallel mid planes) overlaps near the step and is
   reported as a warning; non-plate chunks stay unpaired and are reported.

## Addendum 2026-11-30 — P4+ (engineer audit: ease of use, scalability, automation)

7. **Island features are removed topologically.** A face set that meets the part only along complete
   inner loops of other faces (holes, counterbores, bosses, pockets, slots inside one face) is removed by
   dropping the faces and those loops (`BRepTools_ReShape`): every surrounding face falls back onto its own
   surface, which is exactly what defeaturing would produce, in linear time. Validity, solid count and
   history are checked; anything else goes to OCC. 1000 holes fill in 0.4 s (OCC: ~75 min).
8. **OCC defeaturing runs on a reduced part.** OCC's cost grows with the whole part (4 corner fillets on a
   plate with 1000 holes took 91 s). Islands the request does not touch are taken off first, the small
   body is defeatured, and the islands are put back on their (possibly extended) host faces. The result
   is accepted only if it is valid and its volume equals `V(defeatured body) − V(islands)` to 1e-6;
   otherwise the whole part goes to OCC. Same 4 fillets: 5 s.
8b. **New bores are inserted topologically too.** `resize_holes` fills the holes, then adds each new bore
   that sits between flat entry faces square to its axis, with nothing but those faces near it (bounding
   boxes of faces, host edges and the other new bores), as a new inner loop in each host plus the tool's
   bore/bottom faces. Accepted only if the rebuilt shells are closed and oriented, the new faces are
   valid and the volume drops by exactly the tools' volume; other holes are cut with a Boolean as before
   (refused if the cut touches anything beyond the hole region). The full `BRepCheck_Analyzer` is
   quadratic in the inner loops of a face, so rebuilt solids are checked as shells + new faces + volume.
   1000 holes resize in 1.4 s (was 15 s; the Boolean alone is O(n^1.4)).
8c. **Straight fillets between planes are removed topologically.** A cylindrical blend with two straight
   edges tangent to planes P1, P2 and two arcs on planes square to its axis (rib roots, pocket corners,
   plate corners - the bulk of machined/printed parts) is replaced by the sharp edge P1 n P2; the four
   end-face edges are extended to the new corners (`BRepTools_ReShape`). Accepted only if the rebuilt
   shells are closed/oriented, the changed faces are valid and the volume changes by exactly
   ±(r² tan(φ/2) − φr²/2)·length; neighbouring fillets that would edit the same edges are taken in the
   next round; anything else (fillet chains ending on fillets, corner balls, variable radius) goes to
   OCC. The rebuilt faces are validated on their outer wire (their inner loops are unchanged and kept
   clear of the edit by an exact distance check), plus closed/oriented shells and the exact volume.
   Bounding boxes only pre-select candidates; every proximity test is then an exact OCC distance, so
   parts in rotated (assembly) coordinates take the same paths. 64 fillets on a 30-rib panel: 1.3 s
   aligned, 2.0 s rotated (OCC: 44 s), identical result.
9. **No all-pairs loops** (pair search, hole axes, `mid.map()` via a KD-tree on mid-edge midpoints,
   stepped-thickness checks indexed by face, piece de-duplication by shape hash). Hole axes and coaxial midsurface pairs are grouped with a KD-tree; opposed
   planes are swept by normal cluster and offset; plate faces with many holes are overlapped against the
   other face's outer boundary when every hole of one sits inside a hole of the other (checked on sampled
   loop polygons), because OCC's face–face Boolean is quadratic in the number of holes. Interior sample
   points come from a Halton set classified in UV, so their cost does not depend on the hole count.
   Midsurface trimming and splitting is one Boolean (all extended mid faces against the solid and each
   other) instead of one per face plus a general fuse (30-rib panel: 1.6 s → 0.2 s).
   Two hidden constant factors are fixed for every operation: `Geometry.size`/`bounding_box` are cached
   (an optimal bounding box was recomputed on every tolerance lookup), and empty OCC shape lists are no
   longer iterated (≈0.3 ms each, which dominated history extraction).
10. **Shell side is carried by the mapping, not the user.** `MidsurfaceResult.map()` returns a `Mapped`
    with `OrientedFaces` that record the mid faces whose normal opposes the solid face; `Problem.pressure`
    flips those elements. Mid faces mapped from both sides of a plate are refused. A whole solid problem
    converts with `Problem.to_shells(mid)`: sections per thickness × material, supports (all translations
    of whole faces → clamped shell), couplings, point masses, pressures, forces and steps, with a
    `conversion` log. Pressures keep their resultant (scaled by solid/mid area where mid faces run on
    under joining walls, noted); pressure on faces that become shell edges is refused unless
    `side_loads="drop"` (noted); `match_mass=True` scales shell densities to the solid's mass. The mid
    model is built in the solid model's units (it was scaled twice outside mm). Patches and face sets come over to `mid.model` as patches (faces) and edge sets.
11. **Finders take units and refuse nonsense.** Lengths accept `"9 mm"`, `(9, "mm")` or pint quantities;
    plain numbers stay model units, with a warning when one is larger than the whole part. Negative
    sizes and reversed ranges raise. Recipes store converted model-unit values, so replays don't depend
    on how the numbers were written.
12. **Patch-aware operations.** Every geometry op reports `patches_affected`; `on_patch="warn"` (default)
    warns, `"refuse"` aborts with nothing changed, `"drop"` only reports. `dry_run=True` returns the report
    and a `preview` geometry without committing.
13. **One-call preparation is a rule set, recorded as one step.** `make_mesh_ready(size)` removes
    fillets/chamfers below size/2, holes/slots below size/2 and steps below size/4 (each overridable or
    off), keeps anything touching a patch or `keep` - and holes whose small entry face (washer, spot
    face) is in a patch -, removes what OCC can and lists what it refused, and
    replays as the same rules on a new revision. What is still small is absorbed at meshing time by
    `merge="auto"` (virtual topology, never across patch/attribute boundaries or edges sharper than
    20°; if the mesher still fails, the part is meshed without merging, warned). Warnings for volume
    changes over 2 %, removed concave fillets (singular stresses) and sizes that look like unit slips.
    Every op reports `patches_affected` including face-area changes over 1 %. A rule that matches
    nothing is a recorded no-op (warned) and replays.
14. **Reports read like drawings.** Features print as callouts (`Ø9 THRU, CBORE Ø15 x 5 DEEP`) and
    `FeatureList.table()` groups them like a hole chart (text, Markdown, CSV, rows). `FeatureList.show()` /
    `OpResult.show()` render the features or a dry-run preview (off-screen PNG with `screenshot=`).
15. **Batch is a thin driver** (`gusset.batch.run(recipe, paths, out_dir)`): one folder per part with
    `report.json` (status, timings, warnings, every op report, features before/after, mesh), prepared
    STEP and model; failures are recorded and the run goes on; `summary.md/json`. Folders are the file
    stem made unique; status `warn` when a patch was lost or changed; each part runs in a fresh Python
    process (recipe by cloudpickle - a forked child can deadlock on OCC's thread pool) with an optional
    `timeout`. A recipe can be a function or a prepared `Model` whose recorded ops are replayed. Every
    model operation logs its duration under `gusset.ops` (`op`, `seconds`, `model` on the record).
16. **Many separate non-island features: one small OCC job per box.** Regions of features that are
    neither islands nor straight fillets (blend chains around rib ends) are cut out with boxes
    (`BRepAlgoAPI_Splitter`), defeatured piece by piece, fused back and the box seams unified away
    (original edges kept). Accepted only if valid with the exact volume bookkeeping; history by
    geometric matching (removed faces deleted, extended neighbours matched on their surfaces).
    The boxes live in the part's own frame (its largest flat face and the largest one square to it),
    so parts in rotated assembly coordinates take this path too. 30 ribs with end blends: 2.1 s
    aligned, ~4 s rotated (whole-part OCC 8.4 / 14 s, growing as n^1.9).
17. **Imprints survive OCC.** OCC's defeaturing unifies the faces it touched with same-surface
    neighbours, swallowing washer rings and pads next to a removed feature; the old separating edges
    are imprinted again (Splitter) and each old face gets its own piece back in the history.
18. **The history is a script.** `Model.to_script()` writes the recorded preparation (import, every
    op, patches/sets/attributes at the point they were defined) as Python with selections written as
    their queries (picked holes as `holes_at([positions])`, re-found like the in-model replay);
    `python prep.py rev_C.step` reproduces the model. Revision replays that fail because the part
    moved say so and give the `transform=`; a feature that is gone - nearest candidate further away
    than the feature's own size, or two candidates at similar distances - makes its patch `lost`
    instead of re-pointing it, and a feature that moved is reported with the distance. A
    `make_mesh_ready` step whose protecting patch is lost refuses the replay unless
    `allow_lost=True` (the features it kept would otherwise go silently).
19. **Validation that stays linear.** Rebuilt solids are checked as closed, consistently oriented
    shells plus the changed faces; faces with more than 200 edges (a panel's end face) get linear
    wire checks (connected, closed) instead of BRepCheck's quadratic wire tests, the geometry of the
    edits having been checked exactly beforehand. 600 rib fillets on a 300-rib panel: 4 s.

## Addendum 2026-12-02 — P4 verification leftovers

20. **One moved-vs-gone rule, judged by the recorded feature.** Every replay (patch recipes, picked
    holes in the log, `holes_at()` in a generated script) goes through `features.match_feature`: the
    nearest candidate is the recorded feature moved if it is within the *recorded* feature's own size
    (a hole's largest diameter, recorded with the selection) and clearly nearer than the next
    candidate; otherwise it is gone. A picked hole that is gone is skipped with a warning in both the
    replay and the script (`holes_at(missing="warn")`; `"raise"` to stop), so the two never disagree.
    Before, the limit used the size of the *matched* hole (a deleted Ø6 next to a Ø16 counted as
    moved) and the replay raised where the script skipped.
21. **Segments vs drillings.** `len(holes)` counts hole segments (a cross hole splits a drill);
    `holes.drillings` groups them as the chart does and the list prints "3 segments in 2 drillings".
22. **One region of blends goes boxed only on a big part.** A single connected blend network cut out
    with one box saves time only when the rest of the part is large: measured 399 faces 3.6 s boxed vs
    3.3 s OCC, 967 faces 4.9 s vs 9.4 s. The single-region box is used from 500 faces, 24 feature
    faces and a box under a quarter of the part's volume; otherwise OCC on the whole part.
23. **An unattended batch always ends.** `batch.run(timeout="auto")` (default) stops an isolated
    part after an hour (`gusset.batch.AUTO_TIMEOUT`); `timeout=None` waits.

## Addendum 2026-12-02 (2) — second final review (9 / 7.5 / 7.5 / 9)

24. **Scripts write single features with the replay's rule.** A selection made from one feature
    (`holes()[0].faces`, `holes().nearest(p).faces`) is written as
    `geo.features.feature_at("holes", (x, y, z), size=, radius=)`: re-found by `match_feature`; gone →
    empty selection plus a `RevisionWarning` (a patch on it ends up empty, as the replay marks it
    `lost`). Before, the script line lacked `.faces` and crashed, and `.nearest` ignored the rule.
25. **Identity, not just distance.** The candidate must also have about the recorded main diameter
    (within ×1.5); a Ø10 replaced by a Ø3 8 mm away is gone, a Ø10 → Ø12 is the same hole, kept and
    flagged (`changed` / `RevisionWarning`). `gs.RevisionWarning` marks every "recorded feature gone
    or changed size" message; `gusset.batch` turns any of them into status `warn`.
26. **Linear partial edits.** Removing some islands from a face that keeps thousands of others
    validated the whole solid (BRepCheck walks every loop: quadratic); now the rebuilt host faces are
    checked plus closed/oriented shells, with a linear edge-orientation count instead of
    `BRepCheck_Shell.Orientation` above 3000 faces (2 s → 0.1 s at 4800 holes). Bore insertion
    classifies against the outer wire plus the loops whose box holds the point, and big faces are
    box-tested apart from the KD-tree. Every third of 4800 holes: fill 19 → 0.9 s, resize 91 → 7 s.
    Geometric history matching (revision replay) uses KD-trees / a box index (was all pairs).
27. **OCC is time-boxed.** `BRepAlgoAPI_Defeaturing` loops for minutes on some blend networks (a
    filleted pocket ring) and has no interrupt reachable from Python, so on POSIX each call runs in a
    forked child (serial OCC; result back as BREP text + history maps; numbering checked) that is
    killed after `max(ops.OCC_TIMEOUT = 60 s, 0.01 s × faces × removed faces)` - legitimate
    whole-part OCC runs grow like that product (100 holes on a plate 26 s, 200 holes 142 s), so the
    box stays 3-4x above the slowest legitimate run measured: `OccTimeout`
    names the faces, and `make_mesh_ready` refuses that feature and removes the rest. Overhead
    ~50 ms per call. Elsewhere (no fork) OCC runs in-process as before.
28. **Single-region boxing needs many removed faces** (≥ 100 on ≥ 500 faces): whole-part OCC grows
    with faces × removed faces, the box round trip with the faces only (measured both ways).
29. **Small round faces are meshed, not failed.** `mesh_geometry(min_per_circle=6)` gives holes,
    bosses and round fillets with fewer than 6 elements around at the global size a local size
    2πr/6 (not below size/10); the mesh report lists it. A Ø2.5 bore in a 12 mm plate at 4 mm
    failed gmsh ("overlapping facets") after `make_mesh_ready` had (rightly) kept it.
30. **Batch timeouts stop the whole process group** (the gmsh worker or a solver the part started).
31. **CalculiX: a reaction it gets wrong is reported unknown, not wrong.** At shell nodes with a fixed
    rotation whose normal is tilted out of z and the xy plane, CalculiX's RF z component is wrong
    (tilted plate: Fz 2935 N for 163 N applied); x, y and the displacements are right (solid −0.5 %,
    MYSTRAN balances). A local `*TRANSFORM` (z = normal) balanced the reactions but moved the
    displacements by 0.5–2 %, so it was rejected. Fz there is NaN with a note; the equilibrium check
    skips a component no node can report (`checks[step]["unchecked"]`) instead of failing the run.
    MYSTRAN reports all components.
32. **Charts and finders, engineer's wording.** A blind drill across a bore is one blind drilling
    ("Ø6 x 40 DEEP (2 segments)", entered at the far end from its bottom) and `holes(through=...)`
    filters drillings. A nominal `diameter=` matches within 0.5 % (`"0.354 in"` finds Ø9); when
    nothing matches, a near miss or a unit slip (×1000, ×25.4, ×10) is named. A revision that is the
    same part moved rigidly - also when it changed - is replayed with the transform found: principal
    axes give candidates, a least-squares fit on the vertices that pair up refines them, and one must
    map >= 80 % of the vertices exactly and clearly better than any other (all, or 25 points more);
    symmetric parts are left to the plain replay and its hint.

## Addendum 2026-12-05 — third final review (8 / 6.5 / 7 / 8.5)

33. **Large blend networks are cut into tiles.** One connected network over the whole part (a waffle
    panel's root fillets) cannot be boxed per region, and whole-part OCC grew to 443 s on a 20 x 20
    grid. The network is tiled (about 60 removed faces per tile; tile planes midway between the
    network's own vertex coordinates, so they cross straight blend runs transversally), each tile's
    piece is defeatured alone, the pieces are fused and the tile seams unified - accepted by the same
    validity / volume-bookkeeping / face-matching checks as the box path. 20 x 20: 59 s; identical
    result to OCC (faces, volume to 1e-15).
34. **The OCC time box scales with faces × removed faces** (0.01 s per pair, 60 s floor): measured
    legitimate runs are 3-4x below it; a looping call still stops in a minute or two.
35. **make_mesh_ready halves a failing group** and removes the halves one after the other (composed
    history), down to single features it refuses with OCC's own reason (a time-out says "did not
    finish"). Was: every feature retried alone on the whole part (1520 x 4 s on the waffle) and a
    false "could not be removed together".
36. **Coaxial holes join into one drilling only through another bore** (the gap's midpoint inside a
    cross bore). Two blind holes from opposite faces, or the two flanges of a C-bracket, stay separate;
    `holes(through=True)` no longer loses a through hole to a coaxial blind one.
37. **Local mesh sizes are graded** (gmsh Distance + Threshold back to the global size over two global
    sizes; sizes no longer extended from boundaries): 50 Ø2.5 holes in a plate went from 627k to 76k
    tets (27k without holes).
38. **Holes are line segments when matched**: distance across the axis plus beyond its ends, so a
    thicker plate keeps its through holes. A convex coaxial torus at a hole entry is an entry round
    ("R1 entry"): part of the hole (filled/resized with it) and still a fillet (removable alone).
    Hole-entry chamfers of kept holes are removed by `make_mesh_ready` like other small chamfers.
39. **Scripts follow rigid moves.** Generated scripts embed the recorded part's fingerprint (centre,
    inertia, up to 256 vertices) and wrap every recorded coordinate in `X = gs.recorded_frame(...)`.
    Placements are ranked by vertices left over both ways (when all are known), so a near-symmetric
    part moved *and* edited is found; a symmetric part gets the candidate transforms listed (not
    guessed) - except a pure translation, which is taken and flagged `changed`.
40. **Replays stop only for a lost patch that kept something** (`kept_by` recorded per
    make_mesh_ready); `batch.run(allow_lost=True)`; batch reads each STEP once. `holes_at` results
    replay and print as `holes_at(...)`. Points may be build123d Vectors. Solution checks list skipped
    moment components (`unchecked`).

## Addendum 2026-12-05 (2) — fourth final review (7.5 / 6 / 6 / 8)

41. **Rigid moves without unique inertia axes.** Starting guesses are now: a plain translation of the
    centre of mass, the principal axes (when unique), and three distinctive vertices (rare distances
    to the centre, a wide triangle) matched by distance on the new part - square plates and round
    flanges moved by translation or rotation are found. Placements are ranked by vertices left over;
    one is taken when it leaves at most half as many, or at least three fewer, than the next. Scripts
    carry up to 1024 vertices (the distinctive ones first), packed (base64 zlib); an unmoved part no
    longer warns.
42. **Gone picked features in fill/resize replays are skipped** with a `RevisionWarning`, as
    `holes_at` in scripts does (was RevisionError even with `allow_lost`).
43. **Picked faces that change area more than 3x are lost**, not swapped (a washer ring whose hole
    moved mapped onto the whole plate face); the note says so and suggests a query.
44. **The mesh is part of the recipe.** `mesh_geometry` records its call (sizes, local sizes and merge
    groups as replayable selections; saved with the model); `replace_geometry` re-meshes the revision
    (`(mesh)` row; a failure is reported, the replay stands) and `to_script` writes the call. A change
    in solid count is a `(revision)` row and a `RevisionWarning`.
45. **OCC calls in automatic use are capped at 120 s** (an explicit `method="occ"` keeps the scaled
    box); a timed-out box/tile/detached call is not retried on the whole part; `make_mesh_ready`
    stops halving after 300 s of timed-out calls and gives what is left one 20 s try. The forked worker
    dies with its parent (`PR_SET_PDEATHSIG`). The looping pocket ring on a 572-face waffle: 370 s
    (was > 25 min), 170 fillets removed, the 56 around the ring refused.
46. **Rotated parts tile too**: the single-region box path uses the part's true extent in its own
    frame and leaves networks of 200+ removed faces to tiling (rotated 10 x 10 waffle 25 s, was boxed).
47. **Recognition.** Coaxial pieces join only when the joining bore holds both ends at the gap.
    Counterbores with a rounded or chamfered rim, or a round in the floor corner, read as counterbores
    ("CBORE Ø10 x 3 DEEP, R0.5 entry"); a small entry cone is "C0.5 entry", not a countersink.
    Chamfers are dimensioned by their legs ("0.5 x 45° (0.7071 wide)", `max_leg=`; planar strip
    widths from the exact strip formula). Single `Feature`s are accepted wherever a selection is.
48. **Known: STEP import of plates with thousands of holes** is OCC's reader (149 s at 4608 holes,
    roughly quadratic; shape-fix detail levels and reader statics gain at most 25 %). Batch reads each
    file once; keep revisions as BREP or the native file when they are re-run often.

## Addendum 2026-12-06 — fifth final review (7.5 / 6.5 / 6 / 7.5)

49. **Picks are written by position.** `to_script` writes picked faces/edges/vertices as one interior
    point each (`geo.select_at("face", X([...]))`, `Geometry.select_at`, recipe `at_many`), so a script
    run on the same part built another way (another face order) picks the same faces; a point with
    nothing there is skipped with a `RevisionWarning` (the replay marks it `lost`).
50. **Lost or changed.** A picked face is lost only when it merged into a face other old faces also
    became *and* that face is over 3x bigger (the washer ring case); a bore on a plate made thicker is
    `changed`.
51. **Gone picks are skipped everywhere a selection only serves an operation**: `keep=` of
    `make_mesh_ready`, `imprint_washers` holes/on, local mesh sizes and merge groups (replay and scripts).
52. **Rigid moves, moved and edited.** Placements are ranked by how many convex-hull points fit, then
    by vertices left over; when less than 80 % of the vertices fit, the placement that puts clearly
    more of the recorded planes and cylinders on surfaces of the new part wins (moved + thicker, moved +
    longer). A hole pattern shifted on an unmoved plate is not a move. The "looks moved" hint only
    comes for a bounding box of the same size.
53. **A pick's filters only made the pick**: `holes(diameter="9 mm").nearest(p)` on a revision where
    the hole is Ø11 takes the Ø11 hole at that place (same position and size rules) and notes that it
    no longer passes the filter (`changed`; a `RevisionWarning` in scripts).
54. **End faces follow the part.** A pick that is exactly the part's outermost planar faces facing one
    way (an end face, the bottom) is followed when the part gets longer or thinner and the face is no
    longer where it was: replay `changed` with "taken as the outermost face(s) facing -X, now 150
    further out"; scripts write `select_at(..., outermost=X.dir((-1, 0, 0)))`
    (`Geometry.outermost_faces`). A face that is still where it was is never swapped (a foot added
    below a picked bottom does not take it).
55. **Countersinks** are filtered (`holes(countersink=True/False)`) and kept by `make_mesh_ready` as the
    screw-head seat; a cone of an entry break stays "C0.5 entry" and is removed.
56. **Touching solids that share no faces** are flagged by `mesh_geometry` (the mesh would not connect
    them: `m.glue()` first, or tie them in the FE problem).
57. **Timed-out groups are split by blend network.** Networks stay whole; a network bigger than every
    other (a fillet chain looping round a pocket) is retried alone, after the rest; otherwise the
    networks are shared out evenly (halving). `MESH_READY_OCC_BUDGET` is 240 s. The looping pocket
    ring on the 572-face waffle: 190 s in three OCC calls (was 371 s), 225 of 226 fillets removed
    (was 170) - only the ring itself is refused.
58. **STEP translations are cached** as BREP keyed by the file's content and the OCC version
    (`$GUSSET_CACHE/step`, 200 files, least recently used dropped; `cache=False` /
    `GUSSET_STEP_CACHE=0` turn it off): re-running a script or a batch on a 2178-hole plate reads it in
    0.5 s instead of 18 s. The first read is still OCC's reader (item 48).
59. **Not done, by decision (2026-12-06)**: B-spline (NURBS) fillet/feature recognition and sheet-metal
    bend handling - recognition stays rule-based on analytic surfaces (planes, cylinders, cones, tori).

## Addendum 2026-12-06 (2) — sixth final review (7.5 / 8 / 6 / 7)

60. **A picked face is recorded with what it was.** Scripts write each picked face as a point plus its
    signature (`like=[(type, direction, area, bbox, radius)]`, `frame=X`; `select.face_signature`).
    A face now at the point that is another kind of face (another type, facing the other way, another
    radius) is not taken - the flange's inner face that a longer base brings to the old point is not
    the picked outer face; the outermost-face rule (item 54) then finds the outer face. A picked face
    the revision split is taken whole (the pieces on its surface inside its old extent) and a change
    of area over 1 % is warned - as the replay marks it `changed`.
61. **`resize_holes` keeps the screw-head seat.** A counterbore stays and only the bore below it is
    re-made (topological: Ø9 → Ø8 under CBORE Ø15 adds exactly 267.0 mm³ for four holes); a
    countersink is re-cut down to the new bore (exact frustum volumes). When the new bore is as wide
    as the seat, the seat goes with a warning; entry chamfers/rounds go with the old bore (warned).
62. **Moved and changed parts: crossing hole axes.** When no placement fits 80 % of the vertices,
    pairs of cylinders on crossing axes (a hole in the base and one in the flange) are matched by
    radius, angle and axis distance; the axes give the rotation, their closest points the
    translation - exact although the part got longer. Placements are scored by supports plus half
    the vertex share (a symmetric placement that lands no vertex loses). Known: a thicker base is
    fitted to the features that moved with its top (they are the majority) - the transform is then
    off by the thickness change at the bottom face; per-body moves in assemblies are not detected.
63. **Revision issues are said, and scripts fail on lost picks.** `replace_geometry` warns one summary
    (`RevisionLost` if a row is lost, else `RevisionWarning`) naming the lost and changed rows.
    Every revision warning goes through `revision_warn`; a `gs.RevisionLog` collects them. Generated
    scripts open one first and finish it last: the issues are listed on stderr and a lost pick ends
    the script with exit status 3 unless it is run with `--allow-lost`.
64. **Ease of use.** A `FeatureList` keys local mesh sizes (hashable by identity). Solids closer than
    1 % of the element size without a shared face are flagged ("0.001 apart"; `glue(tolerance=)`
    closes the gap). Callouts of a model in metres are in millimetres, marked "(mm)". The summary
    leaves out edges of recognised features and caps its threshold at a quarter of the thinnest
    overall extent (a plate's own thickness edges and side faces are not defects).
65. **Recognition.** A slot open at one end (a U-notch at the edge: one half-cylinder end, two
    tangent parallel walls running out onto the outer face, even when the notch splits it) is a slot
    ("slot 8 x 14 open THRU") and `make_mesh_ready` removes it. A slot's floor is a face square to its
    axis inside the slot's extent, so a counterbored slot reads "slot 15 x 35 x 4 DEEP" and the
    narrower slot through its floor stays THRU. Not done: square-ended keyways.

## Addendum 2026-12-06 (3) — seventh final review (7.5 / 7 / 5 / 8)

66. **Scripts check query-defined patches as the replay does.** After each patch, domain or set
    defined by a query (not a pick, which reports itself), a generated script calls
    `LOG.expect(name, selection, n, measure)`: empty now → `RevisionLost`; another count, or an area
    / length / volume off by more than 1 % → `RevisionWarning`. Before a `make_mesh_ready` whose
    features were kept by patches, `LOG.protecting(m, [...])` stops the script (exit 3; RevisionError
    when run in-process) if one of them is lost - the replay refuses the same way. A diameter query
    that matches nothing hints the nearest size within 10 % ("nearest is Ø2.4").
67. **Chained revisions.** After a replay on a moved revision every recorded coordinate (patch,
    domain, set and attribute definitions, operation selections, the mesh call) is moved into the new
    part's frame (`select.transform_recipe`), so the next replay, a save/load, or a script written then
    starts from there; an imprinted pad's centre and axes follow the move too. A definition whose
    feature is gone is `lost`, never an exception, also when it was lost already.
68. **Plates moved and changed.** Parts whose holes are all parallel get placements from two holes
    (rotation about the axes and position across them) and a large face square to the axes (position
    along them). Holes count twice in the support score (a drawing dimensions from them: a part made
    shorter keeps its holes, not its end faces); placements that turn the part the same way and
    differ only by a shift are resolved by the centre of mass.
69. **Isogrid pockets.** Many separate blend regions whose boxes overlap are defeatured in tiles cut
    only in the gaps between the regions (the ribs between rows): each tile holds whole pockets.
    8 x 16 isogrid floor fillets 22 s (was 80 s; plain OCC 51 s), identical result.
70. **Batch** compares an operation's patch changes with what the recorded run itself did: an
    unchanged file replays `ok`; problems are listed once.
71. **Recognition and charts.** An inclined hole's entry point is where its axis meets the face it
    opens on, and a plain through hole's entry is its higher end whichever way its axis points.
    Slots open at one end are found at any angle to the edge; a partial cylinder more than half round
    is a "partial bore" (a keyhole), not an edge notch. Step heights and sliver widths use the exact
    strip width (0.3 mm pad: 0.3, was 0.2974). Countersinks are seats, not chamfers (`chamfers()`,
    `mesh_blockers`). Edge breaks at both ends read "C0.5 both ends"; a counterbore no deeper than a
    tenth of its diameter is a SPOTFACE. Charts print no "-0" or round-off. The summary's thresholds
    come from the part's own diameter and principal extents (the same for a rotated part).
72. **Ease of use.** A range given where one length is expected is a clear TypeError. Overlapping
    solids are reported as an overlap ("300 in common - meshed and counted twice"), touching ones as
    before.

## Addendum 2026-12-06 (4) — eighth final review (8 / 8 / 6.5 / 7.5)

73. **Resized bores stay apart.** Before re-drilling, every new bore is checked against the other new
    bores and against the holes that stay (axis segments, closest distance): overlapping or touching
    ones (no wall left) are refused, naming both holes; holes that already meet (a cross-drilling) are
    not a clash; a wall under a quarter of the new diameter is noted.
74. **What the recorded run kept is never removed silently.** `make_mesh_ready` records the features
    it kept (`kept_at`: kind, position, size); a replay and a generated script pass them back
    (`was_kept=`). One that would now be removed - its protecting patch or `keep=` pick no longer
    covers it (a pin re-drilled Ø2.5 → Ø2.4, a pin and a vent that swapped sizes) - stops the step
    with a RevisionError (scripts: exit 3 with the reason) unless `allow_lost` / `--allow-lost`. A
    `keep=` pick that is gone stops the replay too; in scripts `LOG.protecting(..., keep=, n_keep=)`.
    Uncaught RevisionErrors in a script end it with status 3 and the issue list.
75. **Scripts check where a query patch is.** `LOG.expect(..., at=X([...]))` records an interior
    point of each selected face/edge (a sample of 200 for big patches): a recorded entity no longer
    selected, or one selected that was at no recorded point (the query moved onto other features), is
    a `changed` with what happened - as the replay judges it.
76. **Moved parts with several edits.** A cylinder whose axis line is in place but whose radius
    changed counts as three quarters of a support (a hole re-drilled in place), and when nothing lines
    up 70 % of the recorded faces the hole-pair placements are tried again matching radii within
    1.5x. A part moved, made longer and re-drilled is placed. When it is not and several placements
    line the faces up about as well, the replay and the script name them (`transform=` candidates)
    instead of only "hole gone".
77. **Callouts per end**: "C0.5 entry, C0.8 exit" (equal: "both ends"), rounds the same, a
    countersink at the other end "far side"; the entry end is the seat's end, else the higher end.
78. **Spot faces** shallower than the step limit (size/4) are mesh blockers (`spotfaces()`) and
    `make_mesh_ready` removes the band (the hole stays; "SPOTFACE Ø16 x 0.5 DEEP (on Ø9)").
79. **`print(result)`** gives a short account (faces, method, volume, removed / kept / refused by
    callout, warnings, patches changed).
80. **Pocket corners are cheap to box.** Torus and sphere face boxes come from their surface sampled
    over the UV bounds (never smaller than OCC's optimal box, at most 0.005 larger on R4 corners), and
    the part's box from the face boxes: fillet recognition on a 1638-face pocketed waffle 8.6 → 1.3 s,
    the same for the part rotated.

## Addendum 2026-12-09 — ninth final review (8 / 6.5 / 6 / 8)

81. **Hole edge breaks by re-drilling.** `make_mesh_ready` removes small chamfers and rounds on hole
    rims (entry, exit, and inner rims such as a counterbore floor) by re-drilling each hole's plain
    bore at its own diameter - topological fill and insertion, linear in the number of holes - where
    everything re-drilling removes was asked for; a hole with a rim break that must stay (protected)
    goes to OCC as before. Identical to OCC's defeaturing (faces, volume to 1e-12). 400 chamfered
    holes 83 → 2 s, 1600 holes 497 → 9.4 s. `resize_holes` treats bore-rim breaks the same on plain
    and seated holes (they go with the old bore, warned); 534 counterbored holes resize in 9 s (was
    a 120 s time-out); a resize time-out says to resize in smaller groups. A blind hole's re-made
    floor (flat or drill tip) is its old floor in the history, so patches and loads on it carry over.
82. **Scripts and positional patches.** `face_at` (and other positional) patches get `LOG.expect`
    like any query: empty → `RevisionLost`, exit 3.
83. **Lost stays lost.** A patch lost on a revision (and not acknowledged) is `lost` on every later
    replay while it is empty ("lost on an earlier revision"), across save/load; a script written then
    checks it (`LOG.expect(..., lost_before=True)`), and batch does not report `ok`.
84. **Literal ids are per revision.** A recipe that holds picked ids is renewed with the new ids after
    each replay (patches, sets, attributes), so chained replays never map stale ids.
85. **A pick does not latch onto a much bigger face.** The outermost-face rule (item 54) does not
    apply when the outermost face(s) now are over three times the picked area (a deleted boss top:
    the plate top is outermost now) - the pick is `lost`.
86. **What the size rule left is said when a revision removes it.** `make_mesh_ready` records the
    features it left just above its limits (up to 1.5x, `left_at`); a replay or script that removes
    one (re-drilled Ø4.5 → Ø3.9 at a Ø4 limit) warns which, as a revision change to check.
87. **Recognition.** Depths are from the entry plane, through an edge break or countersink at the
    mouth ("Ø6 x 10 DEEP, C0.5 entry"; counterbore depth past its rim chamfer). Arc (kidney) slots
    are slots ("arc slot 6 wide, R20 x 60° THRU"), not two fillets, and are removed like slots.
88. **Messages.** Points print without round-off; refusal reasons in `print(result)` are cut at a
    word with "..."; a pick split in pieces of the same area is reported in scripts as in the replay.


## Addendum 2026-12-09 (2) — tenth final review (7.5 / 8.5 / 7 / 7.5)

89. **Scripts judge each operation as the replay does.** Every recorded operation records what it did
    to patches (faces lost, faces left); a generated script checks the same after running it
    (`LOG.after(rK, 'defeature', {...})`): a patch the operation empties that the recorded run did not
    empty is lost (exit 3); one it takes faces from that the recorded run did not touch is to check.
90. **Every survivor of the size rule is recorded.** `make_mesh_ready` records the features its size
    rule left in place up to 1000x the limit (5000 at most, smallest first), not only those up to 1.5x;
    a revision that removes one says so. Scripts carry more than 20 of them packed
    (`gs.unpack_rows`); the check is vectorised.
91. **Hole recognition on real parts.** A cone whose rim is no circle (a chamfer on a radial hole in
    a shaft) takes its radii from its boundary - an entry chamfer, not a 90° drill point. A freeform
    band round a bore's rim (OCC's chamfer of a cross-drilled hole's rim is a B-spline) is that hole's
    edge break when it lies between the bore radius and a quarter more: listed by `chamfers()`, in the
    callout, removed by re-drilling. Depths on curved entries are from where the axis meets the
    (untrimmed) entry surface; the entry point lies on it.
92. **Stepped bores and depths.** A wider bore open towards one end through wider ones is a step of a
    counterbore (`CBORE Ø20 x 5 DEEP, CBORE Ø12 x 15 DEEP`); only one with narrower bores on both sides
    is a groove, now sized (`groove Ø12 x 2 wide`). All depths are from the entry plane: a counterbored
    blind hole's drilled depth too (`Ø8 x 25 DEEP, ..., CBORE Ø14 x 5 DEEP`), and a flat or filleted
    floor's depth is to the floor (`Ø16 x 10 DEEP, filleted bottom`).
93. **Filters say what excluded.** `holes(max_depth=...)` filters on the depth the chart prints (a
    blind hole's drilled depth, a through hole's length); when the diameter matches but another filter
    leaves none, the warning names that filter instead of the diameter.
94. **Positional picks keep their kind.** `face_at` records what the face was; on a revision (replay
    and script, `face_at(..., like=[...], frame=X)`) only a face of that kind is taken - a bore that
    moved under the point is not added; none of that kind → lost.
95. **Chains that grow.** A fillet or chamfer picked as one feature records points on its faces; a
    chain holding most of them is the recorded one even when it grew (its middle moves more than its
    size), with a note. A feature that is gone says why (the nearest candidate and its distance), not
    "none left", when no candidate passes the pick's filter.
96. **Smaller items.** A surface of revolution whose profile is a circle (or a spline fitting one to
    1e-6) is a torus (sphere) - STEP writes spindle tori so; a feed hole's entry is on the outer face,
    not inside the bore it runs into; slot entry points are on the open face; an unmoved part whose
    recorded faces mostly stay in place is not reported as maybe moved; `Geometry.volume(rel_tol)`
    integrates adaptively (OCC's default is off by ~1e-5 on curved intersections - re-drilled and
    OCC-defeatured shafts agree to 1e-9 with it).

## Addendum 2026-12-09 (3) — eleventh final review (7 / 8.5 / 7 / 5.5)

97. **Re-drilling never drills on.** Filling a bore that another hole ends in lets OCC extend that hole
    (through the far wall). `resize_holes` now refuses when a hole that opens into a bore being filled
    would get longer ("runs into a bore being resized"; a cross drilling whose walls just close over the
    filled bore is fine), and `make_mesh_ready`'s re-drilling hands such holes to OCC; a re-drill that
    removes material (beyond integration noise) is also undone and handed to OCC.
98. **Drillings read as drawn.** A blind drilling in pieces (across a bore) is as deep as from where its
    axis enters to the drill point's shoulder, with the edge breaks of its outer ends
    (`Ø6 x 30 DEEP, 118° drill point, C0.5 entry (2 segments)`); a through one lists both ends' breaks.
99. **Sizes at the entry point.** A chamfer or countersink trimmed by an inclined or curved entry is
    sized where the axis meets that face (a radial hole's C0.5 is 0.5, a countersink on a boss Ø12), and
    an inclined hole's depth is from there (`Ø6 x 20 DEEP`). Trims of entries are measured with
    refined extremes, not samples. A hole's ends are told apart by where the faces meet it: the end
    that opens only into another bore (a radial hole's inner end in a tube) is never its entry.
100. **Callouts.** The same seat at both ends: `CBORE Ø52 x 15 DEEP both ends` (one at the far end of a
    through hole: `far side`); an edge break not at 45° gives its angle to the axis (`0.5 x 32°`);
    freeform rim breaks are given to drawing precision. A spot face whose floor runs out of the side of
    a small round boss is recognised (`SPOTFACE Ø14 x 1 DEEP`, depth from where the axis meets the boss).
101. **External grooves.** A circlip groove on a shaft (a band of a cylinder between two thin walls
    stepping out to the shaft) is a thin step (`groove Ø28.6 x 1.3 wide (0.7 deep)`), removed with the
    steps rule.
102. **End faces and areas, alike in the replay and the script.** A `face_at` pick records whether it was
    an end face and follows a longer part like `select_at` (the replay of picked ids too). The replay
    marks a query patch whose area (length, volume) changed by over 1 % `changed`, as a script's
    `LOG.expect` says it; a `face_at` patch is checked once (kind, pieces, area by the pick, emptiness by
    `LOG.expect(..., lost_only=True)`).
103. **Coordinates in queries follow a moved part.** `where(normal=..., z=...)`, `on_plane`, `center`,
    `axis_through`, `in_box` are mapped through a detected rigid move (quarter turns exactly; a single
    coordinate under another rotation becomes its plane), in the replay and in scripts
    (`.where(**X.where({...}))`).
104. **A dry run is paid once.** `make_mesh_ready(..., dry_run=True)` keeps its work; the real run that
    follows with the same rules on the same part reuses it.

## Addendum 2026-12-09 (4) — twelfth final review (7 / 7.5 / 6.5 / 7)

105. **Picked features are checked like queries.** A patch made from one picked feature
    (`holes(...).nearest(p).faces`) is checked on a revision for count, area and positions - in the
    replay (area over 1 % → `changed`, said in the script's words) and in generated scripts
    (`LOG.expect` after `feature_at`): a hole that gained a counterbore or a thicker plate is "check".
106. **Chained moves.** `where()` criteria are moved with the recipes after a replay onto a moved part, so
    the next replay (and a script saved then) starts from the new frame.
107. **Crossing drills do not stop a resize.** The pieces of one drill on both sides of a bore being
    resized may join up when it is filled; only a hole that would get longer than its own drill (one
    that ended in the bore) refuses the resize.
108. **Placements.** When no rigid placement lines up most of the part (moved *and* much changed), the
    best ones found are listed with their share of faces in place (`transform=` candidates), not guessed.
109. **Sealed voids.** A new internal void left by holes filled into a sealed drilling (a plugged gallery's
    ports) is filled too when it is thinner than the holes rule (4 V / A), and listed (`sealed void Ø~9.5`);
    a wider one is said in the report's attention notes. A freeform rim break must ring the bore all
    the way round (a piece of another feature the bore cuts through is not one).
110. **Recognition.** Floor pieces beside a bore a cavity breaks into belong to the cavity (fill works); a
    rim cone up to 0.4 of the bore radius is an edge break (C1 on Ø6), wider is a countersink; a spot face
    that breaks into a neighbouring counterbore (or runs out of a boss) is the seat, and the counterbores
    below it are as deep as from its top; inclined counterbores are deep from where the axis enters;
    counterbore pieces split by a groove are one counterbore; keyway depths refined.
111. **Scale and API.** The run-out search looks at the axis group, not the entry face's neighbours
    (hole recognition at 3200 holes 54 → 3 s); `defeature()` removes hole-rim breaks by re-drilling as
    `make_mesh_ready` does (200 chamfers 18.5 → 0.2 s); `holes().drillings` are feature lists that pass to
    `fill_holes` and patches.

## Addendum 2026-12-09 (5) — thirteenth final review (7 / 8 / 6 / 7.5)

112. **No guessed shifts.** A part grown at both ends (one more bay, still centred) fits shifted either way
    equally: the tie is not guessed (no move; candidates listed; picks not re-pointed). A tie along the
    holes' axes (a plate made thicker: its holes land the same either way) is still resolved. A placement found
    through a partial fit (under 80 % of the vertices) marks what it placed `changed` ("check it is where
    it should be"), in the replay and in scripts (`recorded_frame` warns).
113. **Extents through moves.** A picked face's recorded extent stays in its own frame with the moves kept
    beside it (an axis-aligned box turned would grow and take in the next pocket's floor as "a piece").
114. **The same verdicts.** Scripts check recorded points against faces with the replay's tolerance (a
    countersink of another angle through the same rim is not the recorded face); the replay's notes use
    the script's words; an operation's own inputs that moved or changed (a `keep=` pick, the holes to
    fill) are a `changed` row and a warning in the replay, as `feature_at` says it in a script.
115. **No crash on manifolds.** Detaching islands gives up (general path) when a loop has no host face;
    an exception without a message is logged by its type, never an `IndexError`. What is left of a drill
    point that broke into a cross bore is a drill point, not an exit chamfer.
116. **Flagged and listed.** A countersink that goes right through the part (knife edge, no bore left)
    is listed (`features.knife_edges()`, `summary()`) and said by `make_mesh_ready` as a drawing check;
    a spot face that runs out on an inclined face is listed by `spotfaces()` and removed; the report lists
    drillings as the chart does (`... (2 segments)`); `patches.add` of an empty selection warns.

## Addendum 2026-12-11 — midsurface on a real assembly (enclosure bug report of 2026-12-10)

A lid-on-base electronics enclosure from Onshape broke the midsurface in five ways (B1–B5: corner
radii lost, a duplicated mid cylinder, a crash on touching bodies, faces silently dropped by the batch
trim, a hole cut by a discarded extension); the patch of 2026-12-10 fixed those
(`tests/test_midsurface_enclosure_fixes.py`). The items below are the development list that came with it.
Item 6 (stepped thickness overlaps) is superseded by 119.

117. **The midsurface checks itself.** Every extraction ends with two checks, in `report["checks"]` and
    as warnings: *lost area* - pair faces whose interior is not covered by the shell (samples on each
    face, cross-checked by an exact Boolean on faces with at most 400 edges, so a sample landing in a
    hole never decides alone) - and *false holes* - free mid edges that lie on no solid side face or
    bore (seams and bores of the solid are not holes). Run on the round-15 code, the checks name the
    three lost corner radii and the holes they left in the top; on the current code they are empty.
    `checks=False` skips them (large plates).
118. **Reports are per body.** `report["bodies"]` gives faces, pairs, thicknesses, shell/solid mass and
    plate-likeness for each body, and `repr()` prints one line per body (a 140 % assembly ratio hid a
    base at 187 %). Thicknesses are snapped to the shortest decimal (`2.9999999999999942` → `3`).
119. **Stepped plates are one plate with offsets** (`steps="offset"`, default). Pairs that share one
    flush face form a step group; the group's mid faces lie on the reference pair's mid-plane
    (`step_reference="thinnest" | "largest" | "face"`), each face carrying its own thickness and the
    offset of its material mid-plane from the nodes along the face normal. Writers: Nastran `ZOFFS`
    on CQUAD/CTRIA, CalculiX `OFFSET = -offset / thickness` (its reference surface relative to the
    mid-plane), elements whose normal opposes the face's get a twin section with the sign flipped;
    MYSTRAN refuses shell offsets (`validate()`). `mass_properties` places the material at its offset.
    Stepped cantilever on CalculiX: tip stiffness 0.5 %, axial 1.5 %, modes ≤ 0.8 %, mass and CG exact;
    the same mesh without offsets is 29 % off axially. `steps="ignore"` keeps the old overlapping faces
    with the warning.
120. **Chunky regions are left out and given back as masses.** Pairs that share a solid face are one
    plate, judged by the thickness of its largest pair: a plate narrower than 4 x that thickness is a
    chunk; a pad on it is a chunk when narrower than 4 x its height above the plate (a 1.5 mm washer pad
    on a 3 mm plate is plate, a 6 mm boss 16 mm across is not), a thinner region when narrower than
    4 x its own thickness (a counterbore floor; a pocket floor is a plate step). Chunks are left out
    before trimming; each connected region (bosses, standoffs) is reported with volume, centroid and
    box (unless the shell already covers it), and `report["mass_ratio_with_chunks"]` adds them back. `Problem.to_shells(mid,
    chunky_masses=True | "rigid" | "distributing" | "footprint")` puts each region in as a point mass at
    its centroid, coupled to the mid edges its faces map to (or the shell nodes under its footprint).
    `keep_chunky=True` keeps the old behaviour. Lid: 4 bosses listed (593 mm³ each), ratio 1.01 with
    masses. The masses do not stiffen the plate: on the lid, modes with the bosses are up to 6.5 % low.
121. **Mid surfaces of curved pairs are built on the surface, not trimmed out of a Boolean.** Offset
    pairs (drafted walls as cones, tori, spheres, freeform faces at a constant distance) get their mid
    face as the half-thickness offset surface over the two faces' UV overlap; coaxial cylinders give an
    analytic mid cylinder. Tangent-continuous neighbours (a wall running into a corner radius, a tube into
    an elbow, straight or B-spline edges) are *tangent chains*: their mid faces are extended only across
    the sides they do not share, so no extension overhangs along the chain. Pieces past a junction are
    judged by which side of the junction line (in the piece's own surface) they lie on: the near side
    within the other pair's shadow is the connector, the far side within half its thickness is an
    overhang; a pair in the same plane (the strip of a base plate behind a wall) is no junction. Solid
    faces lying in a mid plane (a counterbore floor exactly at mid-depth) split it, so identical
    features come out alike. Drafted box 1°/2°: 9 faces, mass 100.0 %, 16 conformal junctions; torus
    elbow 100.0 %.
122. **Touching bodies: contacts are found, and merged on request.** `midsurface.find_contacts()` lists
    coplanar opposite faces of different bodies (a lid's wall bottoms on a base's rim); by default each
    body is extracted on its own and the report says to tie them in the FE problem. `connect="merge"`
    trims each body against itself plus columns of the other bodies under the contact faces, so the
    lid's walls end on the base plate in one conformal shell (T-junctions inside a face are INTERNAL
    edges, which gmsh meshes conformally: every node on them is shared).
123. **Springs and screws.** `Problem.spring(name, a, b, k)` joins two reference points at the same
    location (CELAS2 / CalculiX SPRING2 per direction; a spring of non-zero length is refused, it would
    not be in moment equilibrium). `Problem.screw(name, a, b, stiffness=None, rotational=None)` joins two
    hole edges: one rigid spider over both, or a spider on each to a common midpoint and a spring
    between (u = F/k exactly on CalculiX).
124. **Shell-ready holes.** `resize_holes(..., keep_seats=False)` fills counterbores and countersinks with
    the bore; `Model.fill_seats()` does that for every seated hole (one recorded op per bore diameter,
    replayed and scripted); `mid.imprint_washers(holes, outer_radius)` splits a ring around each mapped
    hole edge on the mid surface (a face for the screw spider or a contact pressure).
125. **Pairs can be edited and the result taken elsewhere.** `mid.rerun(pairs=..., exclude_pairs=...,
    **options)` extracts again (and rebuilds `.model`); `exclude_pairs` takes face pairs, `Pair`s or a face
    selection. `mid.show(dropped=True, unpaired=True)` shows the pieces the trim threw away and the
    unpaired solid faces. `mid.write_step(path)` names each face `t=3` / `t=6 off=1` and writes a
    `.thickness.csv` / `.json` sidecar (thickness, offset, area, centroid, normal per face);
    `fem.write_shell_deck(mid, path, material, size)` writes a model-only shell deck (`.bdf` / `.inp`;
    in `fem`, as core never imports it).
126. **The install is checked.** `gusset.environment.info()` lists the versions results depend on;
    importing gusset warns when two OCP builds share one environment (`cadquery-ocp` and
    `cadquery-ocp-novtk` overwrite each other file by file) or the OCCT version is not one CI tests (7.8,
    8.0). A gmsh wheel missing its system libraries fails with the package names to install. CI runs
    Python 3.11 / OCCT 7.8 / build123d 0.10 and Python 3.13 / OCCT 8.0 / build123d 0.14.
127. **CalculiX tests skip without ccx** (`@pytest.mark.needs_solver("ccx")`), as MYSTRAN tests do.
128. **Known (2026-12-11).** A rib under a top plate whose ends meet the walls leaves its extension below
    the rib inside the walls ("fins", 4 on the ribbed housing benchmark, flagged as false holes, mass
    +1.1 %). On the enclosure lid the bosses are masses, not stiffness (mode 2 −6.5 % vs tet10); lid on
    base merged: stiffness −2.3 %, modes 2–6 within 3.4 %, but the first (rocking on the 5 mm ears)
    +13.7 %; clamped under the base: stiffness −5.6 %, modes down to −7.1 %. Benchmarks:
    `tests/test_midsurface_benchmarks.py` (faces, mass ratio, junctions, checks per part).

## Addendum 2026-12-21 — round 17: silent errors and wrong shells (bracket evaluation of 2026-12-21)

An independent evaluation of the whole chain (STEP to margins, shells, rotated revision) found places where a
wrong number came out without a word, and shells that fell apart or were too soft. F-numbers: its findings.

129. **A problem keeps up with the geometry or says it cannot (F1).** Selections hold entity ids, and ids are per
    revision. `Problem.build()` first brings every region to the current geometry (`fem/carry.py`): a patch,
    domain or named set is taken as the model holds it now; other selections go through the history maps;
    anything lost, merged or cut to less than a third is a `ProblemError` naming the item. Node and element sets
    of an earlier mesh are refused. `validate()` repeats the flags of patches in use until acknowledged, and says
    when a coupling's faces moved within the part while its reference point stayed.
130. **A part that arrives in other axes needs a decision (F8).** `replace_geometry` returns a `RevisionReport`
    with `.transform` (4x4). A problem with points or vectors in the old axes refuses to build until
    `problem.follow_part()` (points, inertias, loads turn with the part) or `follow_part(loads="global")` (points
    only). Springs with different stiffnesses and partial supports can be turned by quarter turns only; otherwise
    the call is refused whole. `model.move_cs(T)` moves coordinate systems, which are warned about.
131. **The build cache is keyed on content (F2)** (`Problem.digest()`: mesh, sections with materials, couplings,
    masses, springs, supports, steps, loads, raw lines), not on counts and names. `Problem.remove(name)` takes
    something out to define it again; section ids are never handed out twice.
132. **Results belong to a mesh (F3).** Every field of a run carries the mesh digest; `margins`, `write_report`,
    `show`, `recover_stress`, `envelope` and `compare(by="id")` refuse another mesh (`StaleResultError`). The same
    mesh made again has the same digest. The report says when the problem was changed after the run.
133. **`mid.map()` tests whole edges (F4).** A mid edge stands for a solid face when all of it lies on the face
    (or |offset| - t/2 off it, for a reference plane outside the material). Only a face with no such edge (a
    counterbore's wall, a pocket's wall) takes edges near it all along; those are listed in `Mapped.near`.
134. **Said on every run.** `Problem.run()` emits `validate()`'s warnings. New ones: linear tetrahedra (F6; the
    default stays order=1, as CFD meshes use it), elastic constants parked in `extra=` (F17), a modulus or density
    outside the range of real materials (a unit slip). `raw("calculix", ...)` is written (F19); unknown backends
    are refused. Stress recovery refuses models with temperature cards in `raw()` (F7).
135. **Every connected piece needs a support.** `validate()` finds the pieces of the model (elements, couplings,
    springs) and refuses a static step in which one of them is not held.
136. **Stepped plates run on under a wall (F5).** With own material on both sides of the junction the overhang rule
    had no side to go by and dropped the strips under the wall. The own piece next to the strip, on its side, now
    counts. Overhangs are judged against a stepped plate's whole material, not its first region's thickness.
137. **Free ends cut into the plate they stand on (F15).** The straight side of a wall or rib that ends free is
    carried on into the other plate as a splitting line, so the extension beyond it (a "fin") is a piece of its own
    and is dropped; lines left in the plate are removed. Closes the known item of 128 (ribbed housing).
138. **Regions out of the reference plane (F14)** are trimmed in their own mid plane and moved to the reference
    plane, so `step_reference="largest"` and `"face"` keep pocket floors of any depth.
139. **CalculiX ties an offset shell node at the material mid-plane (F12)**; at a node where thickness, offset or
    direction changes it ties the node itself (measured, `fem.checks.action_points`). Spider arms, true reactions
    and the equilibrium check use these points. Before, an in-plane load on an offset plate was 54 % off.
140. **Hole rims under rigid spiders are closed by a stiff disc on CalculiX (F11).** CalculiX ignores shell rotations
    in `*EQUATION` and `*RIGID BODY` without a message, so the plate hinged round the hole (+51 % on a two-bolt
    plate). A fan of shell triangles, same thickness and offset, 1000 x the modulus, brings it to 0.1 % of the
    solid. Closed, flat, free rims only; others are warned about. Stress at those rims is not reported.
141. **What a shell cannot do.** The bracket's shell is 14–24 % softer than the solid as drawn (first mode 9–10 %
    low). MYSTRAN's shells are softer still, so it is the idealisation: about half of it is the R4 fillets a mid
    surface does not have, the rest compact junctions (4–6 mm walls, 50 mm panels). `to_shells` notes the
    fillets left out. `step_reference="largest"` was 2–3 % closer than the default `"thinnest"`.

## Addendum 2026-12-21 (2) — round 18: point masses on CalculiX (F9)

142. **A mass may sit on an RBE3 reference.** CalculiX stops when an element sits on a dependent node
    ("add_sm_st: coefficient should be 0"), and in an RBE3 the reference is the dependent one. Where a reference
    carries a mass or a spring, the same six equations are solved for DOFs of the spider's nodes instead. Done in
    one step this couples every node of the spider to every other (1210 nodes on the bracket's payload: no load
    step finished in 10 min), so the average is taken in stages, exactly: clusters of 10 nodes, then 5 clusters at a
    time (`calculix._averages`). Bracket, 60k nodes, 5 load steps + modes: 127 s (MYSTRAN 640 s), displacements equal
    to 4e-6 at every node, frequencies to 2e-8, bolt forces to 0.0003 N.
143. **Full inertia tensors.** A CalculiX MASS is the same in all directions. The tensor's principal axes sit on an
    extra node q, theta = V diag(sqrt(I1/Ik)) q / L, with one mass I1/L² on it. L is the arm of the coupling:
    rotations in radians next to displacements in mm made SPOOLES pivot (46 s against 5 s on one test). A principal
    inertia of zero (a slender rod) is carried as 1e-6 of the largest.
144. **A mass needs its places in the matrix.** CalculiX looks up x-y, x-z and y-z of a mass's node but reserves them
    only if some element happens to link them through the equations: about one choice of dependent nodes in three
    stopped with "add_sm_ei" (predicted 80 times out of 80). A spring of zero stiffness to a node that moves with
    the mass reserves them always. Found by tests; CalculiX's source was not read.
145. **Units on bushes, on every solver.** A mass or load on a point held only by springs was refused as floating;
    a point is now held in the directions its springs have (`Problem._connectivity_errors`).
146. **Still refused, with the reason:** a tensor on a point with only some rotations fixed (or fixed only in some
    steps); values that are no inertia tensor; a spider with too few free nodes to follow; two masses on spiders with
    the same nodes and the same weights (one body: put the combined mass on one of them).
147. **Known: averaging spiders on shell edges.** CalculiX ties a shell node to the mean of the plate's two faces, so
    the load enters at two lines instead of over the thickness (a solid with its spider on the two edges only gives
    the same). In the plane of the plate the edge is softer than on the solid or MYSTRAN: a unit on one Ø16 hole of a
    6 mm plate turns 11 % further about the hole's axis, that mode is 5 % low (202 against 212 Hz); it does not go
    away with a finer mesh. Rigid spiders are not affected (item 140).
