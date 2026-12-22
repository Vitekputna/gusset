# Geometry preparation — the engineer's short version

Everything below is plain Python; every step is recorded and replays on the next CAD revision
(`m.replace_geometry("rev_C.step")`). Plain numbers are model units; strings carry their own
(`"9 mm"`, `"0.375 in"`).

## Look at the part

```python
import gusset as gs

m = gs.Model("bracket", units="mm-t-s")
m.import_cad("bracket.step")

print(m.features.summary())                 # holes, slots, notches, fillets, chamfers, slivers, ...
print(m.features.holes().table())           # hole chart: "4x Ø9 THRU, CBORE Ø15 x 5 DEEP" + locations
m.features.holes(diameter="9 mm").show()    # highlight; screenshot="holes.png" renders off-screen
m.features.mesh_blockers("4 mm")            # what a 4 mm mesh cannot resolve
```

Finders: `holes(diameter=, through=, max_depth=, counterbore=)`, `slots(width=)`, `notches()`,
`fillets(max_radius=, concave=)`, `chamfers(max_width=)`, `steps(max_height)`, `slivers(max_width)`,
`short_edges(max_length)`, `small_faces(max_area)`, `grooves(max_depth=)` (face grooves: an O-ring
gland cut into a face around a port), `tapered_bores()` (conical bores, under 30° half angle - not
holes). Ranges are `(min, max)`. Each result is a replayable selection (`.faces`, `.nearest(point)`,
`.table()`, `.show()`). `len(holes)` counts hole segments (a cross hole splits a drill in two);
`holes.drillings` groups them like the chart. An unfiltered hole table ends with what it does not
list. One face by position: `m.geometry.face_at((x, y, z))`; one hole by a point:
`holes().nearest(p)` takes the hole whose axis passes nearest (a charted entry point picks that
hole). Selections combine as sets: `a + b` or `a | b` (union), `a & b`, `a - b`; feature lists of one
kind add up the same way (`holes(diameter=6) + holes(diameter=8)`).

Callouts read like the drawing: depths are from the entry plane (where the axis meets a curved entry
face), a drilled depth to the shoulder of the drill point or to a flat/filleted floor, counterbores
and their steps from the same plane (`Ø8 x 25 DEEP, 118° drill point, CBORE Ø20 x 5 DEEP, CBORE Ø12 x
15 DEEP`, the same at both ends `... both ends`), grooves sized (`groove Ø12 x 2 wide`), edge breaks
per end (`C0.5 entry`; another angle than 45° as `0.5 x 32°`) - also on radial and cross-drilled holes,
sized where the axis enters an inclined or curved face. A drilling in pieces (across a bore or a
radial port) reads as one drill; a countersink in a counterbore floor is in the callout,
a counterdrill's conical floor too (`CBORE Ø8 x 6 DEEP (118° floor)`), and so is an entry undercut
(`undercut Ø4.1 x 0.4 entry`: a ring widening into the part, never a chamfer). Two drill points that
meet (a drilled elbow) are two blind drills. `max_depth=` filters on the depth the chart prints. `make_mesh_ready(size, dry_run=True)`
previews; the real run that follows with the same rules reuses its work.

## Make it mesh-ready in one step

```python
m.patches.add("bolt_bearing", m.features.holes(diameter="9 mm").faces)   # loads/BCs live here

r = m.make_mesh_ready("4 mm", dry_run=True)   # what would go, what stays and why
print(r.report["removed"], r.report["kept"], r.report["refused"], r.report["volume_change_pct"])
r.show()                                       # preview geometry

m.make_mesh_ready("4 mm")                      # fillets/chamfers up to 2 mm, holes/slots under Ø2, steps under 1 mm
m.mesh_geometry("4 mm", order=2, merge="auto") # slivers / short edges absorbed by virtual topology
```

Rules are overridable: `holes="6 mm"` (fill everything below Ø6), `fillets=None` (keep all fillets),
`keep=<selection>`. Features touching a patch stay unless `on_patch="drop"`. A feature that cannot be
removed in the first pass (a slot whose floor fillet went first) is tried once more on the result;
what still stays is in `report["refused"]` and in the warning.

Single operations, all with `on_patch="warn"|"refuse"|"drop"` and `dry_run=`:

```python
m.fill_holes(m.features.holes(diameter=("0 mm", "4 mm")))
m.resize_holes(m.features.holes(diameter="6.8 mm"), "6 mm")    # tapping drill -> bolt diameter
m.defeature(m.features.fillets(max_radius="2 mm"))
m.defeature(m.features.slots(width="5 mm"))
```

Holes, bosses, pockets and slots, straight fillets between planes and new bores are edited
topologically (linear time, volume-checked); anything else goes to OpenCASCADE on a reduced part.
A 1000-hole plate fills in 0.1 s and resizes in 1 s.
Filling a bore that other holes end in (a gallery with risers) fills the bore only: the risers then
end at its wall, they are not run on through the far side (`report["method"] == "cavity fill"`).
`fill_seats()` fills counterbores and countersinks; `resize_holes(..., keep_seats=False)` fills them
too. A hole operation given one segment of a drilling (picked by its entry point) works on the whole
drilling, and says so. Where OCC cannot fill a hole alone (drill points that meet, a bore under a
counterdrill's conical floor), the holes are filled together and those that stay are cut again from
their own profiles, as drilled (`report["method"] == "rebuild"`). A counterbore cut into by a
neighbouring hole is part of its hole. A `defeature` that would close a hole's mouth over it (a sealed
cavity) is refused.

## Plate parts → shells

```python
mid = m.midsurface()
print(mid)              # faces, thicknesses (offsets), pairs, shell mass vs solid per body
print(mid.report["checks"])         # lost area / false holes / open corners: empty when the shell is complete
shell = problem.to_shells(mid, chunky_masses=True)   # sections, supports, couplings, loads, steps
print("\n".join(shell.conversion))  # what went where
mid.model.mesh_geometry("4 mm", order=2, dim=2)
shell.run("calculix", "run_shell")
```

`mid.map(solid_faces)` gives the mid faces (oriented) and mid edges standing for any solid faces.

What the midsurface does with real parts:

- **Stepped plates** (a pad, a thicker band flush on one side) become one plate: mid faces on one
  plane, each with its thickness and an offset (Nastran `ZOFFS`, CalculiX `OFFSET`). `mid.section_groups()`
  gives one shell section per (thickness, offset); `step_reference="largest"` puts the plane on the
  biggest part instead of the thinnest. MYSTRAN cannot do shell offsets (refused).
- **Bosses, standoffs, blocks** thicker than a quarter of their extent (and whole tubes with a wall
  thicker than half their mean radius) are left out and listed
  (`mid.report["excluded_chunky"]`, `kind` "chunky"); so are solid lumps no plate stands for (posts,
  blocks: `kind` "lump"). `to_shells(mid, chunky_masses=True)` puts each back as a point mass on the
  holes/edges/face it sat on. They add mass, not stiffness. `keep_chunky=True` keeps the chunky ones
  as faces.
- **Ribs, webs, fins**: a rib is one plate from end to end, also where other ribs cross it; a rib's top
  is not paired with the plate under it, and fins are not paired across the air between them.
- **Corners**: walls meet where their mid planes meet, also when the outer corner is rounded and the
  inner one sharp (or made sharp by `make_mesh_ready`). Two plates that come close and do not meet
  are reported (`checks["open_corners"]` and a warning).
- **Drafted walls, tori, elbows** get mid faces on the offset surface; tangent walls and corner radii
  join without overlaps.
- **Assemblies**: each body is a separate shell; `mid.report["contacts"]` lists where they touch (tie
  them in the problem, e.g. `problem.screw(...)`), or `m.midsurface(connect="merge")` makes one
  conformal shell (a lid's walls end on the base plate).
- **Holes for screws**: `m.fill_seats()` before the midsurface fills counterbores and countersinks to
  the bore (a spider in the bore, not in the seat); `mid.imprint_washers(mid.map(bores), 5)` adds a
  washer ring around each hole on the shell.
- **Not what you wanted?** `mid.show(dropped=True, unpaired=True)` shows what was thrown away and what
  had no partner; `mid.rerun(exclude_pairs=[(a, b)])` or `mid.rerun(pairs=edited_pairs)` extracts again.
- **Take it elsewhere**: `mid.write_step("mid.step")` (faces named `t=3`, `t=6 off=1`, plus a
  `.thickness.csv`), `fem.write_shell_deck(mid, "mid.bdf", "steel", size=4)` (shell deck, no loads).
- **Loads on a plate's end face** become loads on one shell edge: put a coupling on the solid end face
  (`problem.distributing_coupling(...)`); on the shell it carries forces (translations only, said in
  `conversion`; a rounded end's reference off the edge line is said too). A moment there needs a
  rigid coupling.
- **Validate before solving**: shell elements that face opposite ways in one plane (a mid face turned
  over) are an error for CalculiX (it cannot build its shell normals), a warning for Nastran.

```python
mid = m.midsurface(connect="merge")
k = problem.to_shells(mid)
k.screw("M3_1", mid.map(lid_bore), mid.map(base_bore))       # rigid; stiffness=(kx, ky, kz) for a spring
```

## Many parts / many revisions

```python
from gusset import batch

def prep(m):
    m.make_mesh_ready("4 mm")
    m.mesh_geometry("4 mm", order=2, merge="auto")

batch.run(prep, ["a.step", "b.step"], "prep_out")   # one folder per part + summary.md
batch.run(m, ["rev_B.step", "rev_C.step"], "revs")   # replay this model's recorded steps
```

Each part runs in its own process; one that takes over an hour is stopped (`timeout=` seconds,
`None` to wait). Failures are recorded per part and the run continues.

On a new revision a recorded feature is the same one *moved* if the nearest candidate is within the
recorded feature's own size (a hole's diameter), clearly nearer than the next and about the same
diameter (within ×1.5); otherwise it is *gone*: its patch becomes `lost`, a picked hole is skipped.
Gone or resized features raise a `gs.RevisionWarning` (batch status `warn`). `m.replace_geometry()`
and a script from `m.save_script("prep.py")` (`python prep.py rev_C.step`) apply the same rule. The
same part in other assembly coordinates is recognised and replayed with the transform it found, also
when it was made thicker or longer at the same time.

Faces you picked by hand are written into scripts by position and what they were
(`geo.select_at("face", [...], frame=X, like=[...])`), so the script holds for a file whose face order
differs, never takes another kind of face that is now at the point, and takes a face the revision
split as a whole (warned). A picked end face or bottom (all of the
part's outermost faces facing one way) follows the part when it gets longer or thinner; you get a
warning to check it. Filters you picked a feature with (`holes(diameter="9 mm").nearest(p)`) only
made the pick: if the hole is Ø11 on the revision, it is still that hole, with a note.

`replace_geometry` warns when anything came back lost or changed. A generated script checks every
query-defined patch against what it held when recorded, and after every operation what it did to the
patches (`LOG.after`: an operation that empties a patch the recorded run kept is a lost pick), lists
the revision issues at the end and exits with status 3 when a pick was lost or a patch that protected
features is empty (`--allow-lost` to accept). A `face_at` pick only takes a face of the kind it was;
a fillet chain picked as one feature is still found when it grows; a feature the size rule left in
place that a revision takes below the limit is reported when it is removed. After a replay on a moved part the recorded coordinates follow it, so
revisions can be chained (A → moved B → edited C) and scripts written at any point.
`resize_holes` keeps counterbores and countersinks and only re-drills the bore; new bores that would
run into each other or into a hole that stays are refused. A replayed or scripted `make_mesh_ready`
never removes a feature the recorded run kept (a pin its patch no longer covers on the revision): it
stops unless you allow lost features. A recorded query operation
(`fill_holes(m.features.holes(diameter="8.5 mm"))`) is compared with what it took when recorded:
holes it no longer takes (resized, deleted) or new ones it now also takes raise a `RevisionWarning`
(batch `warn`, script "check" lines); so is a recorded fillet / chamfer / slot query, or a
`make_mesh_ready` size rule, that no longer removes a feature it removed (a fillet grown from R2 to
R3). A pad (`imprint_pad`) moves with the part in replay and in a script alike, also onto a plate made
thicker or thinner (a picked face found moved along its normal is said).

STEP files are translated once and cached as BREP (`$GUSSET_CACHE/step`), so re-running a script or
a batch on the same file is fast; `GUSSET_STEP_CACHE=0` turns that off.

`mesh_geometry(size)` gives small holes, bosses and round fillets at least 6 elements around
(`min_per_circle`); OCC defeaturing that does not finish in its time box is refused with the faces
named, and `make_mesh_ready` removes the rest. Progress is logged under `gusset.*`
(`logging.basicConfig(level=logging.INFO)`).

## An FE problem on the next revision

```python
rep = m.replace_geometry("rev_B.step")      # patches replayed, mesh made again
print(p.validate("calculix"))                # the same problem: regions followed, flagged patches listed
if rep.transform is not None:                # the part came in other coordinates
    p.follow_part()                          # points, inertias and load directions turn with the part
    # p.follow_part(loads="global")          # ... or keep force and gravity directions in global axes
    m.move_cs(rep.transform)
```

Name faces with `m.patches.add`: patches follow a revision by their query. Other selections are followed through the
recorded history or refused by name. Results belong to the mesh they were computed on: take margins before
re-meshing (`StaleResultError` otherwise). `p.remove("name")` takes a step, support, coupling, ... out to define it
again.
