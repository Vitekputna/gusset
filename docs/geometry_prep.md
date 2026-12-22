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
`short_edges(max_length)`, `small_faces(max_area)`. Ranges are `(min, max)`. Each result is a
replayable selection (`.faces`, `.nearest(point)`, `.table()`, `.show()`). `len(holes)` counts hole
segments (a cross hole splits a drill in two); `holes.drillings` groups them like the chart.

Callouts read like the drawing: depths are from the entry plane (where the axis meets a curved entry
face), a drilled depth to the shoulder of the drill point or to a flat/filleted floor, counterbores
and their steps from the same plane (`Ø8 x 25 DEEP, 118° drill point, CBORE Ø20 x 5 DEEP, CBORE Ø12 x
15 DEEP`, the same at both ends `... both ends`), grooves sized (`groove Ø12 x 2 wide`), edge breaks
per end (`C0.5 entry`; another angle than 45° as `0.5 x 32°`) - also on radial and cross-drilled holes,
sized where the axis enters an inclined or curved face. A drilling in pieces (across a bore) reads as
one drill. `max_depth=` filters on the depth the chart prints. `make_mesh_ready(size, dry_run=True)`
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
`keep=<selection>`. Features touching a patch stay unless `on_patch="drop"`.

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

## Plate parts → shells

```python
mid = m.midsurface()
print(mid)              # faces, thicknesses (offsets), pairs, shell mass vs solid per body
print(mid.report["checks"])         # lost area / false holes: empty when the shell is complete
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
- **Bosses, standoffs, blocks** thicker than a quarter of their extent are left out and listed
  (`mid.report["excluded_chunky"]`); `to_shells(mid, chunky_masses=True)` puts each back as a point mass
  on the holes/edges it sat on. They add mass, not stiffness. `keep_chunky=True` keeps them as faces.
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
stops unless you allow lost features.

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
