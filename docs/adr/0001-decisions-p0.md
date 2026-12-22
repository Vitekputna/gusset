# ADR 0001 — P0 foundational decisions

Status: **Proposed** (defaults taken while building; confirm or override)
Date: 2026-11-19

## 1. Name
Working name `gusset` (a plate that joins members: CAD ↔ mesh ↔ solvers ↔ coupling).
Rename is a mechanical find/replace while the project is pre-release.

## 2. Python version
`>=3.11`. Gives `Self`, `StrEnum`, exception groups and faster CPython. Development and CI on 3.11 and 3.13.

## 3. OCC binding
**OCP** is what the core wraps (`TopoDS_Shape` directly, via a small OCCT 7/8 compat shim in
`core/geometry/_occ.py`). It is pulled in through `build123d`, a hard dependency because it
selects the right OCP wheel (`cadquery-ocp` / `cadquery-ocp-novtk`) per platform; build123d
objects are accepted as input (anything with `.wrapped`) and build123d generates the reference parts. Reason: OCP is a thin, complete binding that build123d and
CadQuery both sit on; wrapping it ourselves keeps us independent of either API's churn.

## 4. Native file format
HDF5 (`h5py`), extension `.gus`, schema version stored in `/meta@schema_version`.
Geometry stored as OCC BREP text blob, mesh as structure-of-arrays datasets, sets/CS/fields as
groups, model metadata and operation history as JSON attributes. Readers refuse newer major
schema versions and migrate older ones.

## 5. Licence
**MIT core** + **GPL-2.0-or-later plugin** `gusset-gmsh` (separate distribution in `plugins/`),
discovered through the `gusset.mesh_engines` entry point. OCC is LGPL-2.1 (fine for MIT).
Consequences:
- the core never imports `gmsh`; it defines a `MeshEngine` protocol;
- anyone distributing core + gmsh plugin together distributes a GPL combination (fine for
  open-source use; keeps the core embeddable elsewhere);
- a second mesh engine (e.g. Netgen, LGPL) can be added without touching the core.

Alternative rejected for now: whole project GPL — simpler, but a one-way door once others contribute.

## 6. Mesh data layout
Structure of arrays. Nodes: `ids (N,) int64`, `xyz (N,3) float64`, geometric classification
`(dim, entity id)` per node. Elements in homogeneous blocks per type: `ids (E,) int64`,
`conn (E,k) int64` *node indices* (not IDs), `geom (E,2)` = (dim, entity id).
Canonical node ordering inside an element = VTK ordering; engines and backends permute at the
boundary (gmsh tet10 swaps nodes 8/9; Nastran CHEXA20 reorders mid-edge nodes).

## 7. Package boundaries
`gusset.core` (geometry, mesh, sets, CS, units, materials, fields, mapping, history) ·
`gusset.fem` · `gusset.cfd` · `gusset.couple` · `gusset.backends.*` · `gusset.post` · `gusset.gui`.
`fem` and `cfd` never import each other — enforced by `tests/test_architecture.py`.

## 8. Script format versioning
Every saved model and every generated script header carries `gusset_api = "<major>.<minor>"`.
