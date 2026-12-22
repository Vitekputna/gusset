# gusset

Code-first, solver-agnostic FEA/CFD pre- and postprocessor. Library first, GUI second.

```python
import gusset as gs
from gusset.testing import refmodels

m = gs.Model("bracket", units="mm-t-s")
geo = m.import_cad(refmodels.get("bracket").path)       # STEP / BREP / build123d / OCC
mesh = m.mesh_geometry(size="3 mm", order=2)            # gmsh via the gusset-gmsh plugin
gs.viz.show(mesh, color_by="geom_id", screenshot="mesh.png")
m.save("bracket.gus")                                   # HDF5 native format
```

FEM → Nastran (MSC/NX decks, or run on open-source MYSTRAN), results back as Fields:

```python
from gusset import fem

steel = m.materials.add("steel", E="210 GPa", nu=0.3, rho="7850 kg/m^3")
holes = geo.faces.where(type="cylinder", radius=3.3)
m.patches.add("bolts", holes)
pin = geo.faces.where(type="cylinder", radius=5.0)
m.mesh_geometry(size="3 mm", order=2, local={pin: "1 mm"})
prob = fem.Problem(m)
prob.solid_section("bracket", steel, m.geometry.solids)
spider = prob.distributing_coupling("pin", ref=(3, 25, 30), on=pin)   # RBE3 (alias prob.rbe3)
prob.fix("bolts", m.patches["bolts"], dofs="xyz")
prob.static("pull", loads=[prob.force(spider, (0, 0, "-1 kN"))])
prob.modal("modes", n_modes=6)
print(prob.validate("nastran", "msc"))          # catches spider/constraint mistakes before the solver
prob.export("nastran", "bracket.bdf")           # SOL 101 + SOL 103 decks
res = prob.run("nastran", "run", dialect="mystran")
res["pull"].stress_nodal.max("von_mises"), res["modes"].frequencies
```

See `docs/status.md` for gate status and the review log, `examples/mock_workflow.py` for the target end-to-end API (stages are tagged by build phase)
and `docs/adr/` for design decisions.

## Layout

| package | contents |
|---|---|
| `gusset.core` | geometry (OCP), mesh (structure of arrays), sets/selection, coordinate systems, units, fields, operation history, native IO |
| `gusset.fem` / `gusset.cfd` | problem definitions (never import each other) |
| `gusset.couple` | CFD ↔ FE mapping |
| `gusset.backends.*` | solver writers/readers (Nastran, CalculiX, OpenFOAM, SU2) |
| `gusset.post` | derived quantities, envelopes, margins, reports |
| `gusset.viz` / `gusset.gui` | debug viewer / GUI |
| `plugins/gusset-gmsh` | gmsh mesh engine (GPL, separate distribution) |

## Install (dev)

```bash
pip install -e ".[dev]"
pip install --no-deps -e plugins/gusset-gmsh && pip install gmsh   # GPL mesher plugin
pytest -q
```

System packages (Linux): the gmsh wheel loads `libGLU.so.1`, `libXcursor`, `libXinerama` and `libXft`
(Debian/Ubuntu: `sudo apt-get install libglu1-mesa libxcursor1 libxinerama1 libxft2`; Fedora:
`mesa-libGLU libXcursor libXinerama libXft`). Without them meshing stops with an install hint. Solver
tests need `ccx` (CalculiX, `calculix-ccx`) and/or `mystran` on PATH; they are skipped otherwise.

OCC: one OCP build per environment, and build123d below 0.15 (0.15 replaced OCP by `nanocct`, which gusset
does not support yet; the dependency is capped). `build123d` 0.14 installs `cadquery-ocp-novtk` (OCCT 8.0), older
build123d and other packages may pull `cadquery-ocp` (with VTK): two builds install the same `OCP`
package over each other, and `import gusset` warns when it finds both. Tested on OCCT 7.8 (build123d
0.10) and 8.0 (build123d 0.14); `python -c "import gusset; print(gusset.environment.info())"` prints
what you run on.

Licence: core MIT; `gusset-gmsh` GPL-2.0-or-later (see ADR 0001).
