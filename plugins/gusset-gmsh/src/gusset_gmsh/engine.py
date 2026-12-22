"""gmsh mesh engine for gusset (GPL-2.0-or-later, like gmsh itself).

Geometry is handed to gmsh as a BREP file (OCC versions of gmsh's bundled kernel and OCP may
differ, so shape pointers are never shared). gmsh entity tags are matched back to gusset IDs
with :mod:`gusset.core.geometry.match`.

By default gmsh runs in a separate worker process (``isolate=True``,
``python -I -m gusset_gmsh._worker``): a gmsh crash or hang raises :class:`EngineError`
instead of killing the interpreter, gmsh global options never leak between calls, and user
scripts need no ``if __name__ == "__main__"`` guard. The worker gets only a BREP path and
plain arrays — no OCC objects cross the process boundary.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import threading
from pathlib import Path

import numpy as np

from gusset.core.geometry import match as gmatch
from gusset.core.geometry.shape import Geometry
from gusset.core.mesh.engine import MeshSpec
from gusset.core.mesh.mesh import ElementBlock, Mesh

_LOCK = threading.Lock()

# gmsh element type -> (gusset type, permutation gmsh->canonical VTK order or None)
GMSH_TYPES: dict[int, tuple[str, list[int] | None]] = {
    15: ("point1", None),
    1: ("line2", None),
    8: ("line3", None),
    2: ("tri3", None),
    9: ("tri6", None),
    3: ("quad4", None),
    16: ("quad8", None),
    10: ("quad9", None),
    4: ("tet4", None),
    11: ("tet10", [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]),
    5: ("hex8", None),
    17: ("hex20", [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 9, 16, 18, 19, 17, 10, 12, 14, 15]),
    6: ("wedge6", [0, 2, 1, 3, 5, 4]),
    7: ("pyramid5", None),
}

KIND_DIM = {"vertex": 0, "edge": 1, "face": 2, "solid": 3}

# Every option we touch, with gmsh's default, so in-process runs start from a clean slate.
_DEFAULTS = {
    "Mesh.MeshSizeMax": 1e22, "Mesh.MeshSizeMin": 0.0, "Mesh.MeshSizeFromPoints": 1,
    "Mesh.MeshSizeFromCurvature": 0, "Mesh.MeshSizeExtendFromBoundary": 1,
    "Mesh.RandomSeed": 1, "Mesh.Optimize": 1, "Mesh.ElementOrder": 1,
    "Mesh.SecondOrderLinear": 0, "Mesh.HighOrderOptimize": 0, "Mesh.RecombineAll": 0,
    "Mesh.Algorithm": 6, "Mesh.Algorithm3D": 1, "Mesh.RecombinationAlgorithm": 1,
    "Mesh.SubdivisionAlgorithm": 0, "Geometry.OCCFixDegenerated": 0,
    "Geometry.OCCFixSmallEdges": 0, "Geometry.OCCFixSmallFaces": 0, "Geometry.OCCSewFaces": 0,
}


class EngineError(RuntimeError):
    pass


def _import_gmsh():
    """``import gmsh``, with an install hint when its shared libraries are missing (libGLU, ...)."""
    try:
        import gmsh
    except (ImportError, OSError) as exc:
        from gusset.environment import missing_library_hint

        hint = missing_library_hint(str(exc))
        if hint:
            raise EngineError(f"meshing failed: {hint}") from exc
        raise
    return gmsh


@contextlib.contextmanager
def _session():
    gmsh = _import_gmsh()

    with _LOCK:
        own = not gmsh.isInitialized()
        if own:
            gmsh.initialize(readConfigFiles=False, interruptible=False)
        gmsh.option.setNumber("General.Terminal", 0)
        for k, v in _DEFAULTS.items():
            gmsh.option.setNumber(k, v)
        gmsh.logger.start()
        try:
            gmsh.model.add("gusset")
            yield gmsh
        finally:
            with contextlib.suppress(Exception):
                gmsh.model.remove()
            gmsh.logger.stop()
            if own:
                gmsh.finalize()


class GmshEngine:
    name = "gmsh"

    def __init__(self, isolate: bool | None = None, timeout: float | None = None):
        env = os.environ.get("GUSSET_GMSH_ISOLATE")
        self.isolate = (env != "0") if isolate is None else isolate
        self.timeout = timeout

    def mesh(self, geometry: Geometry, spec: MeshSpec) -> Mesh:
        spec.validate()
        ours = gmatch.signatures(geometry)  # all OCC work stays in this process
        plain = _plain_spec(spec)
        with tempfile.TemporaryDirectory() as tmp:
            brep = str(geometry.write_brep(Path(tmp) / "geo.brep"))
            if not self.isolate:
                return _mesh_file(brep, geometry.size, plain, ours)
            return self._run_isolated(brep, geometry.size, plain, ours)

    def _run_isolated(self, brep, size, plain, ours) -> Mesh:
        import pickle
        import subprocess
        import sys

        job = pickle.dumps({"brep": brep, "size": size, "spec": plain, "ours": ours},
                           protocol=pickle.HIGHEST_PROTOCOL)
        try:
            proc = subprocess.run([sys.executable, "-I", "-m", "gusset_gmsh._worker"], input=job,
                                  capture_output=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            raise EngineError(f"meshing failed: timed out after {self.timeout}s") from None
        if proc.returncode != 0 or not proc.stdout:
            full = proc.stderr.decode(errors="replace")
            from gusset.environment import missing_library_hint

            hint = missing_library_hint(full)
            if hint:  # the worker could not even import gmsh: say what to install, not just "died"
                raise EngineError(f"meshing failed: {hint}")
            raise EngineError(f"meshing failed: gmsh process died (exit code {proc.returncode})\n{full[-800:]}")
        ok, payload = pickle.loads(proc.stdout)
        if not ok:
            from gusset.environment import missing_library_hint

            hint = missing_library_hint(payload)
            raise EngineError(f"meshing failed: {hint}" if hint and "meshing failed" not in payload else payload)
        return payload


def _plain_spec(spec: MeshSpec) -> dict:
    """MeshSpec without object references (picklable across processes)."""
    d = {k: getattr(spec, k) for k in ("size", "size_min", "size_max", "order", "dim", "element",
                                        "curvature_points", "optimize", "seed")}
    d["options"] = dict(spec.options)
    local = []
    for ls in spec.local:
        if ls.target.kind not in KIND_DIM:
            raise EngineError(f"local size target must be a geometry selection, got {ls.target.kind}")
        local.append((KIND_DIM[ls.target.kind], [int(i) for i in ls.target.ids], float(ls.size)))
    d["local"] = local
    merge = []
    for grp in spec.merge:
        if grp.kind not in ("face", "edge"):
            raise EngineError(f"merge groups must be faces or edges, got {grp.kind}")
        if len(grp) >= 2:
            merge.append((KIND_DIM[grp.kind], [int(i) for i in grp.ids]))
    d["merge"] = merge
    return d


def _mesh_file(brep: str, geo_size: float, spec: dict, ours) -> Mesh:
    with _session() as gmsh:
        gmsh.model.occ.importShapes(brep, highestDimOnly=False)
        gmsh.model.occ.synchronize()
        theirs = {}
        for dim in (0, 1, 2, 3):
            tags = [t for _, t in gmsh.model.getEntities(dim)]
            if dim == 0:
                cen = np.array([gmsh.model.getValue(0, t, []) for t in tags]).reshape(-1, 3)
                mass = np.zeros(len(tags))
            else:
                cen = np.array([gmsh.model.occ.getCenterOfMass(dim, t) for t in tags]).reshape(-1, 3)
                mass = np.array([gmsh.model.occ.getMass(dim, t) for t in tags])
                for k in np.flatnonzero(mass == 0):  # degenerated: gmsh's centre is bogus, bbox isn't
                    b = np.asarray(gmsh.model.getBoundingBox(dim, tags[k]))
                    cen[k] = 0.5 * (b[:3] + b[3:])
            theirs[dim] = (tags, mass, cen)
        rep = gmatch.match(ours, theirs, geo_size)
        if not rep.ok:
            raise EngineError(f"could not match gmsh entities to the geometry: {rep.unmatched_engine}")
        inv = {d: {v: k for k, v in m.items()} for d, m in rep.mapping.items()}
        _apply_spec(gmsh, geo_size, spec, inv)
        try:
            if spec["dim"] >= 2:
                gmsh.model.mesh.generate(2)
                _repair_surface_meshes(gmsh, spec, _global_size(spec, geo_size))
            gmsh.model.mesh.generate(spec["dim"])
            if spec["order"] == 2:
                gmsh.model.mesh.setOrder(2)  # NB: the API call does not run Mesh.HighOrderOptimize
                _untangle_high_order(gmsh, spec["dim"], spec["optimize"])
        except EngineError:
            raise
        except Exception as exc:
            log = "\n".join(gmsh.logger.get()[-15:])
            raise EngineError(f"gmsh failed: {exc}\n{log}") from exc
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()
        return _extract(gmsh, rep.mapping, spec["dim"])


def _surface_max_edges(gmsh) -> dict[int, float]:
    ntags, xyz, _ = gmsh.model.mesh.getNodes()  # all nodes: compounds reclassify across entities
    xyz = np.asarray(xyz).reshape(-1, 3)
    idx = np.zeros(int(np.max(ntags)) + 1 if len(ntags) else 1, np.int64)
    idx[np.asarray(ntags, np.int64)] = np.arange(len(ntags))
    out = {}
    for _, tag in gmsh.model.getEntities(2):
        _, etags, enodes = gmsh.model.mesh.getElements(2, tag)
        if not len(etags) or not len(etags[0]):
            continue
        nn = np.asarray(enodes[0], np.int64).reshape(len(etags[0]), -1)[:, :3]
        X = xyz[idx[nn]]
        out[tag] = float(np.linalg.norm(X - X[:, [1, 2, 0]], axis=2).max())
    return out


def _global_size(spec: dict, geo_size: float) -> float:
    size = spec["size"] if spec["size"] is not None else (spec["size_max"] or 0.05 * geo_size)
    return min(size, spec["size_max"]) if spec["size_max"] is not None else size


def _repair_surface_meshes(gmsh, spec: dict, size: float, factor: float = 2.5):
    """Frontal-Delaunay works in the surface's parameter space; on badly parametrised faces
    (e.g. extruded ellipse/BSpline faces) it can return triangles spanning the whole face.
    Detect faces whose triangles are much longer than the requested size and re-mesh them
    with MeshAdapt, which works in 3D."""
    limit = factor * max([size] + [s for *_, s in spec["local"]])
    if limit <= 0:
        return
    bad = [t for t, e in _surface_max_edges(gmsh).items() if e > limit]
    if not bad:
        return
    for t in bad:
        gmsh.model.mesh.setAlgorithm(2, t, 1)
    gmsh.model.mesh.clear()
    gmsh.model.mesh.generate(2)
    still = [t for t, e in _surface_max_edges(gmsh).items() if e > limit]
    if still:
        raise EngineError(f"surface mesh of {len(still)} face(s) has elements far larger than requested "
                          "(bad surface parametrisation); try a smaller size or curvature_points")


def _min_sj(gmsh, dim: int) -> tuple[np.ndarray, np.ndarray]:
    tags, q = [], []
    for _, etags, _ in zip(*gmsh.model.mesh.getElements(dim), strict=True):
        if len(etags):
            tags.append(np.asarray(etags, np.int64))
            q.append(np.asarray(gmsh.model.mesh.getElementQualities(etags, "minSJ")))
    if not tags:
        return np.empty(0, np.int64), np.empty(0)
    return np.concatenate(tags), np.concatenate(q)


def _untangle_high_order(gmsh, dim: int, optimize: bool, threshold: float = 0.1):
    """Curved mid-side nodes can make the Jacobian vanish inside an element (positive at every
    node). Optimise those elements with gmsh's high-order optimiser; straighten what remains."""
    tags, q = _min_sj(gmsh, dim)
    if not len(q) or q.min() >= threshold:
        return
    if optimize:
        for method in ("HighOrder", "HighOrderElastic"):
            gmsh.model.mesh.optimize(method)
            tags, q = _min_sj(gmsh, dim)
            if q.min() > 0:
                return
    bad = tags[q <= 0]
    if not len(bad):
        return
    for e in bad:
        etype, nodes, _, _ = gmsh.model.mesh.getElement(int(e))
        nc = {11: 4, 9: 3}.get(etype)
        if nc is None:
            continue
        edges = ((0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)) if nc == 4 else ((0, 1), (1, 2), (2, 0))
        xyz = {int(n): np.asarray(gmsh.model.mesh.getNode(int(n))[0]) for n in nodes}
        for k, (i, j) in enumerate(edges):
            mid = int(nodes[nc + k])
            gmsh.model.mesh.setNode(mid, list(0.5 * (xyz[int(nodes[i])] + xyz[int(nodes[j])])), [])
    tags, q = _min_sj(gmsh, dim)
    if q.min() <= 0:
        raise EngineError(f"{int((q <= 0).sum())} quadratic elements remain invalid (non-positive Jacobian) "
                          "after optimisation and straightening; refine the mesh near curved faces")


def _apply_spec(gmsh, geo_size: float, spec: dict, inv: dict[int, dict[int, int]]):
    opt = gmsh.option
    size = _global_size(spec, geo_size)
    opt.setNumber("Mesh.MeshSizeMax", size)
    opt.setNumber("Mesh.MeshSizeMin", spec["size_min"] or 0.0)
    opt.setNumber("Mesh.MeshSizeFromPoints", 0)
    opt.setNumber("Mesh.MeshSizeFromCurvature", spec["curvature_points"] or 0)
    opt.setNumber("Mesh.RandomSeed", spec["seed"])
    opt.setNumber("Mesh.Optimize", 1 if spec["optimize"] else 0)
    if spec["order"] == 2:
        opt.setNumber("Mesh.SecondOrderLinear", 0)  # curved mid-side nodes on geometry
        opt.setNumber("Mesh.HighOrderOptimize", 2 if spec["optimize"] else 0)
    if spec["element"] in ("quad", "hex"):
        opt.setNumber("Mesh.RecombineAll", 1)
        opt.setNumber("Mesh.Algorithm", 8)
        if spec["element"] == "hex":
            opt.setNumber("Mesh.SubdivisionAlgorithm", 2)
    for dim, ids in spec.get("merge", []):
        tags = [inv[dim][i] for i in ids if i in inv[dim]]
        if len(tags) >= 2:
            gmsh.model.mesh.setCompound(dim, tags)
    opt.setNumber("Mesh.CompoundClassify", 1)  # elements go back to their original faces/edges
    fields = []
    for dim, ids, lsize in spec["local"]:
        tags = [inv[dim][i] for i in ids if i in inv[dim]]
        if not tags:
            continue
        f = gmsh.model.mesh.field.add("Constant")
        key = {0: "PointsList", 1: "CurvesList", 2: "SurfacesList", 3: "VolumesList"}[dim]
        gmsh.model.mesh.field.setNumbers(f, key, tags)
        gmsh.model.mesh.field.setNumber(f, "VIn", lsize)
        gmsh.model.mesh.field.setNumber(f, "VOut", 1e22)
        gmsh.model.mesh.field.setNumber(f, "IncludeBoundary", 1)
        fields.append(f)
        if lsize < size and dim in (0, 1, 2):
            # graded back to the global size over two global sizes: without it gmsh interpolates the
            # small size across every neighbouring face (50 small holes refined a whole plate: 627k tets)
            dist = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(dist, {0: "PointsList", 1: "CurvesList", 2: "SurfacesList"}[dim], tags)
            if dim == 2:
                gmsh.model.mesh.field.setNumber(dist, "Sampling", 20)
            else:
                gmsh.model.mesh.field.setNumber(dist, "Sampling", 40)
            th = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(th, "InField", dist)
            gmsh.model.mesh.field.setNumber(th, "SizeMin", lsize)
            gmsh.model.mesh.field.setNumber(th, "SizeMax", size)
            gmsh.model.mesh.field.setNumber(th, "DistMin", 0.0)
            gmsh.model.mesh.field.setNumber(th, "DistMax", 2.0 * size)
            fields.append(th)
    if fields:
        opt.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)  # sizes come from the fields (graded)
        # background = min(global size, local sizes); local sizes may also coarsen
        g = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(g, "F", repr(float(size)))
        coarse = [s for _, _, s in spec["local"] if s > size]
        fmin = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(fmin, "FieldsList", fields + ([] if coarse else [g]))
        gmsh.model.mesh.field.setAsBackgroundMesh(fmin)
        if coarse:
            opt.setNumber("Mesh.MeshSizeMax", max(coarse))
    for k, v in spec["options"].items():
        if isinstance(v, str):
            opt.setString(k, v)
        else:
            opt.setNumber(k, float(v))


def _extract(gmsh, tagmap, max_dim: int) -> Mesh:
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    node_tags = np.asarray(node_tags, dtype=np.int64)
    order = np.argsort(node_tags)
    node_tags = node_tags[order]
    xyz = np.asarray(coords, dtype=float).reshape(-1, 3)[order]
    node_geom = np.full((len(node_tags), 2), -1, dtype=np.int64)
    index_of = np.full(node_tags.max() + 1 if len(node_tags) else 1, -1, dtype=np.int64)
    index_of[node_tags] = np.arange(len(node_tags))
    mesh = Mesh(node_tags, xyz, node_geom)
    blocks: dict[str, list] = {}
    for dim in range(0, max_dim + 1):
        for _, tag in gmsh.model.getEntities(dim):
            gid = tagmap[dim].get(tag, -1)
            ntags, _, _ = gmsh.model.mesh.getNodes(dim, tag, includeBoundary=False)
            if len(ntags):
                node_geom[index_of[np.asarray(ntags, dtype=np.int64)]] = (dim, gid)
            etypes, etags, enodes = gmsh.model.mesh.getElements(dim, tag)
            for et_, eids, ens in zip(etypes, etags, enodes, strict=True):
                if et_ not in GMSH_TYPES:
                    raise EngineError(f"unsupported gmsh element type {et_}")
                name, perm = GMSH_TYPES[et_]
                eids = np.asarray(eids, dtype=np.int64)
                conn = index_of[np.asarray(ens, dtype=np.int64)].reshape(len(eids), -1)
                if perm is not None:
                    conn = conn[:, perm]
                blocks.setdefault(name, []).append((eids, conn, np.tile([dim, gid], (len(eids), 1))))
    for name, parts in blocks.items():
        mesh._append_block(ElementBlock(
            name, np.concatenate([p[0] for p in parts]), np.vstack([p[1] for p in parts]),
            np.vstack([p[2] for p in parts])))
    mesh.node_geom = node_geom
    return mesh
