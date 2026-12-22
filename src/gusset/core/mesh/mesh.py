"""Mesh as structure-of-arrays.

Nodes: ``node_ids (N,)``, ``xyz (N,3)``, ``node_geom (N,2)`` = (dim, geometry entity id) the node
is classified on (-1, -1 if unknown).
Elements: homogeneous :class:`ElementBlock` s; ``conn`` holds *node indices* (rows of ``xyz``),
``geom (E,2)`` = (dim, geometry entity id) the element is classified on.
Element and node IDs are unique across the whole mesh.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from ..sets import EntitySet
from . import elements as et

GEOM_DIM = {"vertex": 0, "edge": 1, "face": 2, "solid": 3}


@dataclass
class ElementBlock:
    type: et.ElementType
    ids: np.ndarray  # (E,) int64
    conn: np.ndarray  # (E, k) int64 node *indices*
    geom: np.ndarray  # (E, 2) int64 (dim, entity id)

    def __post_init__(self):
        self.type = et.get(self.type)
        self.ids = np.asarray(self.ids, dtype=np.int64).ravel()
        self.conn = np.asarray(self.conn, dtype=np.int64).reshape(-1, self.type.n_nodes)
        if self.geom is None:
            self.geom = np.full((len(self.ids), 2), -1, dtype=np.int64)
        self.geom = np.asarray(self.geom, dtype=np.int64).reshape(-1, 2)
        if not (len(self.ids) == len(self.conn) == len(self.geom)):
            raise ValueError("ids, conn and geom must have the same number of rows")

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def dim(self) -> int:
        return self.type.dim


class Mesh:
    def __init__(self, node_ids, xyz, node_geom=None, blocks: Iterable[ElementBlock] = ()):
        self.node_ids = np.asarray(node_ids, dtype=np.int64).ravel()
        self.xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
        if len(self.node_ids) != len(self.xyz):
            raise ValueError("node_ids and xyz length differ")
        self.node_geom = (np.full((len(self.node_ids), 2), -1, dtype=np.int64) if node_geom is None
                          else np.asarray(node_geom, dtype=np.int64).reshape(-1, 2))
        self.blocks: list[ElementBlock] = []
        self.geometry_revision: int | None = None  # revision of the geometry it was made from
        self._node_lookup = None
        self._elem_lookup = None
        for b in blocks:
            self._append_block(b)

    # ---- construction -------------------------------------------------------------
    @classmethod
    def empty(cls) -> Mesh:
        return cls(np.empty(0, np.int64), np.empty((0, 3)))

    def _append_block(self, block: ElementBlock) -> ElementBlock:
        if len(block) and (block.conn.min() < 0 or block.conn.max() >= self.n_nodes):
            raise IndexError("element connectivity refers to node indices out of range")
        self.blocks.append(block)
        self._elem_lookup = None
        return block

    def add_block(self, type, conn, ids=None, geom=None, *, conn_is_ids: bool = False) -> ElementBlock:  # noqa: A002
        """Add a block of elements. ``conn`` holds node indices, or node IDs if ``conn_is_ids``."""
        t = et.get(type)
        conn = np.asarray(conn, dtype=np.int64).reshape(-1, t.n_nodes)
        if conn_is_ids:
            conn = self.node_index(conn.ravel()).reshape(conn.shape)
        if ids is None:
            start = self.max_element_id() + 1
            ids = np.arange(start, start + len(conn), dtype=np.int64)
        if geom is not None:
            geom = np.asarray(geom, dtype=np.int64)
            if geom.shape == (2,):
                geom = np.tile(geom, (len(conn), 1))
        block = ElementBlock(t, ids, conn, geom)
        existing = self.element_ids()
        if np.intersect1d(existing, block.ids).size:
            raise ValueError("element ids clash with existing elements")
        return self._append_block(block)

    # ---- nodes --------------------------------------------------------------------
    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    def nodes(self) -> EntitySet:
        return EntitySet("node", self.node_ids, owner=self)

    def node_index(self, ids) -> np.ndarray:
        """Row indices of node IDs (raises KeyError on unknown IDs)."""
        q = ids.ids if isinstance(ids, EntitySet) else np.asarray(ids, dtype=np.int64).ravel()
        if self._node_lookup is None:
            order = np.argsort(self.node_ids, kind="stable")
            self._node_lookup = (self.node_ids[order], order)
        s, order = self._node_lookup
        pos = np.clip(np.searchsorted(s, q), 0, max(len(s) - 1, 0))
        if len(s) == 0 or not np.all(s[pos] == q):
            bad = q[(s[pos] != q)] if len(s) else q
            raise KeyError(f"unknown node ids {bad[:10].tolist()}")
        return order[pos]

    def coords(self, node_ids) -> np.ndarray:
        return self.xyz[self.node_index(node_ids)]

    # ---- elements -----------------------------------------------------------------
    @property
    def n_elements(self) -> int:
        return sum(len(b) for b in self.blocks)

    def element_ids(self, dim: int | None = None) -> np.ndarray:
        parts = [b.ids for b in self.blocks if dim is None or b.dim == dim]
        return np.concatenate(parts) if parts else np.empty(0, np.int64)

    def max_element_id(self) -> int:
        ids = self.element_ids()
        return int(ids.max()) if len(ids) else 0

    def max_node_id(self) -> int:
        return int(self.node_ids.max()) if self.n_nodes else 0

    def elements(self, dim: int | None = None, type: str | None = None) -> EntitySet:  # noqa: A002
        parts = [b.ids for b in self.blocks
                 if (dim is None or b.dim == dim) and (type is None or b.type.name == type)]
        return EntitySet("element", np.concatenate(parts) if parts else (), owner=self)

    def iter_blocks(self, dim: int | None = None) -> Iterator[ElementBlock]:
        return (b for b in self.blocks if dim is None or b.dim == dim)

    @property
    def dim(self) -> int:
        return max((b.dim for b in self.blocks if len(b)), default=0)

    def _lookup(self):
        if self._elem_lookup is None:
            ids = [b.ids for b in self.blocks]
            blk = [np.full(len(b), i, np.int64) for i, b in enumerate(self.blocks)]
            row = [np.arange(len(b), dtype=np.int64) for b in self.blocks]
            ids = np.concatenate(ids) if ids else np.empty(0, np.int64)
            blk = np.concatenate(blk) if blk else np.empty(0, np.int64)
            row = np.concatenate(row) if row else np.empty(0, np.int64)
            order = np.argsort(ids, kind="stable")
            self._elem_lookup = (ids[order], blk[order], row[order])
        return self._elem_lookup

    def locate_elements(self, ids) -> tuple[np.ndarray, np.ndarray]:
        """(block index, row) for each element id."""
        q = ids.ids if isinstance(ids, EntitySet) else np.asarray(ids, dtype=np.int64).ravel()
        s, blk, row = self._lookup()
        pos = np.clip(np.searchsorted(s, q), 0, max(len(s) - 1, 0))
        if len(s) == 0 or not np.all(s[pos] == q):
            raise KeyError("unknown element ids")
        return blk[pos], row[pos]

    def element_types(self, ids) -> list[str]:
        blk, _ = self.locate_elements(ids)
        return [self.blocks[b].type.name for b in blk]

    # ---- geometry classification -----------------------------------------------------
    def elements_on(self, kind: str, entity_ids, dim: int | None = None) -> EntitySet:
        """Elements classified on the given geometry entities.

        ``kind`` is a geometry kind (``face``, ``solid``, ...). ``entity_ids`` may be an
        :class:`EntitySet` of that kind. By default returns elements of the entity's own
        dimension (e.g. surface elements on faces, volume elements in solids).
        """
        if isinstance(entity_ids, EntitySet):
            if entity_ids.kind != kind:
                raise TypeError(f"expected a {kind} set, got {entity_ids.kind}")
            entity_ids = entity_ids.ids
        gdim = GEOM_DIM[kind]
        want = np.asarray(list(entity_ids) if not isinstance(entity_ids, np.ndarray) else entity_ids,
                          dtype=np.int64)
        parts = []
        for b in self.blocks:
            if dim is not None and b.dim != dim:
                continue
            if dim is None and b.dim != gdim:
                continue
            mask = (b.geom[:, 0] == gdim) & np.isin(b.geom[:, 1], want)
            parts.append(b.ids[mask])
        return EntitySet("element", np.concatenate(parts) if parts else (), owner=self)

    def nodes_of(self, elements: EntitySet | Iterable[int]) -> EntitySet:
        blk, row = self.locate_elements(elements)
        idx = []
        for bi in np.unique(blk):
            b = self.blocks[bi]
            idx.append(b.conn[row[blk == bi]].ravel())
        idx = np.concatenate(idx) if idx else np.empty(0, np.int64)
        return EntitySet("node", self.node_ids[np.unique(idx)], owner=self)

    def nodes_on(self, kind: str, entity_ids) -> EntitySet:
        """Nodes on geometry entities, *including* their boundaries (e.g. face edges)."""
        if kind == "vertex":
            ids = entity_ids.ids if isinstance(entity_ids, EntitySet) else np.asarray(entity_ids)
            mask = (self.node_geom[:, 0] == 0) & np.isin(self.node_geom[:, 1], ids)
            return EntitySet("node", self.node_ids[mask], owner=self)
        els = self.elements_on(kind, entity_ids)
        if not len(els):
            return EntitySet("node", (), owner=self)
        return self.nodes_of(els)

    def connectivity(self, element_id: int) -> np.ndarray:
        """Node IDs of one element (canonical VTK ordering)."""
        blk, row = self.locate_elements([element_id])
        return self.node_ids[self.blocks[blk[0]].conn[row[0]]]

    # ---- measures -----------------------------------------------------------------
    def measure(self, dim: int | None = None) -> dict[int, float]:
        """Total length/area/volume per dimension, from corner nodes (straight-sided)."""
        out: dict[int, float] = {}
        for b in self.blocks:
            if dim is not None and b.dim != dim:
                continue
            out[b.dim] = out.get(b.dim, 0.0) + float(_block_measure(self.xyz, b).sum())
        return out

    def element_measures(self, block: ElementBlock) -> np.ndarray:
        return _block_measure(self.xyz, block)

    def centroids(self, block: ElementBlock) -> np.ndarray:
        nc = block.type.n_corners
        return self.xyz[block.conn[:, :nc]].mean(axis=1)

    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        return self.xyz.min(axis=0), self.xyz.max(axis=0)

    # ---- housekeeping ---------------------------------------------------------------
    def digest(self) -> str:
        """Identity of the mesh by content (nodes, elements, geometry association): results and built
        models carry it, so data of one mesh is never read on another. The same mesh made again has
        the same digest. Not cached: a mesh edited in place is another mesh."""
        import hashlib

        h = hashlib.blake2b(digest_size=12)
        for a in (self.node_ids, self.xyz):
            h.update(np.ascontiguousarray(a).tobytes())
        for b in self.blocks:
            h.update(b.type.name.encode())
            for a in (b.ids, b.conn, b.geom):
                h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()

    def validate(self) -> list[str]:
        issues = []
        if len(np.unique(self.node_ids)) != self.n_nodes:
            issues.append("duplicate node ids")
        eids = self.element_ids()
        if len(np.unique(eids)) != len(eids):
            issues.append("duplicate element ids")
        used = np.zeros(self.n_nodes, bool)
        for b in self.blocks:
            if len(b) and (b.conn.min() < 0 or b.conn.max() >= self.n_nodes):
                issues.append(f"{b.type.name}: connectivity out of range")
                continue
            used[b.conn.ravel()] = True
            if b.dim == 3 and len(b) and b.type.order == 1:  # quadratic: Jacobian check below
                v = _block_measure(self.xyz, b)
                if np.any(v <= 0):
                    issues.append(f"{b.type.name}: {int(np.sum(v <= 0))} inverted/degenerate elements")
        from .quality import invalid_elements

        for name, bad in invalid_elements(self).items():
            issues.append(f"{name}: {len(bad)} elements with non-positive Jacobian inside the element "
                          f"(curved mid-side nodes), ids {bad[:8].tolist()}")
        if self.n_nodes and not used.all():
            issues.append(f"{int((~used).sum())} orphan nodes")
        dup = self.coincident_nodes()
        if len(dup):
            issues.append(f"{len(dup)} coincident node pairs (disconnected parts? see Model.glue())")
        return issues

    def coincident_nodes(self, tol: float | None = None) -> np.ndarray:
        """Pairs of distinct node IDs closer than ``tol`` (default 1e-9 x bounding size)."""
        if self.n_nodes < 2:
            return np.empty((0, 2), np.int64)
        from scipy.spatial import cKDTree

        lo, hi = self.bounding_box()
        tol = 1e-9 * max(float(np.linalg.norm(hi - lo)), 1e-300) if tol is None else tol
        pairs = cKDTree(self.xyz).query_pairs(tol, output_type="ndarray")
        return self.node_ids[pairs] if len(pairs) else np.empty((0, 2), np.int64)

    def summary(self) -> dict:
        counts: dict[str, int] = {}
        for b in self.blocks:
            counts[b.type.name] = counts.get(b.type.name, 0) + len(b)
        return {"nodes": self.n_nodes, "elements": counts}

    def __repr__(self) -> str:
        s = self.summary()
        return f"<Mesh nodes={s['nodes']} elements={s['elements']}>"

    # ---- interop ------------------------------------------------------------------
    def to_pyvista(self, dim: int | None = None):
        """pyvista UnstructuredGrid with cell data ``element_id``, ``geom_dim``, ``geom_id``."""
        import pyvista as pv

        cells, types, eid, gd, gi = [], [], [], [], []
        for b in self.blocks:
            if (dim is not None and b.dim != dim) or not len(b):
                continue
            k = b.type.n_nodes
            if b.type.name == "point1":
                continue
            c = np.hstack([np.full((len(b), 1), k, np.int64), b.conn])
            cells.append(c.ravel())
            types.append(np.full(len(b), b.type.vtk_id, np.uint8))
            eid.append(b.ids)
            gd.append(b.geom[:, 0])
            gi.append(b.geom[:, 1])
        if not cells:
            return pv.UnstructuredGrid()
        grid = pv.UnstructuredGrid(np.concatenate(cells), np.concatenate(types), self.xyz)
        grid.cell_data["element_id"] = np.concatenate(eid)
        grid.cell_data["geom_dim"] = np.concatenate(gd)
        grid.cell_data["geom_id"] = np.concatenate(gi)
        grid.point_data["node_id"] = self.node_ids
        return grid

    def to_meshio(self):
        import meshio

        names = {"line2": "line", "line3": "line3", "tri3": "triangle", "tri6": "triangle6",
                 "quad4": "quad", "quad8": "quad8", "quad9": "quad9", "tet4": "tetra",
                 "tet10": "tetra10", "hex8": "hexahedron", "hex20": "hexahedron20",
                 "hex27": "hexahedron27", "wedge6": "wedge", "wedge15": "wedge15",
                 "pyramid5": "pyramid", "pyramid13": "pyramid13", "point1": "vertex"}
        cells = [(names[b.type.name], b.conn) for b in self.blocks if len(b)]
        cell_data = {
            "element_id": [b.ids for b in self.blocks if len(b)],
            "geom_dim": [b.geom[:, 0] for b in self.blocks if len(b)],
            "geom_id": [b.geom[:, 1] for b in self.blocks if len(b)],
        }
        return meshio.Mesh(self.xyz, cells, point_data={"node_id": self.node_ids},
                           cell_data=cell_data)


def _tet_vol(p0, p1, p2, p3):
    return np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0) / 6.0


def _block_measure(xyz: np.ndarray, b: ElementBlock) -> np.ndarray:
    c = b.conn
    P = [xyz[c[:, i]] for i in range(b.type.n_corners)]
    fam = b.type.family
    if fam == "point":
        return np.zeros(len(b))
    if fam == "line":
        return np.linalg.norm(P[1] - P[0], axis=1)
    if fam == "tri":
        return 0.5 * np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0]), axis=1)
    if fam == "quad":
        return 0.5 * np.linalg.norm(np.cross(P[2] - P[0], P[3] - P[1]), axis=1)
    if fam == "tet":
        return _tet_vol(*P)
    if fam == "hex":
        # 6-tet decomposition around the 0-6 diagonal (exact for trilinear parallelepipeds)
        t = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]
        return sum(_tet_vol(P[a], P[b_], P[c_], P[d]) for a, b_, c_, d in t)
    if fam == "wedge":
        # VTK wedge: right-hand normal of (0,1,2) points *away* from (3,4,5), so a valid
        # element has tet(0,1,2,3) < 0; report positive volume for valid elements.
        t = [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)]
        return -sum(_tet_vol(P[a], P[b_], P[c_], P[d]) for a, b_, c_, d in t)
    if fam == "pyramid":
        return _tet_vol(P[0], P[1], P[2], P[4]) + _tet_vol(P[0], P[2], P[3], P[4])
    raise ValueError(fam)
