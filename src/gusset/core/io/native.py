"""Native ``.gus`` format: one HDF5 file per model.

Layout (schema 0.1)::

    /                 attrs: format, schema_version, gusset_api, name, units
    /geometry         attrs: name, length_unit, revision; dataset brep (OCC BREP text)
    /mesh/nodes       datasets ids, xyz, geom
    /mesh/blocks/NNN  attrs type; datasets ids, conn, geom
    /sets/NNN         attrs name, kind; dataset ids
    /cs/NNN           attrs id, name, kind, parent; datasets origin, axes
    /fields/NNN       attrs name, location, components, quantity, unit, cs, extensive, meta
                      datasets ids, values, [points]
    /patches/NNN      attrs name, kind (face|solid), role, recipe, stage, status, notes, move
                      datasets ids, defined_ids
    /attributes       attr json
    /stages/NNN       BREP of the geometry after each operation since the last import
    /ops              attr json (replayable geometry-operation log)
    /history          attr json

Writes go to a temporary file that atomically replaces the target only on success.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np

SCHEMA_VERSION = "0.1"
FORMAT = "gusset"


class FormatError(IOError):
    pass


def encode_value(v):
    """JSON-safe, type-preserving encoding of attribute values (no silent str() fallback)."""
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    if isinstance(v, (list, tuple)):
        return {"__seq__": "tuple" if isinstance(v, tuple) else "list", "items": [encode_value(x) for x in v]}
    if isinstance(v, np.ndarray):
        return {"__nd__": v.tolist(), "dtype": str(v.dtype)}
    if isinstance(v, dict):
        return {"__dict__": {str(k): encode_value(x) for k, x in v.items()}}
    if hasattr(v, "magnitude") and hasattr(v, "units"):  # pint quantity
        return {"__q__": [encode_value(v.magnitude), str(v.units)]}
    raise FormatError(f"cannot store attribute value of type {type(v).__name__}: {v!r}")


def decode_value(v):
    if isinstance(v, dict):
        if "__seq__" in v:
            items = [decode_value(x) for x in v["items"]]
            return tuple(items) if v["__seq__"] == "tuple" else items
        if "__nd__" in v:
            return np.asarray(v["__nd__"], dtype=v["dtype"])
        if "__dict__" in v:
            return {k: decode_value(x) for k, x in v["__dict__"].items()}
        if "__q__" in v:
            from ..units import ureg

            return ureg().Quantity(decode_value(v["__q__"][0]), v["__q__"][1])
    return v


def _major(v: str) -> int:
    return int(v.split(".")[0])


def _validate(model) -> None:
    for cs in model.cs:
        par = cs.parent
        if par is not None and (par.id not in model.cs or model.cs[par.id] is not par):
            raise FormatError(f"coordinate system {cs.id} has a parent that is not registered in the model")
    if model.mesh is not None and model.geometry is not None and \
            model.mesh.geometry_revision not in (None, model.geometry.revision):
        raise FormatError("mesh belongs to an older geometry revision; re-mesh before saving")


def save_model(model, path) -> Path:
    path = Path(path)
    _validate(model)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent or ".")
    os.close(fd)
    try:
        _write(model, tmp)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def _brep_bytes(geo) -> np.ndarray:
    return np.frombuffer(geo.to_brep_string().encode(), dtype=np.uint8)


def _write(model, path) -> None:
    from ..model import API_VERSION

    u = model.units
    with h5py.File(path, "w") as h:
        h.attrs.update(format=FORMAT, schema_version=SCHEMA_VERSION, gusset_api=API_VERSION,
                       name=model.name, units=u.name,
                       unit_bases=json.dumps([u.name, u.length, u.mass, u.time, u.temperature]),
                       meta=json.dumps(model.meta, default=str))
        if model.geometry is not None:
            g = h.create_group("geometry")
            g.attrs.update(name=model.geometry.name or "", length_unit=model.geometry.length_unit,
                           revision=model.geometry.revision)
            g.create_dataset("brep", data=_brep_bytes(model.geometry), compression="gzip")
            for k, sg in enumerate(model._stages[:-1]):  # last stage == current geometry
                h.create_dataset(f"stages/{k:04d}", data=_brep_bytes(sg), compression="gzip")
                h[f"stages/{k:04d}"].attrs["revision"] = sg.revision
            h.attrs["ops"] = json.dumps({"stage": model._stage, "ops": model._ops,
                                         "created": {str(s): {r: v.tolist() for r, v in d.items()}
                                                     for s, d in model._created.items()}}, default=str)
        if model.mesh is not None:
            m = model.mesh
            n = h.create_group("mesh/nodes")
            n.create_dataset("ids", data=m.node_ids, compression="gzip")
            n.create_dataset("xyz", data=m.xyz, compression="gzip")
            n.create_dataset("geom", data=m.node_geom, compression="gzip")
            h["mesh"].attrs["geometry_revision"] = -1 if m.geometry_revision is None else m.geometry_revision
            for i, b in enumerate(m.blocks):
                bg = h.create_group(f"mesh/blocks/{i:04d}")
                bg.attrs["type"] = b.type.name
                bg.create_dataset("ids", data=b.ids, compression="gzip")
                bg.create_dataset("conn", data=b.conn, compression="gzip")
                bg.create_dataset("geom", data=b.geom, compression="gzip")
        for i, (name, s) in enumerate(model.sets.items()):
            sg = h.create_group(f"sets/{i:04d}")
            sg.attrs.update(name=name, kind=s.kind)
            if s.recipe is not None:
                sg.attrs["recipe"] = json.dumps(s.recipe, default=str)
            sg.create_dataset("ids", data=s.ids)
        for cs in model.cs:
            if cs.id == 0:
                continue
            cg = h.create_group(f"cs/{cs.id:06d}")
            cg.attrs.update(id=cs.id, name=cs.name or "", kind=cs.kind,
                            parent=-1 if cs.parent is None else cs.parent.id)
            cg.create_dataset("origin", data=cs.origin)
            cg.create_dataset("axes", data=cs.axes)
        for i, f in enumerate(model.fields.values()):
            fg = h.create_group(f"fields/{i:04d}")
            fg.attrs.update(name=f.name, location=f.location.value,
                            components=json.dumps(list(f.components)),
                            quantity=f.quantity or "", unit=f.unit or "", cs=f.cs,
                            extensive=bool(f.extensive), meta=json.dumps(f.meta, default=str))
            fg.create_dataset("ids", data=f.ids, compression="gzip")
            fg.create_dataset("values", data=f.values, compression="gzip")
            if f.points is not None:
                fg.create_dataset("points", data=f.points, compression="gzip")
        k = 0
        for reg in (model.patches, model.domains):
            for p in reg._p.values():
                pg = h.create_group(f"patches/{k:04d}")
                k += 1
                pg.attrs.update(name=p.name, kind=reg.kind, role=p.role or "", stage=p.stage,
                                status=p.status, notes=json.dumps(p.notes), move=bool(p.move),
                                info=json.dumps(p.info), seq=int(p.seq),
                                recipe=json.dumps(p.recipe, default=str))
                pg.create_dataset("ids", data=p.selection.ids)
                pg.create_dataset("defined_ids", data=np.asarray(p.defined_ids, dtype=np.int64))
        h.attrs["attribute_assigns"] = json.dumps(
            [{**a, "value": encode_value(a["value"])} for a in model.attributes.assigns], default=str)
        h.attrs["set_defs"] = json.dumps(model._set_defs, default=str)
        h.attrs["mesh_call"] = json.dumps(getattr(model, "_mesh_call", None), default=str)
        h.attrs["attributes"] = json.dumps(
            {n: [kind, {str(i): encode_value(v) for i, v in vals.items()}, inh]
             for n, (kind, vals, inh) in model.attributes.data.items()})
        h.attrs["materials"] = json.dumps(
            [{k: v for k, v in vars(m).items()} for m in model.materials], default=str)
        h.attrs["history"] = model.history.to_json()


def load_model(path):
    from ..cs import CoordinateSystem
    from ..fields import Field
    from ..geometry.shape import Geometry
    from ..history import OpHistory
    from ..mesh.mesh import ElementBlock, Mesh
    from ..model import Model
    from ..sets import EntitySet

    path = Path(path)
    with h5py.File(path, "r") as h:
        if h.attrs.get("format") != FORMAT:
            raise FormatError(f"{path} is not a gusset model file")
        ver = str(h.attrs["schema_version"])
        if _major(ver) > _major(SCHEMA_VERSION):
            raise FormatError(f"{path} uses schema {ver}; this gusset reads <= {SCHEMA_VERSION}")
        units = str(h.attrs["units"])
        if "unit_bases" in h.attrs:
            from ..units import SYSTEMS, UnitSystem

            name, *bases = json.loads(h.attrs["unit_bases"])
            units = SYSTEMS.get(name) or UnitSystem(name, *bases)
        model = Model(str(h.attrs["name"]), units)
        model.meta.update(json.loads(h.attrs.get("meta", "{}")))
        if "geometry" in h:
            g = h["geometry"]
            text = bytes(g["brep"][()]).decode()
            geo = Geometry.from_brep_string(text, name=str(g.attrs["name"]) or None,
                                            length_unit=str(g.attrs["length_unit"]))
            geo.revision = int(g.attrs["revision"])
            model.geometry = geo
            stages = []
            for key in sorted(h["stages"]) if "stages" in h else []:
                sg = Geometry.from_brep_string(bytes(h[f"stages/{key}"][()]).decode(),
                                               name=geo.name, length_unit=geo.length_unit)
                sg.revision = int(h[f"stages/{key}"].attrs["revision"])
                stages.append(sg)
            model._stages = stages + [geo]
            if "ops" in h.attrs:
                o = json.loads(h.attrs["ops"])
                model._stage, model._ops = int(o["stage"]), o["ops"]
                model._created = {int(s): {r: np.asarray(v, np.int64) for r, v in d.items()}
                                  for s, d in o["created"].items()}
        if "mesh" in h:
            n = h["mesh/nodes"]
            mesh = Mesh(n["ids"][()], n["xyz"][()], n["geom"][()])
            for key in sorted(h["mesh/blocks"]) if "mesh/blocks" in h else []:
                b = h[f"mesh/blocks/{key}"]
                mesh._append_block(ElementBlock(str(b.attrs["type"]), b["ids"][()], b["conn"][()],
                                                b["geom"][()]))
            rev = int(h["mesh"].attrs.get("geometry_revision", -1))
            mesh.geometry_revision = None if rev < 0 else rev
            model.mesh = mesh
        for key in sorted(h["sets"]) if "sets" in h else []:
            s = h[f"sets/{key}"]
            kind = str(s.attrs["kind"])
            owner = model.geometry if kind in ("vertex", "edge", "face", "solid") else model.mesh
            es = EntitySet(kind, s["ids"][()], owner=owner, name=str(s.attrs["name"]))
            if "recipe" in s.attrs:
                es.recipe = json.loads(s.attrs["recipe"])
            model.sets._set_raw(str(s.attrs["name"]), es)
        if "cs" in h:
            pending = {int(h[f"cs/{k}"].attrs["id"]): h[f"cs/{k}"] for k in h["cs"]}
            while pending:
                progressed = False
                for cid, c in list(pending.items()):
                    pid = int(c.attrs["parent"])
                    if pid != -1 and pid not in model.cs:
                        continue
                    parent = None if pid == -1 else model.cs[pid]
                    model.cs.add(CoordinateSystem(c["origin"][()], c["axes"][()], str(c.attrs["kind"]),
                                                  parent, name=str(c.attrs["name"]) or None), cid)
                    del pending[cid]
                    progressed = True
                if not progressed:
                    raise FormatError("coordinate-system parent cycle or missing parent")
        for key in sorted(h["fields"]) if "fields" in h else []:
            f = h[f"fields/{key}"]
            model.add_field(Field(
                name=str(f.attrs["name"]), location=str(f.attrs["location"]), ids=f["ids"][()],
                values=f["values"][()], components=tuple(json.loads(f.attrs["components"])),
                quantity=str(f.attrs["quantity"]) or None, unit=str(f.attrs["unit"]) or None,
                cs=int(f.attrs["cs"]), extensive=bool(f.attrs["extensive"]),
                points=f["points"][()] if "points" in f else None,
                meta=json.loads(f.attrs["meta"])))
        model.history = OpHistory.from_json(h.attrs.get("history", "[]"))
        from ..patches import Patch
        from ..select import Selection

        for key in sorted(h["patches"]) if "patches" in h else []:
            pg = h[f"patches/{key}"]
            reg = model.patches if str(pg.attrs["kind"]) == "face" else model.domains
            recipe = json.loads(pg.attrs["recipe"])
            name = str(pg.attrs["name"])
            reg._p[name] = Patch(
                name, Selection(model.geometry, reg.kind, pg["ids"][()], recipe, name),
                str(pg.attrs["role"]) or None, recipe, int(pg.attrs["stage"]), pg["defined_ids"][()],
                str(pg.attrs["status"]), json.loads(pg.attrs["notes"]), bool(pg.attrs["move"]),
                json.loads(pg.attrs.get("info", "[]")), int(pg.attrs.get("seq", 0)))
        from ..materials import Material

        for d in json.loads(h.attrs.get("materials", "[]")):
            model.materials._m[d["name"]] = Material(**d)
        model.attributes.assigns = [{**a, "value": decode_value(a["value"])}
                                    for a in json.loads(h.attrs.get("attribute_assigns", "[]"))]
        model._set_defs = json.loads(h.attrs.get("set_defs", "{}"))
        model._mesh_call = json.loads(h.attrs.get("mesh_call", "null"))
        for n, (kind, vals, inh) in json.loads(h.attrs.get("attributes", "{}")).items():
            model.attributes.data[n] = (kind, {int(i): decode_value(v) for i, v in vals.items()}, inh)
        seqs = [p.seq for reg in (model.patches, model.domains) for p in reg._p.values()]
        seqs += [d.get("seq", 0) for d in model._set_defs.values()]
        seqs += [a.get("seq", 0) for a in model.attributes.assigns]
        model._seq = max(seqs, default=0)
    return model
