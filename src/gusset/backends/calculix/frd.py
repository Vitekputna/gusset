"""Read CalculiX ASCII .frd results into core Fields."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ...core.fields import Field
from ...fem.results import StepResult

_HDR = re.compile(r"^\s*100C.\s*(\d+)\s+([-+\dEe.]+)\s+(\d+)\s+(\d+)\s+(\d+)(?:MODAL)?\s+(\d+)")


def parse_frd(path) -> list[dict]:
    """Blocks: {step, mode, value, name, ncomp, nodes (n,), values (n, ncomp)}."""
    blocks, cur, meta, step = [], None, None, 0
    mode_count: dict[int, int] = {}
    with open(path, errors="replace") as fh:
        for ln in fh:
            if ln.startswith("    1PSTEP"):
                step = int(ln.split()[-1])  # analysis step (the input deck's *STEP order)
                continue
            if ln.startswith("  100C"):
                m = _HDR.match(ln)
                if m:
                    _, val, _nn, atype, _numstp, _fmt = m.groups()
                    meta = {"value": float(val), "modal": atype == "2", "step": step}
                continue
            if ln.startswith(" -4") and meta is not None:
                parts = ln.split()
                cur = {**meta, "name": parts[1], "ncomp": int(parts[2]), "nodes": [], "values": []}
                if parts[1] == "DISP":
                    mode_count[step] = mode_count.get(step, 0) + 1
                cur["mode"] = mode_count.get(step, 1)
                continue
            if cur is None:
                continue
            if ln.startswith(" -1"):
                n = cur["ncomp"] if cur["name"] != "DISP" and cur["name"] != "FORC" else 3
                n = min(n, 6)
                cur["nodes"].append(int(ln[3:13]))
                cur["values"].append([float(ln[13 + 12 * i:25 + 12 * i]) for i in range(n)])
            elif ln.startswith(" -3"):
                cur["nodes"] = np.asarray(cur["nodes"], np.int64)
                cur["values"] = np.asarray(cur["values"], float)
                blocks.append(cur)
                cur = None
    return blocks


def parse_dat(path) -> list[dict]:
    """Every '*NODE PRINT' table in the .dat: [{"step", "kind" (displacements|forces), "data"}]."""
    tables, cur, step = [], None, 0
    if path is None or not Path(path).exists():
        return tables
    for ln in Path(path).read_text(errors="replace").splitlines():
        s = ln.strip()
        if s.startswith("S T E P"):
            step = int(s.replace(" ", "")[4:] or 0)
            cur = None
            continue
        if s.startswith("displacements (vx,vy,vz)") or s.startswith("forces (fx,fy,fz)"):
            cur = {}
            tables.append({"step": step, "kind": s.split()[0], "data": cur})
            continue
        if cur is not None:
            parts = s.split()
            if len(parts) == 4:
                try:
                    cur[int(parts[0])] = np.array([float(x) for x in parts[1:]])
                    continue
                except ValueError:
                    pass
            if s and not s[0].isdigit():
                cur = None
    return tables


def parse_dat_ip_stress(path, step_names: list[str]) -> dict[str, np.ndarray]:
    """'*EL PRINT S' tables: {step name: (n, 8) [elem, ip, sxx, syy, szz, sxy, sxz, syz]} (the
    first table of each static step; steps are numbered in order of appearance)."""
    out: dict[str, np.ndarray] = {}
    if path is None or not Path(path).exists():
        return out
    step, rows, cur_step = 0, [], None
    with open(path, errors="replace") as fh:
        for ln in fh:
            s = ln.strip()
            if s.startswith("S T E P"):
                step = int(s.replace(" ", "")[4:] or 0)
                continue
            if s.startswith("stresses (elem, integ.pnt."):
                cur_step = step if (0 < step <= len(step_names) and step_names[step - 1] not in out) else None
                rows = []
                if cur_step is not None:
                    out[step_names[cur_step - 1]] = rows
                continue
            if cur_step is not None:
                parts = s.split()
                if len(parts) == 8:
                    try:
                        rows.append([float(x) for x in parts])
                        continue
                    except ValueError:
                        pass
                if s and not s[0].isdigit() and not s[0] == "-":
                    cur_step = None
    return {k: np.asarray(v, float) for k, v in out.items()}


def read_results(frd, dat, steps, model, rot_of: dict[int, int]) -> dict[str, StepResult]:
    blocks = parse_frd(frd)
    dat_tables = parse_dat(dat)
    U = model.units
    inv_rot = {r: n for n, r in rot_of.items()}
    comps = ("tx", "ty", "tz", "rx", "ry", "rz")
    out: dict[str, StepResult] = {}

    def merged(b, extra):
        """FRD block + reference/rotation nodes printed to the .dat -> (node ids, (n, 6)), with
        the rotation-node values moved into components 4-6 of their reference node."""
        nodes, vals = b["nodes"], b["values"][:, :3]
        if extra:
            have = set(nodes.tolist())
            add = [n for n in sorted(extra) if n not in have]
            if add:
                nodes = np.concatenate([nodes, np.asarray(add, np.int64)])
                vals = np.vstack([vals] + [extra[n][None] for n in add])
        full = np.zeros((len(nodes), 6))
        full[:, :3] = vals
        keep = np.array([n not in inv_rot for n in nodes], bool)
        rows = {int(n): i for i, n in enumerate(nodes)}
        for r, ref in inv_rot.items():  # rotations of reference points live on rotation nodes
            if r in rows and ref in rows:
                full[rows[ref], 3:] = vals[rows[r]]
        return nodes[keep], full[keep]

    def disp_field(b, name, meta, extra):
        nodes, full = merged(b, extra)
        return Field(name, "node", nodes, full, comps, quantity="displacement", unit=U.unit("length"), meta=meta)

    def tables(step, kind):
        return [t["data"] for t in dat_tables if t["step"] == step and t["kind"] == kind]

    for k, st in enumerate(steps, start=1):
        res = StepResult(st.name, st.kind)
        mine = [b for b in blocks if b["step"] == k]
        if st.kind == "static":
            du = (tables(k, "displacements") or [{}])[0]
            rf = (tables(k, "forces") or [{}])[0]
            for b in mine:
                if b["name"] == "DISP":
                    res.displacement = disp_field(b, f"{st.name}.displacement", {"step": st.name}, du)
                elif b["name"] == "FORC":
                    nodes, vals = merged(b, rf)
                    res.spc_force = Field(f"{st.name}.spc_force", "node", nodes, vals,
                                          ("fx", "fy", "fz", "mx", "my", "mz"), quantity="force",
                                          unit=U.unit("force"), extensive=True, meta={"step": st.name})
                elif b["name"] == "STRESS":
                    s = b["values"][:, :6]
                    from ...post.recover import von_mises

                    res.stress = Field(f"{st.name}.stress", "node", b["nodes"], np.column_stack([s, von_mises(s)]),
                                       ("xx", "yy", "zz", "xy", "yz", "zx", "von_mises"), quantity="stress",
                                       unit=U.unit("stress"),
                                       meta={"step": st.name, "location": "node (CalculiX extrapolated+averaged)"})
        else:
            freqs = []
            mode_tabs = iter(tables(k, "displacements"))
            for b in mine:
                if b["name"] != "DISP":
                    continue
                freqs.append(b["value"])
                extra = next(mode_tabs, {})
                res.modes.append(disp_field(b, f"{st.name}.mode{b['mode']}",
                                            {"step": st.name, "mode": b["mode"], "frequency": b["value"]}, extra))
            res.frequencies = np.asarray(freqs, float)
        out[st.name] = res
    return out
