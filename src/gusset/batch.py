"""Run one preparation recipe over many parts (or many revisions of one part).

    from gusset import batch

    def prep(m):
        m.make_mesh_ready("4 mm")
        m.mesh_geometry("4 mm", order=2, merge="auto")

    summary = batch.run(prep, ["a.step", "b.step", ...], out_dir="prep_out")

Every part gets its own folder (stem, made unique) with ``report.json`` (status, timings, warnings, the report of every
geometry operation, feature counts before/after, mesh size) plus, on success, the prepared geometry
(``prepared.step``) and the model (``model.gusset``). A failing part never stops the run: its error
and traceback go into its report. ``summary.md`` / ``summary.json`` list all parts.

``recipe`` may also be a :class:`~gusset.Model` whose recorded operations are replayed on each part
(``Model.replace_geometry``): prepare revision A interactively once, then run B, C, ... through it.
"""
from __future__ import annotations

import json
import logging
import os
import time
import traceback
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("gusset.batch")


def _features(m) -> dict:
    try:
        F = m.features
        return {"faces": m.geometry.n_faces, "holes": len(F.holes()), "fillets": len(F.fillets()),
                "chamfers": len(F.chamfers())}
    except Exception as exc:  # noqa: BLE001 - report, don't fail the part
        return {"error": str(exc)}


def _folders(paths) -> list[str]:
    """One output folder name per part: the file stem, made unique with the parent folder (and a
    short hash if that still collides) - a/part.step and b/part.step must not overwrite each other."""
    import hashlib

    paths = [Path(p) for p in paths]
    stems = [p.stem for p in paths]
    names = []
    for p in paths:
        n = p.stem
        if stems.count(n) > 1:
            n = f"{p.parent.name}_{p.stem}" if p.parent.name else n
        names.append(n)
    out = []
    for p, n in zip(paths, names, strict=True):
        if names.count(n) > 1:
            n = f"{n}_{hashlib.sha1(str(p.resolve()).encode()).hexdigest()[:8]}"
        out.append(n)
    return out


def _status(rep: dict) -> str:
    """ok / warn (a patch was lost or changed, an op touched a patch, a recorded feature was gone or
    came back resized) / failed."""
    if rep.get("status") == "failed":
        return "failed"
    problems = []
    for name, row in (rep.get("replay") or {}).items():
        if isinstance(row, dict) and row.get("status") in ("lost", "changed"):
            problems.append(f"{name}: {row['status']}")
    expected = {tuple(x) for x in rep.get("recorded_patch_changes", [])}  # what the recorded run did too
    for op in rep.get("operations", []):
        for name in (op.get("report", {}).get("patches_affected") or {}):
            if (op["op"], name) not in expected:
                problems.append(f"{op['op']} changed patch {name!r}")
    for name, st in (rep.get("patches") or {}).items():
        if st in ("lost", "changed") and not any(x.startswith(f"{name}:") for x in problems):
            problems.append(f"{name}: {st}")
    problems += rep.get("revision_warnings", [])  # recorded features gone or resized (RevisionWarning)
    problems = list(dict.fromkeys(problems))  # each once
    rep["problems"] = problems
    return "warn" if problems else "ok"


def run_one(recipe: Callable | Any, path, out_dir, units: str = "mm-t-s", save: bool = True,
            folder: str | None = None) -> dict:
    from .core.model import Model

    path = Path(path)
    out = Path(out_dir) / (folder or path.stem)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict[str, Any] = {"part": str(path), "status": "ok"}
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if isinstance(recipe, Model):
                recipe = _Replay(str(recipe.save(out / "template.gusset")),
                                 recipe.units.name if hasattr(recipe.units, "name") else units)
            if isinstance(recipe, _Replay):  # replay the template's recorded operations on this part
                probe = Model(path.stem, units=recipe.units)
                g_part = probe.import_cad(path)  # read once: the replay takes this geometry
                rep["before"] = _features(probe)
                m = Model.load(recipe.template)
                rep["recorded_patch_changes"] = sorted({(op.name, n) for op in m.history
                                                        for n in (op.report.get("patches_affected") or {})})
                t = time.perf_counter()
                rep["replay"] = m.replace_geometry(g_part, name=path.stem, allow_lost=recipe.allow_lost)
                rep["recipe_seconds"] = round(time.perf_counter() - t, 3)
            else:
                m = Model(path.stem, units=units)
                m.import_cad(path)
                rep["before"] = _features(m)
                t = time.perf_counter()
                user = recipe(m)
                rep["recipe_seconds"] = round(time.perf_counter() - t, 3)
                if isinstance(user, dict):
                    rep["recipe_result"] = user
            rep["after"] = _features(m)
            rep["operations"] = [{"op": op.name, "report": op.report} for op in m.history
                                 if op.name not in ("import",)]
            if m.mesh is not None:
                rep["mesh"] = m.mesh.summary()
            rep["patches"] = {n: p.status for n, p in m.patches._p.items()}
            if save:
                m.geometry.write_step(out / "prepared.step")
                m.save(out / "model.gusset")
        except Exception as exc:  # noqa: BLE001 - one bad part must not stop the batch
            rep["status"] = "failed"
            rep["error"] = f"{type(exc).__name__}: {exc}"
            rep["traceback"] = traceback.format_exc()
            log.warning("%s: %s", path.name, rep["error"])
    rep["warnings"] = sorted({str(w.message) for w in caught})
    from .core.features import RevisionWarning

    rev = sorted({str(w.message) for w in caught if issubclass(w.category, RevisionWarning)})
    if rev:
        rep["revision_warnings"] = rev
    rep["status"] = _status(rep)
    rep["seconds"] = round(time.perf_counter() - t0, 3)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=_json_default))
    log.info("%s: %s in %.1f s", path.name, rep["status"], rep["seconds"])
    return rep


@dataclass(frozen=True)
class _Replay:
    """Picklable stand-in for a template Model: its saved file (re-loaded for every part)."""

    template: str
    units: str
    allow_lost: bool = False


def _kill_tree(proc) -> None:
    """Stop a worker and every process it started (it leads its own process group / session)."""
    import signal
    import subprocess

    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    except (ProcessLookupError, PermissionError, OSError):
        proc.kill()


def _run_isolated(recipe, path, out_dir, units, save, folder, timeout):
    """run_one in a fresh interpreter (``python -m gusset._batch_worker``; the recipe travels by
    cloudpickle, so lambdas and functions of an unguarded script work): a mesher that hangs or a
    crash in OCC costs one part, not the batch, and no OCC thread pool is inherited (a forked child
    can deadlock on one). The report comes back through the part's report.json."""
    import subprocess
    import sys
    import tempfile

    import cloudpickle

    out = Path(out_dir) / folder
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False, dir=out) as fh:
        cloudpickle.dump(list(sys.path), fh)
        cloudpickle.dump((recipe, str(path), str(out_dir), units, save, folder), fh)
        job = fh.name
    t0 = time.perf_counter()
    (out / "report.json").unlink(missing_ok=True)
    # own process group: on a timeout the worker *and* what it started (the gmsh mesher, a solver) stop
    kw = {"start_new_session": True} if os.name == "posix" else \
        {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    proc = subprocess.Popen([sys.executable, "-m", "gusset._batch_worker", job], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, **kw)
    try:
        _out, stderr = proc.communicate(timeout=timeout)
        died = proc.returncode != 0
        err = (stderr or "").strip().splitlines()[-1:] if died else []
        status = None
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        proc.communicate()
        status, died, err = "timeout", True, [f"stopped after {timeout} s"]
    finally:
        Path(job).unlink(missing_ok=True)
    if status is None and (out / "report.json").exists():
        rep = json.loads((out / "report.json").read_text())
    else:
        rep = {"part": str(path), "status": status or "failed", "warnings": [],
               "error": (err[0] if err else "worker process died") + ("" if status else
                                                                      f" (exit code {proc.returncode})"),
               "seconds": round(time.perf_counter() - t0, 3)}
        (out / "report.json").write_text(json.dumps(rep, indent=1, default=_json_default))
    if rep["status"] in ("timeout", "failed"):
        log.warning("%s: %s - %s", Path(path).name, rep["status"], rep.get("error", ""))
    return rep


AUTO_TIMEOUT = 3600.0  # s per isolated part with timeout="auto"


def run(recipe: Callable | Any, paths, out_dir, units: str = "mm-t-s", save: bool = True,
        timeout: float | str | None = "auto", isolate: bool | None = None, allow_lost: bool = False) -> dict:
    """Prepare every part in ``paths`` with ``recipe``; returns the summary (also written to
    ``out_dir/summary.json`` and ``summary.md``). Status per part: ``ok``, ``warn`` (a patch was lost
    or changed - check before using the part), ``failed`` or ``timeout``.

    ``isolate`` (default on) runs each part in a fresh Python process, so a crash or a hang costs that
    part only (the recipe travels by cloudpickle: functions, lambdas and closures all work);
    ``timeout`` (s) stops a part that takes longer; ``"auto"`` (default) is one hour per isolated
    part, so one hung mesher cannot stall an overnight batch; ``None`` waits for ever. With a template
    model, ``allow_lost=True`` prepares a part even where a patch that kept features in place is lost
    (the part is marked ``warn``); otherwise that part fails, as ``replace_geometry`` would."""
    from .core.model import Model

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [Path(p) for p in paths]
    folders = _folders(paths)
    if isinstance(recipe, Model):  # saved once, re-loaded per part (also what crosses to a worker)
        recipe = _Replay(str(recipe.save(out_dir / "template.gusset")),
                         recipe.units.name if hasattr(recipe.units, "name") else units, bool(allow_lost))
    if isolate is None:
        isolate = True
    auto_timeout = isinstance(timeout, str)
    if auto_timeout:
        if timeout != "auto":
            raise ValueError("timeout must be seconds, 'auto' or None")
        timeout = AUTO_TIMEOUT if isolate else None
    elif timeout is not None and not (float(timeout) > 0):
        raise ValueError("timeout must be positive seconds")
    if isolate or timeout is not None:
        try:
            import cloudpickle

            cloudpickle.dumps(recipe)
        except Exception as exc:  # noqa: BLE001 - no cloudpickle, or a recipe that cannot travel
            if timeout is not None and not auto_timeout:
                raise RuntimeError(f"timeout= runs each part in its own process and needs the recipe "
                                   f"pickled ({exc})") from None
            warnings.warn(f"running the parts in this process, without isolation or timeout ({exc})",
                          stacklevel=2)
            isolate, timeout = False, None
    reports = []
    for p, f in zip(paths, folders, strict=True):
        if isolate or timeout is not None:
            reports.append(_run_isolated(recipe, p, out_dir, units, save, f, timeout))
        else:
            reports.append(run_one(recipe, p, out_dir, units, save, f))
    summary = {"parts": len(reports), "ok": sum(r["status"] == "ok" for r in reports),
               "warn": [r["part"] for r in reports if r["status"] == "warn"],
               "failed": [r["part"] for r in reports if r["status"] in ("failed", "timeout")],
               "reports": reports}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default))
    lines = ["| part | folder | status | faces before -> after | holes | warnings | time [s] |",
             "|---|---|---|---|---|---|---|"]
    for r, f in zip(reports, folders, strict=True):
        b, a = r.get("before", {}), r.get("after", {})
        why = r.get("error") or "; ".join(r.get("problems", []))
        st = r["status"] if r["status"] == "ok" else f"**{r['status']}**: {_cell(why)[:120]}"
        lines.append(f"| {_cell(Path(r['part']).name)} | {f} | {st} | {b.get('faces', '?')} -> "
                     f"{a.get('faces', '?')} | {b.get('holes', '?')} -> {a.get('holes', '?')} | "
                     f"{len(r.get('warnings', []))} | {r.get('seconds', '?')} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def _cell(text: str) -> str:
    """Markdown table cell: one line, no column breaks."""
    return " ".join(str(text).split()).replace("|", "\\|")


def _json_default(o):
    try:
        import numpy as np

        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
    except ImportError:  # pragma: no cover
        pass
    return str(o)
