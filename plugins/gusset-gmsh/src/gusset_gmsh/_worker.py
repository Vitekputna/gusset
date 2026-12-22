"""Subprocess entry point: read a pickled meshing job on stdin, write the pickled result to stdout.

Runs as ``python -I -m gusset_gmsh._worker`` so the caller's script is never re-imported
(no ``if __name__ == "__main__"`` guard needed in user scripts) and a gmsh crash only kills
this process.
"""

import pickle
import sys


def main() -> None:
    job = pickle.load(sys.stdin.buffer)
    from gusset_gmsh.engine import _mesh_file

    try:
        out = (True, _mesh_file(job["brep"], job["size"], job["spec"], job["ours"]))
    except Exception as exc:  # report, don't crash
        import traceback

        out = (False, f"{exc}\n{traceback.format_exc(limit=3)}")
    sys.stdout.buffer.write(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
