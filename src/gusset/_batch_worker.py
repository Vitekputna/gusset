"""Worker for :func:`gusset.batch.run`: one part in a fresh interpreter (no thread pools or state
inherited from the caller). Usage: ``python -m gusset._batch_worker job.pkl`` - the job is a
cloudpickle of (sys.path, recipe, path, out_dir, units, save, folder)."""
import sys


def main(job_file: str) -> int:
    import cloudpickle

    with open(job_file, "rb") as fh:
        head = cloudpickle.load(fh)  # sys.path first, so the recipe's own modules import
        sys.path[:0] = [p for p in head if p not in sys.path]
        recipe, path, out_dir, units, save, folder = cloudpickle.load(fh)
    from gusset.batch import run_one

    run_one(recipe, path, out_dir, units, save, folder)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
