"""Run the pipeline from this folder using the current Python interpreter."""
import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("smoke", "full", "render", "verify"))
    p.add_argument("--root", type=Path, help="Output for smoke/full, source for render/verify.")
    p.add_argument("--dest", type=Path, help="Folder for rebuilt figures and tables in render mode.")
    args = p.parse_args()
    default = {"smoke": "smoke", "full": "run", "render": "results", "verify": "results"}
    root = args.root or Path(default[args.mode])
    if args.dest is not None and args.mode != "render":
        p.error("--dest is only for render")
    if args.mode in ("smoke", "full") and root.exists() and any(root.iterdir()):
        p.error("Choose a new --root directory to avoid changing previous runs.")
    if args.mode in ("render", "verify") and not (root / "summary.csv").is_file():
        p.error("Expected a result directory with summary.csv.")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    script_dir = Path(__file__).resolve().parent

    def run(stage, *extra):
        cmd = [sys.executable, "-u", "-m", "fewstep." + stage, "--root", str(root.resolve()), *extra]
        print("Running", stage, flush=True)
        subprocess.run(cmd, cwd=script_dir, env=env, check=True)

    if args.mode == "verify":
        run("verify")
        return
    if args.mode == "smoke":
        tiny = ["--seeds", "11"]
        run("train", *tiny, "--steps", "50")
        run("evaluate", *tiny, "--nfes", "2", "4", "--n", "128", "--no-sensitivity")
        run("oracle", *tiny, "--nfes", "4", "--n", "128")
        run("benchmark", *tiny, "--nfes", "2", "4", "--n", "128", "--warmup", "1",
            "--repeats", "2")
        run("boundary", *tiny, "--n", "128")
        run("moment", *tiny, "--n", "128")
        run("summarize")
        print("Smoke test completed. Its tiny runs are not the reported experiments.")
        return
    if args.mode == "full":
        for stage in ("train", "evaluate", "oracle", "benchmark", "boundary", "moment", "summarize"):
            run(stage)
    dest = (args.dest or (Path("rebuilt") if args.mode == "render" else root)).resolve()
    for stage in ("figures", "tables"):
        run(stage, "--dest", str(dest / stage))
    if args.mode == "full":
        run("verify")
    print("Finished:", dest)


if __name__ == "__main__":
    main()
