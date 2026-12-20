"""Run from the project directory with python win/run.py. See runtime.Config."""
import os
from pathlib import Path
import sys
import subprocess
import hashlib
import json
from runtime import Config, ROOT, NUM_ENVS
from experiment import EXPERIMENTS

HERE = Path(__file__).resolve().parent


def worker(code, cpu=False):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    subprocess.run([sys.executable, "-B", "-c", code], env=env, cwd=HERE, check=True)


def report():
    from summarize import verify, write_summary
    from charts import graph
    rows, curves = verify(ROOT/"logs")
    write_summary(ROOT/"logs", rows, curves)
    graph(ROOT/"logs", ROOT/"rewards.png")
    for row in rows:
        print(f"{row['name']:22} reward={row['mean_reward']:.2f} SR={row['successes']}/{row['n']}")


def complete(name):
    folder = ROOT/"logs"/name
    if not folder.exists():
        return False
    if not (folder/"run.json").is_file():
        raise FileExistsError(f"Incomplete run. Move {folder} outside logs to keep it before retrying.")
    iters, changes = EXPERIMENTS[name]
    meta = json.loads((folder/"run.json").read_text())
    model = folder / f"model_{iters-1}.pt"
    if (meta["hardware"]["num_envs"] != NUM_ENVS or meta["changes"] != changes or
        meta["name"] != name or meta["checkpoint"] != model.name or
        meta["hardware"].get("ppo") != "cuda:0" or
        hashlib.sha256(model.read_bytes()).hexdigest() != meta["sha256"]):
        raise ValueError(f"Inconsistent run at {folder}")
    print("Using completed run:", name, flush=True)
    return True


def main(mode=Config.mode):
    if mode not in {*EXPERIMENTS, "all", "video", "report", "check", "evaluate"}:
        raise ValueError(mode)
    if mode == "check":
        worker("import experiment; experiment.run('baseline', check=True)")
        return
    if mode in EXPERIMENTS or mode == "all":
        names = list(EXPERIMENTS) if mode == "all" else [mode]
        for name in names:
            if not complete(name):
                print("Starting", name, flush=True)
                worker(f"import experiment; experiment.run({name!r})")
        pending = [name for name in names if not all(
            (ROOT/"logs"/name/file).exists() for file in ("episodes.json","seed42.npz"))]
        if pending:
            worker(f"import evaluate; evaluate.main({pending!r})", cpu=True)
        if mode in EXPERIMENTS:
            return
    if mode == "evaluate":
        worker("import evaluate; evaluate.main()", cpu=True)
    if mode in {"video", "all", "evaluate"}:
        worker("import replay; replay.video(replay.ROOT/'logs', replay.ROOT/'comparison.mp4')", cpu=True)
    report()


if __name__ == "__main__":
    main()

