"""Recalculate the comparisons from TensorBoard, checkpoints and episode data."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import math
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from experiment import EXPERIMENTS, NUM_ENVS, SEED, ROOT

DEFAULTS = dict(box_target=8., gripper_box=4., no_floor_collision=.25, robot_target_qpos=.3)


def read_json(path):
    return json.loads(path.read_text())


def verify(folder):
    rows = []
    curves = {}
    starts = None
    for name, (count, edits) in EXPERIMENTS.items():
        here = folder / name
        info = read_json(here / "run.json")
        cfg = read_json(here / "config.json")
        assert info["argv"][info["argv"].index("--device")+1] == "cuda:0"
        hardware = info["hardware"]
        if hardware.get("ppo") != "cuda:0" or hardware.get("simulation") != "MuJoCo Warp (MJX) cuda:0":
            raise ValueError(f"{name}: expected PPO and simulation on GPU")
        assert hardware["num_envs"] == NUM_ENVS
        assert info["name"] == name and info["changes"] == edits
        assert info["reward_scales"] == {**DEFAULTS, **edits}
        assert cfg["max_iterations"] == count and cfg["seed"] == SEED
        assert cfg["algorithm"]["learning_rate"] == .001
        assert int(info["argv"][info["argv"].index("--num_envs")+1]) == NUM_ENVS
        assert info["checkpoint"] == f"model_{count-1}.pt"
        assert hashlib.sha256((here / info["checkpoint"]).read_bytes()).hexdigest() == info["sha256"]
        events = EventAccumulator(str(here), size_guidance={"scalars": 0}).Reload()
        series = events.Scalars("Training/mean_reward")
        last = series[-1]
        assert last.step == count-1 and all(math.isfinite(e.value) for e in series)
        curves[name] = {e.step: e.value for e in series}
        t = 0.
        for tag in ("Performance/collection_time", "Performance/learning_time"):
            values = events.Scalars(tag)
            assert [v.step for v in values] == list(range(count))
            t += sum(v.value for v in values)
        assert info["run_seconds"] >= t > 0
        episodes = read_json(here / "episodes.json")
        assert [x["seed"] for x in episodes] == list(range(42,52))
        conditions = [(x["start"], x["goal"]) for x in episodes]
        if starts is None:
            starts = conditions
        assert starts == conditions
        for e in episodes:
            assert e["success"] == (e["final_error_m"] < .05)
            assert e["grasp"] == (e["peak_z_m"] > .2)
            assert e["reached"] == (e["closest_grip_m"] < .012)
            assert 0 < e["steps"] <= 150
            assert math.isfinite(e["eval_return"])
        def med(key):
            return statistics.median(x[key] for x in episodes)
        def number(key):
            return sum(x[key] for x in episodes)
        rows.append(dict(name=name, iterations=count, steps=count*NUM_ENVS*cfg["num_steps_per_env"],
                         mean_reward=last.value, successes=number("success"), n=len(episodes),
                         mean_eval_return=statistics.mean(e["eval_return"] for e in episodes),
                         grasps=number("grasp"), reached=number("reached"),
                         closest_cm=100*med("closest_grip_m"), error_cm=100*med("final_error_m"),
                         shift_cm=100*med("max_cube_shift_m"), joint_rad=med("max_joint_change_rad"),
                         max_z_cm=100*max(e["peak_z_m"] for e in episodes),
                         seconds=info["run_seconds"], training_seconds=t))
    for row in rows:
        row["delta_reward"] = row["mean_reward"] - rows[0]["mean_reward"]
        row["delta_sr_pp"] = 100*(row["successes"]/row["n"]-rows[0]["successes"]/rows[0]["n"])
    return rows, curves


def write_summary(folder, rows, curves):
    (folder / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    with (folder / "learning.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["iteration", *curves])
        for i in sorted(set().union(*curves.values())):
            writer.writerow([i]+[curve.get(i) for curve in curves.values()])
    with (folder / "episodes.csv").open("w", newline="") as out:
        fields = ["seed","steps","success","grasp","reached","final_error_m","closest_grip_m",
                  "peak_z_m","max_cube_shift_m","max_joint_change_rad","eval_return"]
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["experiment"] + fields)
        for row in rows:
            for e in read_json(folder / row["name"] / "episodes.json"):
                writer.writerow([row["name"]] + [e[key] for key in fields])


if __name__ == "__main__":
    rows, _ = verify(ROOT/"logs")
    assert rows == read_json(ROOT/"logs"/"summary.json")
    print("All five runs validated.")
