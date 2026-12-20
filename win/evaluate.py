"""Evaluate the final checkpoint with the same rollout and SR as inference.py."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["JAX_PLATFORMS"] = "cpu"
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from experiment import ROOT, COURSE, EXPERIMENTS

sys.path.insert(0, str(COURSE))
from runtime import local_assets
local_assets()
import inference as sim
import jax
import torch

from runtime import Config
SEEDS = Config.eval_seeds


def measure(env, policy, seed, reset, step, folder):
    trajectory, reward, grasp, success, err = sim.rollout_single_episode(
        env, policy, jax.random.PRNGKey(seed), env._config.episode_length,
        isinstance(env.observation_size, dict), reset, step)
    # The reset state has not run forward kinematics yet. For the distance
    # diagnostic, use the same positions and steps as PandaPickCube._get_reward.
    q = np.stack([np.asarray(s.data.qpos) for s in trajectory])
    grip = np.stack([np.asarray(s.data.site_xpos[env._gripper_site]) for s in trajectory[1:]])
    cube = np.stack([np.asarray(s.data.xpos[env._obj_body]) for s in trajectory[1:]])
    target = np.asarray(trajectory[0].info["target_pos"]).reshape(3)
    if seed == SEEDS[0]:
        np.savez_compressed(folder / "seed42.npz", qpos=q, target=target,
                            qvel=np.stack([np.asarray(s.data.qvel) for s in trajectory]))
    distances = np.linalg.norm(grip - cube, axis=1)
    assert np.isfinite(q).all() and np.isfinite(reward)
    assert success == (err < sim.SUCCESS_THRESHOLD)
    assert grasp == (np.max(q[:, 11]) > sim.GRASP_Z_THRESHOLD)
    return {
        "seed": seed, "steps": len(trajectory) - 1, "success": bool(success),
        "grasp": bool(grasp), "final_error_m": err, "peak_z_m": float(q[:, 11].max()),
        "closest_grip_m": float(distances.min()), "reached": bool(distances.min() < 0.012),
        "max_cube_shift_m": float(np.linalg.norm(q[:, 9:12]-q[0, 9:12], axis=1).max()),
        "max_joint_change_rad": float(np.abs(q[:, :7]-q[0, :7]).max()),
        "eval_return": reward, "start": q[0, 9:12].tolist(), "goal": target.tolist()
    }


def main(names=None, root=ROOT / "logs"):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    cfg = sim.registry.get_default_config(sim.ENV_NAME)
    sim.apply_mjx_overrides_to_playground_cfg(cfg)
    env = sim.registry.load(sim.ENV_NAME, config=cfg)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    for name in names or EXPERIMENTS:
        folder = root / name
        info = json.loads((folder / "run.json").read_text())
        model = folder / info["checkpoint"]
        if hashlib.sha256(model.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"{name}: checkpoint mismatch")
        if model.name != f"model_{EXPERIMENTS[name][0]-1}.pt":
            raise ValueError(f"{name}: not the final checkpoint")
        runner = sim.build_runner(str(model), "cpu")
        policy = runner.get_inference_policy(device="cpu")
        rows = [measure(env, policy, seed, reset, step, folder) for seed in SEEDS]
        (folder / "episodes.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        print(name, "successes", sum(r["success"] for r in rows), "/", len(rows))


if __name__ == "__main__":
    main()

