"""Configuration for all five experiments. No system or user-wide settings are changed."""
from pathlib import Path
import os

HOME = Path(__file__).resolve().parents[1]
ASSETS, COURSE = HOME / "assets", HOME / "course"

class Config:
    mode = "all"  # check, all, report, video, evaluate or an experiment name
    num_envs = 4096
    seed = 1
    eval_seeds = range(42, 52)
    preflight_iterations = 5
    output = HOME / "gpu_runs" / f"n{num_envs}"
    experiments = {
        "baseline": (1001, {}),
        "max_iters_500": (500, {}),
        "box_target_strong": (1001, {"box_target": 40.0}),
        "qpos_strong": (1001, {"robot_target_qpos": 30.0}),
        "no_gripper_reward": (1001, {"gripper_box": 0.0}),
    }

NUM_ENVS, ROOT = Config.num_envs, Config.output
os.environ["JAX_PLATFORMS"] = "cpu"  # reset and independent reference rollouts
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(HOME / ".cache" / "mpl"))
os.environ.setdefault("WARP_CACHE_PATH", str(HOME / ".cache" / "warp"))


def local_assets():
    from etils import epath
    from mujoco_playground._src import mjx_env
    assert mjx_env.MENAGERIE_COMMIT_SHA == "1b86ece576591213e2b666ebf59508454200ca97"
    if not (ASSETS / "franka_emika_panda" / "assets" / "hand.stl").is_file():
        raise FileNotFoundError("Extract the entire project including assets/")
    mjx_env.MENAGERIE_PATH = epath.Path(str(ASSETS))


def require_gpu():
    import torch, warp as wp, platform, jax, mujoco, importlib.metadata as md
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch is required")
    wp.init()
    if not wp.get_device("cuda:0").is_cuda:
        raise RuntimeError("CUDA Warp is required")
    a = torch.arange(16, dtype=torch.float32, device="cuda:0")
    b = wp.from_torch(a)
    assert b.device.is_cuda and b.ptr == a.data_ptr()
    assert torch.equal(wp.to_torch(b)*2, a+a)
    p = torch.cuda.get_device_properties(0)
    data = dict(gpu=p.name, memory_gib=round(p.total_memory/2**30, 2),
                torch=str(torch.__version__), cuda=torch.version.cuda,
                python=platform.python_version(), system=platform.platform(),
                warp=wp.__version__, mujoco=mujoco.__version__,
                mjx=md.version("mujoco-mjx"), playground=md.version("playground"),
                rsl_rl=md.version("rsl-rl-lib"), jax=jax.__version__,
                jax_device=str(jax.devices()[0]), num_envs=NUM_ENVS,
                simulation="MuJoCo Warp (MJX) cuda:0", ppo="cuda:0",
                reset_and_reference="Playground JAX CPU")
    print("CUDA verified:", data, flush=True)
    return data
