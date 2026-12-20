"""Run one fresh course PPO experiment with native Windows GPU physics."""
import functools
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from runtime import ROOT, COURSE, NUM_ENVS, Config, require_gpu, local_assets

EXPERIMENTS = Config.experiments
SEED = Config.seed


def run(name, check=False):
    import torch
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from compat import prepare
    prepare()
    hardware = require_gpu()
    local_assets()
    sys.path.insert(0, str(COURSE))
    import train
    from warp_env import WarpPanda
    from mujoco_playground import registry
    torch.set_num_threads(1)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    iters, changes = EXPERIMENTS[name]
    if check:
        iters = Config.preflight_iterations
    argv = ["train.py", "--exp_name", name, "--device", "cuda:0",
            "--seed", str(SEED), "--num_envs", str(NUM_ENVS), "--max_iters", str(iters)]
    info = {"name": name, "argv": argv, "changes": changes, "hardware": hardware}
    get_config = registry.get_default_config

    def configured(env_name, *a, **kw):
        cfg = get_config(env_name, *a, **kw)
        if env_name == train.ENV_NAME:
            scales = cfg.reward_config.scales
            for key, value in changes.items():
                setattr(scales, key, value)
            info["reward_scales"] = scales.to_dict()
        return cfg

    wrapper = train.wrapper_torch.RSLRLBraxWrapper
    previous, cwd = sys.argv, Path.cwd()
    ROOT.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        dest = Path(temp) if check else ROOT
        log = dest / "logs" / name
        if log.exists():
            raise FileExistsError(f"Existing log at {log}. Preserve it before retrying.")
        try:
            os.chdir(dest)
            sys.argv = argv
            registry.get_default_config = configured
            train.wrapper_torch.RSLRLBraxWrapper = functools.partial(WarpPanda, check=check)
            start = time.perf_counter()
            train.main()
            torch.cuda.synchronize()
            info["run_seconds"] = round(time.perf_counter() - start, 3)
        finally:
            sys.argv = previous
            os.chdir(cwd)
            registry.get_default_config = get_config
            train.wrapper_torch.RSLRLBraxWrapper = wrapper
        last = log / f"model_{iters - 1}.pt"
        info["checkpoint"] = last.name
        info["sha256"] = hashlib.sha256(last.read_bytes()).hexdigest()
        points = EventAccumulator(str(log)).Reload().Scalars("Training/mean_reward")
        if not points or points[-1].step != iters-1 or not np.isfinite([p.value for p in points]).all():
            raise RuntimeError("Missing or non-finite final reward. Check TensorBoard logs.")
        def validate(values):
            if isinstance(values, dict):
                for v in values.values():
                    validate(v)
            elif isinstance(values, (tuple, list)):
                for v in values:
                    validate(v)
            elif isinstance(values, torch.Tensor) and not torch.isfinite(values).all():
                raise ValueError("Non-finite checkpoint")
        model = torch.load(last, map_location="cpu", weights_only=True)
        assert model["iter"] == iters-1
        validate(model)
        (log / "run.tmp").write_text(json.dumps(info, indent=2) + "\n")
        (log / "run.tmp").replace(log / "run.json")
        print("Validated checkpoint", last.name, "reward", points[-1].value, flush=True)
        if check:
            print("Preflight passed. Temporary weights discarded.", flush=True)

