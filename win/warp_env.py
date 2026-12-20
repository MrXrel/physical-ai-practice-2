"""Windows CUDA adapter for Playground 0.1.0 PandaPickCube.

Observation, reward and reset semantics adapted from Google DeepMind's
pick.py, wrapper.py and wrapper_torch.py (Apache-2.0, Copyright 2025
DeepMind Technologies Limited). The MJWarp solver is bundled with MJX.
"""
import jax
import jax.numpy as jnp
import numpy as np
import torch
import warp as wp
from mujoco.mjx.third_party import mujoco_warp as mjw
from tensordict import TensorDict


class WarpPanda:
    """RSL-RL interface. Keep rollout tensors on the same GPU as PPO."""

    def __init__(self, env, num_actors, seed, episode_length, action_repeat,
                 device_rank, *, check=False):
        assert action_repeat == 1 and device_rank == 0
        assert np.array_equal(env._robot_qposadr, np.arange(9))
        assert not env._sample_orientation and env.mj_model.nmocap == 1
        self.device = torch.device("cuda:0")
        self.raw, self.num_envs = env, num_actors
        self.max_episode_length, self.num_actions = episode_length, env.action_size
        self.cfg = {}
        self.scales = env._config.reward_config.scales.to_dict()
        self.check = check
        self.num_obs = env.observation_size
        self.num_privileged_obs = None
        self.sensors = tuple(int(env.mj_model.sensor_adr[k]) for k in env._floor_hand_found_sensor)
        self.stream = torch.cuda.Stream(device=self.device)
        self.wpstream = wp.stream_from_torch(self.stream)

        # Reproduce both splits used in RSLRLBraxWrapper and BraxAutoResetWrapper.
        key = jax.random.split(jax.random.PRNGKey(seed))[0]
        keys = jax.random.split(key, num_actors)
        keys = jax.vmap(jax.random.split)(keys)[..., 1]
        def initial(k):
            state = env.reset(k)
            return state.obs, state.data.qpos, state.data.ctrl, state.info["target_pos"]
        arrays = jax.jit(jax.vmap(initial))(keys)
        def cuda(a):
            return torch.tensor(np.asarray(a), device=self.device, dtype=torch.float32)
        self.first_obs, self.first_q, self.first_ctrl, self.target = map(cuda, arrays)
        assert self.first_obs.shape == (num_actors, self.num_obs)
        self.lo, self.hi = cuda(env._lowers), cuda(env._uppers)
        self.target_rot = cuda([1, 0, 0, 0, 1, 0])
        self.steps = torch.zeros(num_actors, device=self.device, dtype=torch.int32)
        self.reached = torch.zeros(num_actors, device=self.device, dtype=torch.bool)
        self.checked = False
        torch.cuda.synchronize()
        with torch.cuda.stream(self.stream), wp.ScopedStream(self.wpstream):
            self.model = mjw.put_model(env.mj_model)
            self.data = mjw.make_data(env.mj_model, nworld=num_actors,
                                      naconmax=env._config.nconmax, njmax=env._config.njmax)
            for name in ("qpos", "qvel", "qacc_warmstart", "time", "ctrl", "mocap_pos",
                         "mocap_quat", "site_xpos", "site_xmat", "xpos", "xmat", "sensordata"):
                view = wp.to_torch(getattr(self.data, name))
                assert view.device == self.device, name
                setattr(self, name, view)
            self.mocap_pos[:, 0].copy_(self.target)
            self.mocap_quat.zero_()
            self.mocap_quat[:, 0, 0].fill_(1.)
            self.reset()
            # Compile the exact kernels before capturing physics. Capture the
            # tensor operations separately to respect both memory allocators.
            mjw.step(self.model, self.data)
            self._finish()
            self.stream.synchronize()
            with wp.ScopedCapture(stream=self.wpstream) as capture:
                for _ in range(env.n_substeps):
                    mjw.step(self.model, self.data)
            self.physics = capture.graph
            self.post = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.post, stream=self.stream):
                self.outputs = self._finish()
            self.reset()
        torch.cuda.synchronize()
        print(f"Simulation on {self.qpos.device}: {num_actors} worlds, "
              f"{env.n_substeps} substeps, {self.num_obs} observations. "
              f"Free GPU memory {torch.cuda.mem_get_info()[0]/2**30:.2f} GiB", flush=True)

    def wrap(self, obs):
        return TensorDict({"state": obs}, batch_size=[self.num_envs])

    def reset(self):
        self.qpos.copy_(self.first_q)
        self.ctrl.copy_(self.first_ctrl)
        self.qvel.zero_()
        self.time.zero_()
        self.qacc_warmstart.zero_()
        self.steps.zero_()
        self.reached.zero_()
        return self.wrap(self.first_obs.clone())

    def get_observations(self):
        return self.reset()

    def _values(self):
        e = self.raw
        grip = self.site_xpos[:, e._gripper_site]
        box = self.xpos[:, e._obj_body]
        mat = self.xmat[:, e._obj_body].flatten(1)
        gripper_mat = self.site_xmat[:, e._gripper_site].flatten(1)
        diff = self.target - box
        rot = self.target_rot - mat[:, :6]
        delta = box - grip
        obs = torch.cat((self.qpos, self.qvel, grip, gripper_mat[:, 3:],
                         mat[:, 3:], delta, diff, rot, self.ctrl-self.qpos[:, :8]), dim=1)
        def norm(x):
            return torch.linalg.vector_norm(x, dim=1)
        distance = norm(delta)
        reached = self.reached | (distance < .012)
        hit = torch.stack([self.sensordata[:, i] > 0 for i in self.sensors], dim=1).any(dim=1)
        raw = dict(gripper_box=1-torch.tanh(5*distance),
                   box_target=(1-torch.tanh(5*(.9*norm(diff)+.1*norm(rot)))) * reached,
                   no_floor_collision=(~hit).float(),
                   robot_target_qpos=1-torch.tanh(norm(self.qpos[:, :7]-self.first_q[:, :7])))
        reward = sum(raw[k]*self.scales[k] for k in raw).clamp(-1e4, 1e4)
        oob = (box.abs() > 1).any(dim=1) | (box[:, 2] < 0)
        raw["out_of_bounds"] = oob.float()
        terminal = oob | self.qpos.isnan().any(dim=1) | self.qvel.isnan().any(dim=1)
        return obs, reward, reached, terminal, raw

    def _finish(self):
        obs, rewards, reached, terminal, raw = self._values()
        self.steps.add_(1)
        limit = self.steps >= self.max_episode_length
        done = terminal | limit
        # The default Brax wrapper caches the first physics state and
        # observation. It preserves info (including reached_box) on timeout.
        self.reached.copy_(reached)
        self.steps.masked_fill_(done, 0)
        self.time.masked_fill_(done, 0.)
        d = done[:, None]
        self.qpos.copy_(torch.where(d, self.first_q, self.qpos))
        self.ctrl.copy_(torch.where(d, self.first_ctrl, self.ctrl))
        self.qvel.masked_fill_(d, 0.)
        self.qacc_warmstart.masked_fill_(d, 0.)
        return (torch.where(d, self.first_obs, obs), rewards, done.float(),
                (limit & ~terminal).float(), {k: v.mean() for k, v in raw.items()})

    def step(self, action):
        assert action.device == self.device
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            self.ctrl.add_(action.clamp(-1., 1.) * self.raw._action_scale)
            self.ctrl.clamp_(self.lo, self.hi)
            wp.capture_launch(self.physics, stream=self.wpstream)
            if self.check and not self.checked:
                self._validate()
                self.checked = True
            self.post.replay()
        current.wait_stream(self.stream)
        obs, rewards, dones, truncated, metrics = self.outputs
        # PPO stores the preceding observation until process_env_step.
        # Avoid aliasing the buffers written by the next graph replay.
        return (self.wrap(obs.clone()), rewards.clone(), dones.clone(),
                {"time_outs": truncated.clone(), "log": {k:v.clone() for k,v in metrics.items()}})

    def _validate(self):
        """Compare with the original JAX functions on identical post-step data."""
        env = self.raw
        keys = ("qpos","qvel","ctrl","site_xpos","site_xmat","xpos","xmat",
                "mocap_pos","mocap_quat","sensordata")
        n = min(16, self.num_envs)
        arrays = {k: jnp.asarray(getattr(self, k)[:n].cpu().numpy()) for k in keys}
        base = env.reset(jax.random.PRNGKey(42)).data
        def compare(fields, target, reached):
            data = base.replace(**fields)
            info = {"target_pos": target, "reached_box": reached}
            return env._get_obs(data, info), env._get_reward(data, info)
        for flag in (0., 1.):
            self.reached.fill_(bool(flag))
            expected, components = jax.vmap(compare)(
                arrays, jnp.asarray(self.target[:n].cpu().numpy()), jnp.full((n,), flag))
            actual, reward, _, _, raw = self._values()
            np.testing.assert_allclose(actual[:n].cpu(), np.asarray(expected), atol=2e-6)
            for k, value in components.items():
                np.testing.assert_allclose(raw[k][:n].cpu(), np.asarray(value), atol=2e-6)
            total = sum(v*self.scales[k] for k,v in components.items())
            np.testing.assert_allclose(reward[:n].cpu(), np.asarray(total), atol=2e-5)
        self.reached.zero_()
        assert (self.qpos != self.first_q).any().item()
        assert torch.allclose(self.time, torch.full_like(self.time, env.dt), atol=1e-6)
        print(f"PASS: JAX observations and all rewards agree for {n} GPU states, "
              "both values of reached_box. Physics advanced on CUDA.", flush=True)
