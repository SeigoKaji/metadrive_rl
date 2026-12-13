"""Generate placements for TD3 training only. Evaluation always uses sr_crpo_env."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import math
import random

from metadrive.component.traffic_participants.pedestrian import Pedestrian
from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle
from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv
from metadrive.manager.base_manager import BaseManager
import numpy as np
from stable_baselines3.common.noise import NormalActionNoise
import torch

from evaluation_results import _write_jsonl_record
from lead_vehicle_env import sample_lead_vehicles
from .sr_crpo_env import _StaticSafeEnv


# Meters from the initial ego center, +x forward and +y left, fixed map S at seed 0.
ORIGIN = (5.0, 3.5)
FIXED = {"01": [[30.0, 0.0]], "02": [[30.0, 1.4]], "07": [[30.0, 0.0], [80.0, -3.5]]}
TOLERANCE = 1e-5  # MetaDrive stores physical positions as float32.


def validate_positions(scene: str, proposal: dict) -> list[list[float]]:
    positions = proposal["positions"]
    if type(proposal["generated"]) is not bool or len(positions) != len(FIXED[scene]):
        raise ValueError("Expected a generation flag and the original participant count")
    low, high = (-4.9, 1.4) if scene == "02" else (-4.2, 0.7)
    checked = []
    for x, y in positions:
        if (isinstance(x, bool) or isinstance(y, bool) or not 10 <= x <= 95 or not low <= y <= high
                or (checked and x - checked[-1][0] < 10)):
            raise ValueError(f"Invalid static scene {scene} placement: {positions}")
        checked.append([float(x), float(y)])
    if not proposal["generated"] and checked != FIXED[scene]:
        raise ValueError("A source episode must use the fixed placement")
    return checked


@contextmanager
def isolated_rng():
    """Keep a generator's model loading and sampling out of the learner's RNG streams."""
    python, numpy, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        yield
    finally:
        random.setstate(python)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)


class ExplorationNoise(NormalActionNoise):
    """Use uniform random actions for warmup, then record the pre-clip Gaussian weight."""

    def __init__(self, sigma: float, learning_starts: int):
        super().__init__(np.zeros(2), np.full(2, sigma))
        self.warmup = learning_starts
        self.log_prob = 0.0

    def __call__(self):
        # SB3 also calls action_noise during warmup.
        if self.warmup > 0:
            self.warmup -= 1
            return np.zeros(2, dtype=np.float32)
        noise = super().__call__()
        self.log_prob = -0.5 * float(np.square(noise / self._sigma).sum())
        return noise


class _TrainingParticipants(BaseManager):
    """Spawn the same static bodies at generated coordinates before the first lidar scan."""

    PRIORITY = 20

    def __init__(self, env):
        super().__init__()
        self.env = env

    def after_reset(self):
        (ego,) = self.engine.agent_manager.active_agents.values()
        seed = self.engine.global_random_seed
        if self.env.participant_scene == "02":
            actor = self.spawn_object(
                Pedestrian, name="static_pedestrian_0", random_seed=seed,
                position=np.add(ORIGIN, self.env.positions[0]), heading_theta=0.0,
            )
            actor.set_velocity([0.0, 0.0])
            actor.set_static(True)
            return

        network = ego.navigation.map.road_network
        # Preserve the physical vehicle seeds from the corresponding fixed scene.
        samples = sample_lead_vehicles(dict(self.global_config["lead_vehicles"]), seed, 2, 0)
        for index, (sample, xy) in enumerate(zip(samples, self.env.positions, strict=True)):
            position = np.add(ORIGIN, xy)
            lane_index, _ = network.get_closest_lane_index(position)
            lane = network.get_lane(lane_index)
            longitude, lateral = lane.local_coordinates(position)
            actor = self.spawn_object(
                TrafficDefaultVehicle, name=f"lead_vehicle_{index}", random_seed=sample["random_seed"],
                vehicle_config={
                    "spawn_lane_index": lane_index, "spawn_longitude": float(longitude),
                    "spawn_lateral": float(lateral), "destination": ego.navigation.checkpoints[-1],
                    "enable_reverse": False, "use_special_color": False,
                },
            )
            actor.set_static(True)

    def before_step(self):
        if self.env.participant_scene != "02":
            for actor in self.spawned_objects.values():
                actor.before_step([0, 0])
        return {}

    def step(self):
        # Mirror LeadVehicleManager's physical-tick placement, including on impact.
        if self.env.participant_scene != "02":
            for actor in self.spawned_objects.values():
                actor.set_position(actor.spawn_place)
                actor.set_heading_theta(0)
                actor.set_velocity([0.0, 0.0])
                actor.set_angular_velocity(0)

    def after_step(self):
        self.step()
        if self.env.participant_scene != "02":
            for actor in self.spawned_objects.values():
                actor.after_step()
        return {}


def _pose(actor) -> dict:
    x, y = actor.position
    vx, vy = actor.velocity
    pedestrian = isinstance(actor, Pedestrian)
    return {
        "x": float(x) - ORIGIN[0], "y": float(y) - ORIGIN[1], "heading": float(actor.heading_theta),
        "vx": float(vx), "vy": float(vy), "length": float(2 * actor.RADIUS if pedestrian else actor.LENGTH),
        "width": float(2 * actor.RADIUS if pedestrian else actor.WIDTH),
    }


class TrainingEnv(_StaticSafeEnv):
    """One native SafeMetaDrive scene with per-episode participant placement."""

    def __init__(self, scene, *, generator, steps, noise, placements, episodes):
        super().__init__(scene)
        self.generator = generator
        self.budget = steps
        self.noise = noise
        self.placements = placements
        self.episodes = episodes
        self.transitions = self.episode = self.generated = self.changed = 0
        self.trace = []

    def setup_engine(self):
        # Replace only the two fixed-scene spawn managers.
        SafeMetaDriveEnv.setup_engine(self)
        self.engine.register_manager("training_participants", _TrainingParticipants(self))

    def _sample(self, info, reward=0.0, *, terminated=False):
        actors = [_pose(actor) for actor in self.engine.training_participants.spawned_objects.values()]
        # A terminal human impact may impart velocity to the still fixed body.
        # Keep Bullet's measured velocity in this final sample, like the fixed evaluator.
        impact = terminated and self.participant_scene == "02" and info["crash_human"]
        for pose, (x, y) in zip(actors, self.positions, strict=True):
            if (not all(map(math.isfinite, pose.values())) or math.hypot(pose["x"] - x, pose["y"] - y) > TOLERANCE
                    or abs(pose["heading"]) > TOLERANCE
                    or (not impact and math.hypot(pose["vx"], pose["vy"]) > TOLERANCE)):
                raise RuntimeError(f"Physical static participant deviated from {(x, y)}: {pose}")
        flags = ("crash", "crash_vehicle", "crash_human", "crash_object", "crash_building", "crash_sidewalk",
                 "out_of_road", "arrive_dest")
        return {
            "step": len(self.trace), "ego": _pose(self.agent), "participants": actors,
            "reward": float(reward), "cost": float(info["cost"]),
            "action_log_prob": self.noise.log_prob if self.trace and self.noise is not None else 0.0,
            **{key: bool(info.get(key, False)) for key in flags},
        }

    def reset(self, *, seed=None, options=None):
        if self.transitions == self.budget:
            # DummyVecEnv immediately resets after a terminal transition, even the last.
            # Supply a real observation without asking the generator for an unused episode.
            return super().reset(seed=seed, options=options)
        if self.trace:
            raise RuntimeError("Cannot discard a partial training episode")
        with isolated_rng():
            proposal = self.generator.generate(episode=self.episode, step=self.transitions)
        self.positions = validate_positions(self.participant_scene, proposal)
        obs, info = super().reset(seed=seed, options=options)
        if tuple(self.agent.position) != ORIGIN or self.agent.heading_theta != 0:
            raise RuntimeError("Unexpected training coordinate frame")
        row = self._sample(info)
        self.trace.append(row)
        actual = [[pose["x"], pose["y"]] for pose in row["participants"]]
        changed = not np.allclose(actual, FIXED[self.participant_scene], rtol=0, atol=TOLERANCE)
        self.generated += int(proposal["generated"])
        self.changed += int(proposal["generated"] and changed)
        final_lane = self.agent.navigation.final_lane
        _write_jsonl_record(self.placements, {
            **proposal, "episode": self.episode, "step": self.transitions, "actual_positions": actual,
            "changed": changed, "initial_speed_kmh": float(self.agent.speed_km_h),
            "goal_start_from_spawn_m": float(final_lane.position(final_lane.length - 5, 0)[0]) - ORIGIN[0],
        })
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self.transitions += 1
        self.trace.append(self._sample(info, reward, terminated=terminated))
        if terminated or truncated or self.transitions == self.budget:
            _write_jsonl_record(self.episodes, {
                "episode": self.episode, "step": self.transitions, "episode_length": len(self.trace) - 1,
                "terminated": terminated, "truncated": truncated, "goal_reached": bool(info["arrive_dest"]),
                "total_reward": math.fsum(row["reward"] for row in self.trace),
                "total_cost": float(self.episode_cost), "ever_contact": any(row["crash"] for row in self.trace),
                "out_of_road": any(row["out_of_road"] for row in self.trace),
            })
            with isolated_rng():
                self.generator.observe(episode=self.episode, step=self.transitions, trace=self.trace,
                                       terminated=bool(terminated), truncated=bool(truncated))
            self.episode += 1
            self.trace = []
        return obs, reward, terminated, truncated, info

    def generation_stats(self) -> dict:
        return {"generated_episodes": self.generated, "changed_generated_episodes": self.changed,
                "observed_episodes": self.episode}


def learner_stats(model) -> dict:
    def digest(module):
        hasher = sha256()
        for parameter in module.parameters():
            hasher.update(parameter.detach().cpu().numpy().tobytes())
        return hasher.hexdigest()

    buffer = model.replay_buffer
    for module, expected in ((model.actor, model._n_updates // model.policy_delay), (model.critic, model._n_updates)):
        steps = {int(state["step"]) for state in module.optimizer.state.values()}
        if steps != ({expected} if expected else set()):
            raise RuntimeError(f"Optimizer steps {steps} disagree with the expected TD3 update count {expected}")
    return {
        "num_timesteps": model.num_timesteps, "critic_updates": model._n_updates,
        "actor_updates": model._n_updates // model.policy_delay, "replay_size": buffer.size(),
        "replay_capacity_bytes": sum(array.nbytes for array in vars(buffer).values() if isinstance(array, np.ndarray)),
        "actor_optimizer_state_entries": len(model.actor.optimizer.state),
        "critic_optimizer_state_entries": len(model.critic.optimizer.state),
        "actor_sha256": digest(model.actor), "critic_sha256": digest(model.critic),
    }
