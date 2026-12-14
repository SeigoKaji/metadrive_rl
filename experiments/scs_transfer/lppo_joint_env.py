"""Balance LPPO experience across fixed scenes without restarting MetaDrive."""

from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv

from lead_vehicle_env import LeadVehicleManager

from .lppo_env import _LPPOEnv
from .static_pedestrian import STATIC_PEDESTRIAN_CONFIG, StaticPedestrianManager


TRAIN_SCENES = {"B": ("01", "07"), "C": ("01", "02", "07"), "D": ("01", "02", "07")}


class _JointVehicles(LeadVehicleManager):
    def after_reset(self):
        if "lead_vehicles" in self.global_config:
            super().after_reset()


class _JointPedestrians(StaticPedestrianManager):
    def after_reset(self):
        if "static_pedestrian" in self.global_config:
            super().after_reset()


class _JointEnv(_LPPOEnv):
    def __init__(self, arm: str):
        if arm not in TRAIN_SCENES:
            raise ValueError(f"Unsupported LPPO training arm: {arm!r}")
        self.scene_steps = dict.fromkeys(TRAIN_SCENES[arm], 0)
        super().__init__("01")
        # Scene 07 uses the same distances and speed as 01, with two vehicles
        # and the lane draw from the fixed map seed.
        single = self.config["lead_vehicles"]
        self._vehicle_configs = {
            "01": single, "07": single.copy().update({"count": [2, 2], "lane": "random"}),
        }

    def setup_engine(self):
        # Both managers always run before_reset to remove the preceding actors.
        # Only the manager with an active configuration spawns new ones.
        SafeMetaDriveEnv.setup_engine(self)
        self.engine.register_manager("lead_vehicle_manager", _JointVehicles())
        if "02" in self.scene_steps:
            self.engine.register_manager("static_pedestrian_manager", _JointPedestrians())

    def reset(self, *, seed=None, options=None):
        # Dict insertion order resolves ties in TRAIN_SCENES order.
        self.participant_scene = min(self.scene_steps, key=self.scene_steps.__getitem__)
        self.config.remove_keys(("lead_vehicles", "static_pedestrian"))
        if self.participant_scene == "02":
            self.config.update({"static_pedestrian": STATIC_PEDESTRIAN_CONFIG})
        else:
            self.config["lead_vehicles"] = self._vehicle_configs[self.participant_scene]
        return super().reset(seed=seed, options=options)

    def step(self, action):
        transition = super().step(action)
        self.scene_steps[self.participant_scene] += 1
        return transition


def make_env(arm: str) -> _JointEnv:
    return _JointEnv(arm)
