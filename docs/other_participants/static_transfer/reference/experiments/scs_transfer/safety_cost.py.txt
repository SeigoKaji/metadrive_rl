"""Safety cost for MetaDrive steps, including collisions with pedestrians.

MetaDriveEnv.cost_function() returns ``info["cost"]`` for leaving the road and
for collisions with vehicles and objects.  It does not count collisions with
pedestrians (``crash_human``).  This module counts all four events from the
termination flags that MetaDriveEnv.done_function() puts in every step info.

``safety_cost`` uses only the standard library.  ``SafetyCostInfo`` additionally
needs Gymnasium.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym


COST_KEY = "safety_cost"
COMPONENTS_KEY = "safety_cost_components"
CONTACT_FLAGS = ("crash_vehicle", "crash_object", "crash_human")
COST_COMPONENTS = (*CONTACT_FLAGS, "out_of_road")


def safety_cost(info: dict[str, Any]) -> tuple[float, dict[str, bool]]:
    """Return 1.0 if any counted event occurred in this step, else 0.0, and the event flags."""
    missing = [name for name in COST_COMPONENTS if name not in info]
    if missing:
        raise KeyError(f"MetaDrive step info lacks the termination flags {missing}")
    components = {name: bool(info[name]) for name in COST_COMPONENTS}
    return float(any(components.values())), components


class SafetyCostInfo(gym.Wrapper):
    """Add ``info["safety_cost"]`` and ``info["safety_cost_components"]`` on every step."""

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        cost, components = safety_cost(info)
        info[COST_KEY] = cost
        info[COMPONENTS_KEY] = components
        return observation, reward, terminated, truncated, info
