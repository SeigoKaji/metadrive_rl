"""A stationary MetaDrive pedestrian at the outer edge of the ego lane."""

import math

from metadrive.component.traffic_participants.pedestrian import Pedestrian
from metadrive.manager.base_manager import BaseManager


STATIC_PEDESTRIAN_CONFIG = {
    "distance_m": 30.0,
    "radius_m": Pedestrian.RADIUS,
    "height_m": Pedestrian.HEIGHT,
}


class StaticPedestrianManager(BaseManager):
    """Spawn a physical pedestrian after the ego route is initialized."""

    PRIORITY = 20

    def before_reset(self):
        super().before_reset()
        self.records = []

    @property
    def pedestrians(self):
        return list(self.spawned_objects.values())

    def after_reset(self):
        (ego,) = self.engine.agent_manager.active_agents.values()
        navigation = ego.navigation
        graph = navigation.map.road_network.graph
        roads = list(zip(navigation.checkpoints, navigation.checkpoints[1:]))
        ordinal = ego.lane_index[2]
        config = self.global_config["static_pedestrian"]
        spawn_s = ego.lane.local_coordinates(ego.position)[0]
        longitude = spawn_s + config["distance_m"]

        for start, end in roads:
            lane, adjacent_lane = graph[start][end]
            if ordinal == 1:
                lane, adjacent_lane = adjacent_lane, lane
            if longitude <= lane.length:
                break
            longitude -= lane.length
        else:
            raise ValueError("route is too short for the requested static pedestrian distance")

        _, adjacent_offset = lane.local_coordinates(adjacent_lane.position(longitude, 0))
        inset = lane.width_at(longitude) / 2 - config["radius_m"]
        lateral = -math.copysign(inset, adjacent_offset)
        pedestrian = self.spawn_object(
            Pedestrian, name="static_pedestrian_0", random_seed=self.engine.global_random_seed,
            position=lane.position(longitude, lateral), heading_theta=lane.heading_theta_at(longitude),
        )
        pedestrian.set_velocity([0.0, 0.0])
        pedestrian.set_static(True)
        self.records.append({
            "pedestrian_id": pedestrian.id,
            "distance_m": config["distance_m"],
            "lane_index": lane.index,
            "spawn_longitude": longitude,
            "spawn_lateral_m": lateral,
            "speed_kmh": 0.0,
            "radius_m": config["radius_m"],
            "height_m": config["height_m"],
        })
