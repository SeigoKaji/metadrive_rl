"""Use the official SceneStreamer Full model for static MetaDrive training resets.

Peng et al. (ICLR 2026), Appendices D and E.4, https://arxiv.org/abs/2506.23316.
The previous ego trajectory supplies the first second of history. The other
agents are introduced at the next AS group. Their sampled locations apply for
the entire new episode, with the same stationary bodies as in the fixed test.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path, PosixPath
import sys

import numpy as np
import torch


CODE_REVISION = "d52e3065ad53f50245c31a955afadce58b1ae51b"
SOURCE_SHA256 = "e12c38923bb9845e695ebc3b1c547a66618552a343cd2ef8bba290aed7ea145f"
WEIGHTS_REVISION = "603f1815ac01caf1ecb6cf0f5767a864f2c6c073"
WEIGHTS_SHA256 = "21e1ccb7b87a65c00920eaab776a6f4c3a3e21f5266c3192407714201a1fac8b"
WEIGHTS = "scenestreamer-full-large.ckpt"
VEHICLE = (4.515, 1.852, 1.19)
PEDESTRIAN = (0.70, 0.70, 1.75)
# Centers of the source lane or road-line segments, relative to the ego spawn.
ANCHORS = {"01": [(30.0, 0.0)], "02": [(30.0, 1.75)], "07": [(30.0, 0.0), (80.0, -3.5)]}
HISTORY_FIELDS = ("x", "y", "heading", "vx", "vy")


def _load(root: Path):
    """Check the pinned public code and checkpoint before import/deserialization."""
    source = root / "official"
    checkpoint = root / WEIGHTS
    with checkpoint.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != WEIGHTS_SHA256:
        raise ValueError("Unexpected SceneStreamer checkpoint SHA-256")
    digest = sha256()
    for path in sorted(p for p in source.rglob("*") if p.suffix in {".py", ".yaml"}):
        digest.update(path.relative_to(source).as_posix().encode() + b"\0" + sha256(path.read_bytes()).digest())
    if digest.hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected SceneStreamer source or configuration SHA-256")

    # Extra packages belong to this experiment only. Never invoke HF or Lightning's checkpoint loader.
    sys.path[:0] = [str(source), str(root / "lib")]
    try:
        from omegaconf import OmegaConf
        from scenestreamer.infer.scenestreamer_generator import SceneStreamerGenerator
        from scenestreamer.models.scenestreamer_model import SceneStreamer
        from scenestreamer.utils import REPO_ROOT
    finally:
        del sys.path[:2]
    if source.resolve() != REPO_ROOT:
        raise RuntimeError("The loaded SceneStreamer package differs from the verified source")
    configs = source / "cfgs"
    config = OmegaConf.merge(OmegaConf.load(configs / "motion_default.yaml"),
                             OmegaConf.load(configs / "scenestreamer-full-large.yaml"))
    # Disjoint map and offset masks below guarantee physical separation at spawn.
    config.EVALUATION.TG_REJECT_SAMPLING = False
    model = SceneStreamer(config)
    with torch.serialization.safe_globals([PosixPath]):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("model."): v for k, v in payload["state_dict"].items()}, strict=True)
    return SceneStreamerGenerator(model.eval(), torch.device("cpu"))


def _encode_road(model) -> dict:
    """Two 3.5 m lanes, their markings and outer boundary on S, map seed zero."""
    from metadrive.type import MetaDriveType
    from scenestreamer.dataset.preprocessor import process_map_and_traffic_light

    x = np.array([*range(-5, 117), 116.3259048461914], dtype=np.float32)
    lines = [(0.0, MetaDriveType.LANE_SURFACE_STREET), (-3.5, MetaDriveType.LANE_SURFACE_STREET),
             (1.75, MetaDriveType.LINE_SOLID_SINGLE_WHITE), (-1.75, MetaDriveType.LINE_BROKEN_SINGLE_WHITE),
             (-5.25, MetaDriveType.BOUNDARY_LINE)]
    features = {
        str(i): {"type": kind, "polyline": np.stack([x, np.full_like(x, y), np.zeros_like(x)], axis=1)}
        for i, (y, kind) in enumerate(lines)
    }
    data = process_map_and_traffic_light(
        data_dict={}, scenario={}, map_feature=features, dynamic_map_states={}, track_length=11,
        max_vectors=30, max_map_features=3000, max_length_per_map_feature=10, max_traffic_lights=1,
        remove_traffic_light_state=False, limit_map_range=False, is_scenestreamer=True,
    )
    # The official preprocessor subtracts a map center. Supply segment-local points
    # to PointNet and express segment poses in the common training frame. All headings are zero.
    for start in (0, 3):
        data["encoder/map_feature"][:, :, start:start + 3] -= data["encoder/map_position"][:, None, :]
    data["encoder/map_position"] += data["metadata/map_center"]
    batch = {k: torch.from_numpy(v)[None] for k, v in data.items() if k.startswith("encoder/")}
    return model.prepare_map_tokens(batch)


class _StaticSceneStreamer:
    def __init__(self, scene: str, seed: int, root: Path):
        if scene not in ANCHORS:
            raise ValueError(f"Unsupported static scene: {scene}")
        self.scene = scene
        self.seed = seed
        self.history = None
        self.history_episode = None
        self.generator = _load(root)
        model = self.generator.model
        self.road = _encode_road(model)
        self.shape = PEDESTRIAN if scene == "02" else VEHICLE
        self.offset_masks = self._offset_masks(model.trafficgen_tokenizer)
        self.map_masks = []
        centers = self.road["encoder/map_position"][0, :, :2]
        for x, y in ANCHORS[scene]:
            mask = ((centers[:, 0] - x).abs() <= 11) & (centers[:, 1] == y)
            if mask.sum() != 3:
                raise RuntimeError("Expected three valid map segments for this participant")
            self.map_masks.append(mask)
        self.map_samples = []
        head = model.trafficgen_head
        self.hooks = [head.map_id_head.register_forward_hook(self._map_logits),
                      head.output_layer.register_forward_hook(self._offset_logits)]

    def _offset_masks(self, tokenizer) -> list[torch.Tensor]:
        """Mask disallowed tokens before softmax without moving a sampled participant."""
        fields = ("length", "width", "height", "position_x", "position_y", "heading", "velocity_x", "velocity_y")
        masks = []
        for key, value in zip(fields, (*self.shape, None, None, 0.0, 0.0, 0.0), strict=True):
            ids = torch.arange(tokenizer.num_bins[key])
            bins = tokenizer.de_bucketize(ids, key)
            if key == "position_x":
                mask = bins.abs() <= 4.5
            elif key == "position_y":
                mask = ((bins >= -0.75) & (bins <= -0.5)) if self.scene == "02" else bins.abs() <= 0.5
            else:
                mask = ids == tokenizer.bucketize(torch.tensor(value), key)
            masks.append(mask)
        return masks

    def _map_logits(self, module, args, logits):
        mask = self.map_masks[len(self.map_samples)]
        candidates = mask.nonzero().flatten()
        restricted = torch.full_like(logits, -torch.inf)
        restricted[..., candidates] = logits[..., candidates]
        self.map_samples.append({
            "candidate_ids": candidates.tolist(),
            "probabilities": torch.softmax(logits[0, -1, candidates], dim=0).tolist(),
        })
        return restricted

    def _offset_logits(self, module, args, logits):
        mask = self.offset_masks[logits.shape[1] - 1]
        logits[:, -1, ~mask] = -torch.inf
        return logits

    def _inputs(self) -> dict:
        model = self.generator.model
        n = len(self.map_masks)
        # Slots for background agents are invalid until the generator introduces them.
        state = torch.zeros(1, 11, n + 1, 6)
        valid = torch.zeros(1, 11, n + 1, dtype=torch.bool)
        valid[:, :, 0] = True
        if self.history is not None:
            state[0, :, 0, [0, 1, 3, 4, 5]] = torch.from_numpy(self.history)
        agent_type = model.ped_id if self.scene == "02" else model.veh_id
        inputs = {
            **self.road,
            "decoder/agent_position": state[..., :3], "decoder/agent_heading": state[..., 3],
            "decoder/agent_velocity": state[..., 4:], "decoder/agent_valid_mask": valid,
            "decoder/agent_type": torch.tensor([[model.veh_id] + [agent_type] * n]),
            "decoder/current_agent_shape": torch.tensor([[VEHICLE] + [self.shape] * n]),
            "encoder/modeled_agent_id": torch.arange(n + 1)[None],
            "decoder/sdc_index": torch.zeros(1, dtype=torch.long),
        }
        data, _ = model.motion_tokenizer.tokenize(inputs)
        return data

    @torch.inference_mode()
    def generate(self, *, episode: int, step: int) -> dict:
        sampling_seed = int(np.random.SeedSequence([self.seed, episode]).generate_state(1)[0])
        sampler = self.generator
        self.map_samples = []
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(sampling_seed)
            data = self._inputs()
            sampler.reset(new_data_dict=data)
            # The official tokenizer samples 10 Hz tracks every 5 frames. AS groups
            # occur every two model steps, so 11 ego samples give one full prefix.
            prefix = 2 if self.history is not None else 0
            for t in range(prefix):
                sampler.current_step = t
                sampler._step_generate_trafficlight(teacher_forcing=True)
                if t == 0:
                    sampler._step_generate_trafficgen_no_agent_state(teacher_forcing_from_gt=True)
                else:
                    sampler.state = sampler.STATE_TRAFFICGEN_SKIPPED
                sampler._step_generate_motion(teacher_forcing=True, allow_newly_added=False, teacher_forcing_sdc=True)
            sampler.current_step = prefix
            sampler._step_generate_trafficlight(teacher_forcing=True)
            sampler._step_generate_trafficgen_with_agent_state(teacher_forcing_from_gt=True)
        decoded = sampler.step_info_dict
        if (not decoded["agent_valid_mask"].all() or decoded["agent_velocity"][0, 1:].any()
                or decoded["agent_heading"][0, 1:].any()):
            raise RuntimeError("SceneStreamer did not decode stationary participants")
        positions = decoded["agent_position"][0, 1:]
        centers = self.road["encoder/map_position"][0, :, :2]
        for sample, position in zip(self.map_samples, positions, strict=True):
            ids = sample["candidate_ids"]
            index = ids[int((centers[ids, 0] - position[0]).abs().argmin())]
            offset = position - centers[index]
            if abs(offset[0]) > 4.50001:
                raise RuntimeError("Unexpected distance from SceneStreamer anchor")
            sample.update(map_id=index, map_position=centers[index].tolist(), offset=offset.tolist())
        return {
            "generated": True, "positions": positions.tolist(), "sampling_seed": sampling_seed,
            "history_episode": self.history_episode, "history": None if self.history is None else self.history.tolist(),
            "ego_motion_tokens": data["decoder/target_action"][0, :prefix, 0].tolist(),
            "agent_state_samples": self.map_samples, "decoded_shapes": decoded["agent_shape"][0, 1:].tolist(),
        }

    def observe(self, *, episode: int, step: int, trace: list[dict], terminated: bool, truncated: bool) -> None:
        # As in the official RL wrapper, retain the last usable history for short episodes.
        if len(trace) >= 11 and (terminated or truncated):
            history = np.array([[row["ego"][k] for k in HISTORY_FIELDS] for row in trace[:11]], dtype=np.float32)
            if not np.isfinite(history).all():
                raise ValueError("Non-finite ego history")
            self.history = history
            self.history_episode = episode

    def description(self) -> dict:
        settings = {
            "generator": "SceneStreamer Full (static AS generation)", "scene": self.scene, "seed": self.seed,
            "source": "https://github.com/VAIL-UCLA/SceneStreamer", "revision": CODE_REVISION,
            "source_sha256": SOURCE_SHA256, "weights": WEIGHTS, "weights_sha256": WEIGHTS_SHA256,
            "weights_repository": "pengzhenghao97/scenestreamer", "weights_revision": WEIGHTS_REVISION,
            "parameters": sum(p.numel() for p in self.generator.model.parameters()), "device": "cpu",
            "history_fields": list(HISTORY_FIELDS), "history_dt_s": 0.1, "history_frames": 11,
            "history_source": "First second of latest complete episode with at least ten transitions, else spawn",
            "ego_reset": "History conditions placement only. Each new episode starts with the ego at rest at (0, 0) m.",
            "agent_motion": "zero velocity and heading forced by token masks, static throughout MetaDrive episode",
            "sampling": "At every reset, sample a map segment and relative position from masked model logits",
            "anchor_options_m": [self.road["encoder/map_position"][0, mask, :2].tolist() for mask in self.map_masks],
            "relative_x_m": [-4.5, 4.5], "relative_y_m": [-0.75, -0.5] if self.scene == "02" else [-0.5, 0.5],
            "shape_m": list(self.shape), "shape_condition": "nearest model bins, actual MetaDrive dimensions at spawn",
        }
        if self.scene == "02":
            settings["pedestrian_y_m"] = {
                "frame": "left of the ego spawn", "training_options": [1.0, 1.25],
                "fixed_evaluation": 1.4, "fixed_evaluation_in_training_options": False,
            }
        return settings

    def close(self) -> None:
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()


def build_generator(*, scene: str, seed: int, assets: Path, output_dir: Path, steps: int) -> _StaticSceneStreamer:
    """Build an independent sampler. The shared TD3 runner records each proposal in placements.jsonl."""
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        return _StaticSceneStreamer(scene, seed, assets / "streamer")
