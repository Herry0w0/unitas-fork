"""Episode-native real-robot Galbot G1 dataset (``galbot_episode_v1``)."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from torch.utils.data import Dataset

from unitas.inference.robots.frames import EEF_POSE_CONVENTION
from unitas.training.data.hdf5_utils import EpisodeVideoCache, take_h5_frames
from unitas.training.data.pipeline import (
    apply_common_pipeline,
    empty_scene_trajectory,
    select_and_convert,
)
from unitas.training.data.storage import (
    EpisodeObjectStore,
    is_portable_episode_manifest,
    load_portable_episode_manifest,
)

HDF5_FORMAT = "galbot_episode_v1"
CAMERA_LAYOUT = (("cam0", "head_camera"), ("cam1", "left_camera"), ("cam2", "right_camera"))

final_keys = {
    "scene_flows",
    "scene_supervised_mask",
    "robot_flows",
    "robot_exists",
    "history_robot_flows",
    "history_robot_exists",
    "eef_poses",
    "eef_open",
    "eef_exists",
    "history_eef_poses",
    "history_eef_open",
    "history_eef_exists",
    "__key__",
    "__domain__",
    "language_instruction",
    "task",
    "galbot_task",
    "robot_type",
    "eef_pose_convention",
    "galbot_coordinate_frame",
    "episode_path",
    "clip_start",
    "clip_frame_indices",
    "history_frame_indices",
    "future_valid_mask",
    "history_valid_mask",
}
for _cam_idx in range(3):
    _prefix = f"cam{_cam_idx}"
    final_keys.update(
        {
            f"{_prefix}_initial_rgb",
            f"{_prefix}_initial_depth",
            f"{_prefix}_intrinsic",
            f"{_prefix}_extrinsic",
            f"{_prefix}_exists",
        }
    )


def _stable_int_hash(*parts: object) -> int:
    payload = "\x00".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "little")


@dataclass(frozen=True)
class GalbotEpisodeRecord:
    path: str
    task: str
    language_instruction: str
    episode_id: int
    num_frames: int
    source_fps: float
    robot_type: str
    coordinate_frame: str
    first_start: int
    last_start: int

    @property
    def num_clips(self) -> int:
        return max(0, self.last_start - self.first_start + 1)


def _scan_galbot_episodes(root: Path) -> list[GalbotEpisodeRecord]:
    if root.is_file():
        paths = [root]
    else:
        paths = sorted(set(root.glob("episode*.hdf5")) | set(root.glob("episodes/episode*.hdf5")))
        if not paths:
            paths = sorted(root.rglob("*.hdf5"))

    required = (
        "frames/left_eef_pose_xyzw",
        "frames/right_eef_pose_xyzw",
        "frames/left_gripper_open",
        "frames/right_gripper_open",
        "frames/left_robot_flows",
        "frames/right_robot_flows",
        "frames/eef_exists",
        "frames/robot_exists",
    )
    records: list[GalbotEpisodeRecord] = []
    for path in paths:
        with h5py.File(path, "r") as handle:
            if str(handle.attrs.get("format", "")) != HDF5_FORMAT:
                continue
            if not bool(handle.attrs.get("episode_complete", False)):
                continue
            if not all(key in handle for key in required):
                continue
            if (
                "cameras/head_camera/rgb_mp4_bytes" not in handle
                or "cameras/head_camera/depth_avi_bytes" not in handle
            ):
                continue
            num_frames = int(handle.attrs.get("num_frames", handle["frames/left_eef_pose_xyzw"].shape[0]))
            if num_frames <= 0:
                continue
            task = str(handle.attrs.get("task", path.parent.name))
            instruction = str(handle.attrs.get("language_instruction", task))
            episode_id = int(handle.attrs.get("episode_index", len(records)))
            source_fps = float(handle.attrs.get("fps", 30.0))
            robot_type = str(handle.attrs.get("robot_type", "galbot_one_golf"))
            coord_frame = str(handle.attrs.get("coordinate_frame", "bimanual_midpoint"))
        records.append(
            GalbotEpisodeRecord(
                path=str(path),
                task=task,
                language_instruction=instruction,
                episode_id=episode_id,
                num_frames=num_frames,
                source_fps=source_fps,
                robot_type=robot_type,
                coordinate_frame=coord_frame,
                first_start=0,
                last_start=num_frames - 1,
            )
        )
    if not records:
        raise FileNotFoundError(f"No complete {HDF5_FORMAT} episodes found below {root}")
    return records


def discover_galbot_episodes(root: str | Path, horizon: int) -> list[GalbotEpisodeRecord]:
    del horizon
    if is_portable_episode_manifest(root):
        payload, values = load_portable_episode_manifest(root, dataset_names={"galbot"})
        default_fps = float(payload.get("fps", 30.0))
        default_robot = str(payload.get("robot_type", "galbot_one_golf"))
        default_frame = str(payload.get("coordinate_frame", "bimanual_midpoint"))
        records: list[GalbotEpisodeRecord] = []
        for idx, item in enumerate(values):
            num_frames = int(item["num_frames"])
            if num_frames <= 0:
                continue
            task = str(item.get("task", "galbot_task"))
            records.append(
                GalbotEpisodeRecord(
                    path=str(item["path"]),
                    task=task,
                    language_instruction=str(item.get("language_instruction", task)),
                    episode_id=int(item.get("episode_id", idx)),
                    num_frames=num_frames,
                    source_fps=float(item.get("fps", default_fps)),
                    robot_type=str(item.get("robot_type", default_robot)),
                    coordinate_frame=str(item.get("coordinate_frame", default_frame)),
                    first_start=0,
                    last_start=num_frames - 1,
                )
            )
        if not records:
            raise FileNotFoundError(f"No valid {HDF5_FORMAT} records in manifest {root}")
        return records
    return _scan_galbot_episodes(Path(root))


class GalbotEpisodeDataset(Dataset):
    """Episode-native loader for pre-baked Galbot G1 ``galbot_episode_v1`` HDF5 files.

    Supports automatic temporal striding from higher-rate HDF5 recordings (e.g., 30 Hz)
    to the training config's target ``target_fps`` (e.g., 15 Hz), while preserving every
    source frame as a valid clip start anchor.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        horizon: int = 20,
        mode: str = "train",
        seed: int = 0,
        grid_size: float = 0.005,
        max_scene_points: int = 12000,
        num_gripper_tokens_per_arm: int = 20,
        scene_drop_rate: float = 0.99,
        deterministic_train: bool = False,
        enable_scene_flow: bool = False,
        load_cameras: bool = True,
        center: bool = False,
        target_fps: float | None = None,
        depth_drop_rate: float = 0.0,
    ) -> None:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if mode not in {"train", "test"}:
            raise ValueError(f"mode must be 'train' or 'test', got {mode!r}")
        if not 0.0 <= float(depth_drop_rate) <= 1.0:
            raise ValueError(f"depth_drop_rate must be in [0, 1], got {depth_drop_rate}")
        if enable_scene_flow:
            raise ValueError(
                "Real-robot galbot_episode_v1 episodes do not contain 3D object part_mask/part_pose "
                "annotations; set `scene_flow: false` in the dataset config."
            )
        self.root = str(root)
        self.horizon = int(horizon)
        self.mode = mode
        self.seed = int(seed)
        self.grid_size = float(grid_size)
        self.max_scene_points = int(max_scene_points)
        self.num_gripper_tokens_per_arm = int(num_gripper_tokens_per_arm)
        self.scene_drop_rate = float(scene_drop_rate)
        self.deterministic_train = bool(deterministic_train)
        self.enable_scene_flow = False
        self.load_cameras = bool(load_cameras)
        self.center = bool(center)
        self.target_fps = float(target_fps) if target_fps is not None else None
        self.depth_drop_rate = float(depth_drop_rate)
        self.records = discover_galbot_episodes(root, self.horizon)
        self.video_cache = EpisodeVideoCache()
        self.episode_store = EpisodeObjectStore()

    def __len__(self) -> int:
        return len(self.records)

    def clip_count(self, index: int) -> int:
        return self.records[index].num_clips

    def load_clip_at(self, index: int, start: int) -> dict:
        record = self.records[index]
        if not record.first_start <= start <= record.last_start:
            raise IndexError(f"invalid clip start {start} for {record.path}")
        return self.load_clip(record, start)

    def choose_clip(
        self, index: int, *, sample_seed: int | None = None
    ) -> tuple[GalbotEpisodeRecord, int]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        record = self.records[index]
        if sample_seed is not None:
            start = random.Random(int(sample_seed)).randrange(record.num_frames)
        elif self.mode == "train":
            start = random.randrange(record.num_frames)
        else:
            rng = np.random.RandomState(
                _stable_int_hash(self.seed, record.path, "episode_start") % (2**32 - 1)
            )
            start = int(rng.randint(record.num_frames))
        return record, int(start)

    def __getitem__(self, index: int) -> dict:
        record, start = self.choose_clip(index)
        return self.load_clip(record, start)

    def sample_with_seed(self, index: int, sample_seed: int) -> dict:
        record, start = self.choose_clip(index, sample_seed=sample_seed)
        return self.load_clip(record, start)

    def _compute_temporal_indices(
        self, start: int, num_frames: int, source_fps: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.target_fps is not None and self.target_fps > 0.0 and source_fps > 0.0:
            ratio = float(source_fps) / float(self.target_fps)
        else:
            ratio = 1.0
        offsets = np.rint(np.arange(0, self.horizon + 1, dtype=np.float64) * ratio).astype(np.int64)
        future_unclipped = int(start) + offsets
        history_unclipped = int(start) - offsets[::-1]
        future_valid = future_unclipped < num_frames
        history_valid = history_unclipped >= 0
        future_indices = np.clip(future_unclipped, 0, num_frames - 1)
        history_indices = np.clip(history_unclipped, 0, num_frames - 1)
        return future_indices, history_indices, future_valid, history_valid

    def _decode_camera(
        self, handle: h5py.File, camera_name: str, start: int
    ) -> dict[str, np.ndarray]:
        source = handle[f"cameras/{camera_name}"]
        intrinsic = np.asarray(source["intrinsic_trajectory"][start], dtype=np.float32)
        camera_to_base = np.asarray(source["camera_to_robot_base"][start], dtype=np.float32)
        extrinsic = np.linalg.inv(camera_to_base).astype(np.float32)
        if self.load_cameras:
            rgb = self.video_cache.decode(f"{camera_name}/rgb", source["rgb_mp4_bytes"], "rgb24")[start]
            depth_mm = self.video_cache.decode(
                f"{camera_name}/depth", source["depth_avi_bytes"], "gray16le"
            )[start]
            rgb_out = np.asarray(rgb, dtype=np.uint8)
            depth_out = (np.asarray(depth_mm, dtype=np.float32) * 0.001).astype(np.float32)
        else:
            rgb_out = np.zeros((1, 1, 3), dtype=np.uint8)
            depth_out = np.zeros((1, 1), dtype=np.float32)
        return {
            "initial_rgb": rgb_out,
            "initial_depth": depth_out,
            "intrinsic": intrinsic,
            "extrinsic": extrinsic,
        }

    def load_clip(self, record: GalbotEpisodeRecord, start: int) -> dict:
        self.video_cache.begin(record.path)
        future_indices, history_indices, future_valid, history_valid = self._compute_temporal_indices(
            start, record.num_frames, record.source_fps
        )
        sample_key = f"{record.task}/episode{record.episode_id:06d}:clip{start:06d}"

        with self.episode_store.hdf5(record.path) as handle:
            frames = handle["frames"]
            # Pre-baked canonical TCP poses [H+1, 2, 7] (left=0, right=1)
            left_tcp = np.asarray(
                take_h5_frames(frames["left_eef_pose_xyzw"], future_indices), dtype=np.float32
            )
            right_tcp = np.asarray(
                take_h5_frames(frames["right_eef_pose_xyzw"], future_indices), dtype=np.float32
            )
            hist_left_tcp = np.asarray(
                take_h5_frames(frames["left_eef_pose_xyzw"], history_indices), dtype=np.float32
            )
            hist_right_tcp = np.asarray(
                take_h5_frames(frames["right_eef_pose_xyzw"], history_indices), dtype=np.float32
            )

            # Normalized gripper openings [H+1, 2, 1] in [0, 1]
            left_open = np.asarray(
                take_h5_frames(frames["left_gripper_open"], future_indices), dtype=np.float32
            )[:, None]
            right_open = np.asarray(
                take_h5_frames(frames["right_gripper_open"], future_indices), dtype=np.float32
            )[:, None]
            hist_left_open = np.asarray(
                take_h5_frames(frames["left_gripper_open"], history_indices), dtype=np.float32
            )[:, None]
            hist_right_open = np.asarray(
                take_h5_frames(frames["right_gripper_open"], history_indices), dtype=np.float32
            )[:, None]

            # Pre-baked 20-point 4-bar gripper surface trajectories [H+1, 40, 3]
            left_flows = np.asarray(
                take_h5_frames(frames["left_robot_flows"], future_indices), dtype=np.float32
            )
            right_flows = np.asarray(
                take_h5_frames(frames["right_robot_flows"], future_indices), dtype=np.float32
            )
            hist_left_flows = np.asarray(
                take_h5_frames(frames["left_robot_flows"], history_indices), dtype=np.float32
            )
            hist_right_flows = np.asarray(
                take_h5_frames(frames["right_robot_flows"], history_indices), dtype=np.float32
            )

            n_per_arm = int(left_flows.shape[1])
            if n_per_arm != self.num_gripper_tokens_per_arm:
                raise ValueError(
                    f"{record.path} stores {n_per_arm} gripper points per arm, "
                    f"expected num_gripper_tokens_per_arm={self.num_gripper_tokens_per_arm}"
                )

            eef_exists = (
                np.asarray(take_h5_frames(frames["eef_exists"], future_indices), dtype=np.bool_)
                & future_valid[:, None]
            )
            hist_eef_exists = (
                np.asarray(take_h5_frames(frames["eef_exists"], history_indices), dtype=np.bool_)
                & history_valid[:, None]
            )
            robot_exists = (
                np.asarray(take_h5_frames(frames["robot_exists"], future_indices), dtype=np.bool_)
                & future_valid[:, None]
            )
            hist_robot_exists = (
                np.asarray(take_h5_frames(frames["robot_exists"], history_indices), dtype=np.bool_)
                & history_valid[:, None]
            )

            cam_group = handle["cameras"]
            camera_payloads: dict[str, dict[str, np.ndarray]] = {}
            camera_exists: dict[str, bool] = {}
            for model_name, source_name in CAMERA_LAYOUT:
                if source_name in cam_group:
                    camera_payloads[model_name] = self._decode_camera(handle, source_name, start)
                    camera_exists[model_name] = True
                else:
                    camera_exists[model_name] = False

            instruction = str(handle.attrs.get("language_instruction", record.language_instruction))
            coord_frame = str(handle.attrs.get("coordinate_frame", record.coordinate_frame))

        if "cam0" not in camera_payloads:
            raise KeyError(f"{record.path} is missing primary camera 'head_camera'")
        drop_depth = (
            self.mode == "train"
            and self.depth_drop_rate > 0.0
            and (self.depth_drop_rate >= 1.0 or random.random() < self.depth_drop_rate)
        )
        if drop_depth:
            for payload in camera_payloads.values():
                payload["initial_depth"] = np.zeros_like(payload["initial_depth"])
        ref_cam = camera_payloads["cam0"]
        for model_name, _ in CAMERA_LAYOUT:
            if model_name not in camera_payloads:
                camera_payloads[model_name] = {
                    "initial_rgb": np.zeros_like(ref_cam["initial_rgb"]),
                    "initial_depth": np.zeros_like(ref_cam["initial_depth"]),
                    "intrinsic": np.eye(3, dtype=np.float32),
                    "extrinsic": np.eye(4, dtype=np.float32),
                }

        scene_fields = empty_scene_trajectory(self.horizon + 1)
        sample: dict = {
            **scene_fields,
            "robot_flows": np.concatenate((left_flows, right_flows), axis=1),
            "robot_exists": robot_exists,
            "history_robot_flows": np.concatenate((hist_left_flows, hist_right_flows), axis=1),
            "history_robot_exists": hist_robot_exists,
            "__preserve_robot_token_order__": True,
            "eef_poses": np.stack((left_tcp, right_tcp), axis=1),
            "eef_open": np.stack((left_open, right_open), axis=1),
            "eef_exists": eef_exists,
            "history_eef_poses": np.stack((hist_left_tcp, hist_right_tcp), axis=1),
            "history_eef_open": np.stack((hist_left_open, hist_right_open), axis=1),
            "history_eef_exists": hist_eef_exists,
            "future_valid_mask": future_valid,
            "history_valid_mask": history_valid,
            "language_instruction": instruction,
            "task": instruction,
            "galbot_task": record.task,
            "robot_type": record.robot_type,
            "eef_pose_convention": EEF_POSE_CONVENTION,
            "galbot_coordinate_frame": coord_frame,
            "__key__": sample_key,
            "__domain__": "galbot",
            "episode_path": record.path,
            "clip_start": np.int64(start),
            "clip_frame_indices": future_indices,
            "history_frame_indices": history_indices,
        }
        for model_name, payload in camera_payloads.items():
            for suffix, value in payload.items():
                sample[f"{model_name}_{suffix}"] = value
            sample[f"{model_name}_exists"] = camera_exists[model_name]

        sample = apply_common_pipeline(
            sample,
            mode=self.mode,
            horizon=self.horizon,
            grid_size=self.grid_size,
            center=self.center,
        )
        return select_and_convert(sample, final_keys)


__all__ = [
    "CAMERA_LAYOUT",
    "GalbotEpisodeDataset",
    "GalbotEpisodeRecord",
    "HDF5_FORMAT",
    "discover_galbot_episodes",
]
