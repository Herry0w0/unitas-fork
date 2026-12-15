"""Online observation builder and action converter for real-robot Galbot G1."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from unitas.inference.preprocessing import padded_history, resize_rgb_depth_intrinsic
from unitas.inference.robots.frames import EEF_POSE_CONVENTION
from unitas.inference.robots.galbot import (
    DEFAULT_BASE_LINK_FROM_MODEL,
    GALBOT_CAMERA_LAYOUT,
    GALBOT_COORDINATE_FRAME,
    GALBOT_MAX_GRIPPER_WIDTH_M,
    GALBOT_ROBOT_TYPE,
    as_mount_pose_matrix,
    canonical_tcp_model_to_mount_pose_base,
    galbot_base_link_from_model,
    gripper_open_to_width_m,
    gripper_width_m_to_open,
    load_galbot_gripper_surface_points,
    mount_pose_base_to_canonical_tcp_model,
    sample_arm_gripper_points_model,
)
from unitas.inference.robots.transforms import as_homogeneous
from unitas.models.config import as_bool as _as_bool


def _resolve_base_link_from_model(observation: dict[str, Any]) -> np.ndarray:
    if "base_link_from_model" in observation and observation["base_link_from_model"] is not None:
        return as_homogeneous(observation["base_link_from_model"]).astype(np.float32)
    if "model_from_base_link" in observation and observation["model_from_base_link"] is not None:
        return np.linalg.inv(as_homogeneous(observation["model_from_base_link"])).astype(np.float32)
    if (
        "left_arm_base_pos_base_link" in observation
        and "right_arm_base_pos_base_link" in observation
    ):
        return galbot_base_link_from_model(
            observation["left_arm_base_pos_base_link"],
            observation["right_arm_base_pos_base_link"],
        )
    return DEFAULT_BASE_LINK_FROM_MODEL.copy()


def _resolve_gripper_width_m(observation: dict[str, Any], side: str) -> float:
    width_key = f"{side}_gripper_width_m"
    open_key = f"{side}_gripper_open"
    if width_key in observation and observation[width_key] is not None:
        return float(np.clip(float(observation[width_key]), 0.0, GALBOT_MAX_GRIPPER_WIDTH_M))
    if open_key in observation and observation[open_key] is not None:
        return gripper_open_to_width_m(float(observation[open_key]))
    return GALBOT_MAX_GRIPPER_WIDTH_M


def _resolve_depth_meters(camera: dict[str, Any], height: int, width: int, *, drop_depth: bool) -> np.ndarray:
    if drop_depth or "depth" not in camera or camera["depth"] is None:
        return np.zeros((height, width), dtype=np.float32)
    raw = np.asarray(camera["depth"])
    if raw.ndim != 2:
        raise ValueError(f"camera depth must be [H,W], got {raw.shape}")
    if raw.dtype == np.uint16:
        return (raw.astype(np.float32) * 0.001).astype(np.float32)
    depth = raw.astype(np.float32)
    if depth.size and float(np.nanmax(depth)) > 100.0:
        depth = depth * 0.001
    return depth


def _resolve_camera_extrinsic_model(
    camera: dict[str, Any],
    *,
    base_link_from_model: np.ndarray,
    model_from_base_link: np.ndarray,
) -> np.ndarray:
    """Resolve `extrinsic` (`model_to_camera` 4x4) from client camera payload."""
    if "extrinsic" in camera and camera["extrinsic"] is not None:
        return as_homogeneous(camera["extrinsic"]).astype(np.float32)
    if "extrinsic_cv" in camera and camera["extrinsic_cv"] is not None:
        return as_homogeneous(camera["extrinsic_cv"]).astype(np.float32)
    if "extrinsic_base_link" in camera and camera["extrinsic_base_link"] is not None:
        return (
            as_homogeneous(camera["extrinsic_base_link"])
            @ as_homogeneous(base_link_from_model)
        ).astype(np.float32)
    if "camera_to_model" in camera and camera["camera_to_model"] is not None:
        return np.linalg.inv(as_homogeneous(camera["camera_to_model"])).astype(np.float32)
    if "camera_to_base_link" in camera and camera["camera_to_base_link"] is not None:
        cam_to_model = as_homogeneous(model_from_base_link) @ as_homogeneous(
            camera["camera_to_base_link"]
        )
        return np.linalg.inv(cam_to_model).astype(np.float32)
    if "camera_to_robot_base" in camera and camera["camera_to_robot_base"] is not None:
        # Matches `galbot_episode_v1` HDF5 where `camera_to_robot_base` is stored in model frame.
        return np.linalg.inv(as_homogeneous(camera["camera_to_robot_base"])).astype(np.float32)
    raise KeyError(
        "camera payload requires one of: 'camera_to_base_link', 'camera_to_model', "
        "'camera_to_robot_base', 'extrinsic', 'extrinsic_cv', or 'extrinsic_base_link'"
    )


@dataclass(frozen=True)
class GalbotHistoryFrame:
    """One measured robot state snapshot in the bimanual_midpoint model frame."""

    robot_points_model: np.ndarray   # [40, 3] float32
    robot_exists: np.ndarray         # [40] bool
    tcp_poses_model: np.ndarray      # [2, 7] float32 (xyzw)
    gripper_open: np.ndarray         # [2, 1] float32 ([0, 1])
    eef_exists: np.ndarray           # [2] bool
    base_link_from_model: np.ndarray # [4, 4] float32


class GalbotOnlineBatchBuilder:
    """Build UNITAS inference batches from live or replayed Galbot G1 observations.

    Defaults to official depth-free inference (``drop_depth=True``), where RGB plus
    camera intrinsics/extrinsics drive Frustum-routed 3D positional embeddings while
    still supporting optional metric depth when ``drop_depth=False``.
    """

    def __init__(
        self,
        *,
        num_gripper_tokens_per_arm: int = 20,
        prediction_horizon: int = 20,
        history_horizon: int = 20,
        flow_fps: float = 15.0,
        image_size: int = 224,
        drop_depth: bool = True,
        surface_points_path: str | Path | None = None,
        seed: int = 160484,
    ) -> None:
        self.num_gripper_tokens_per_arm = int(num_gripper_tokens_per_arm)
        self.num_gripper_tokens = 2 * self.num_gripper_tokens_per_arm
        self.prediction_horizon = int(prediction_horizon)
        self.history_horizon = int(history_horizon)
        if self.history_horizon != self.prediction_horizon:
            raise ValueError("Galbot online history and prediction horizons must match")
        self.flow_fps = float(flow_fps)
        self.image_size = int(image_size)
        self.drop_depth = bool(drop_depth)
        self.seed = int(seed)
        self.surface_points = load_galbot_gripper_surface_points(surface_points_path)
        for side in ("left", "right"):
            count = int(self.surface_points["arms"][side]["count"])
            if count != self.num_gripper_tokens_per_arm:
                raise ValueError(
                    f"Galbot {side} gripper template has {count} points, "
                    f"expected {self.num_gripper_tokens_per_arm}"
                )
        self.history: deque[GalbotHistoryFrame] = deque(maxlen=self.history_horizon + 1)

    def reset(self) -> None:
        self.history.clear()

    def capture(self, observation: dict[str, Any]) -> GalbotHistoryFrame:
        base_link_from_model = _resolve_base_link_from_model(observation)
        model_from_base_link = np.linalg.inv(as_homogeneous(base_link_from_model)).astype(np.float32)

        n_per = self.num_gripper_tokens_per_arm
        robot_pts = np.zeros((2 * n_per, 3), dtype=np.float32)
        robot_exists = np.zeros((2 * n_per,), dtype=np.bool_)
        tcp_poses = np.broadcast_to(
            np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (2, 7)
        ).copy()
        gripper_open = np.zeros((2, 1), dtype=np.float32)
        eef_exists = np.zeros((2,), dtype=np.bool_)

        for side_idx, side in enumerate(("left", "right")):
            mount_raw = observation.get(f"{side}_mount_pose_base_link")
            explicit_exists = observation.get(f"{side}_arm_exists")
            arm_valid = (
                bool(explicit_exists)
                if explicit_exists is not None
                else (mount_raw is not None)
            )
            if mount_raw is None:
                if arm_valid:
                    raise KeyError(
                        f"observation is missing '{side}_mount_pose_base_link' while {side}_arm_exists=True"
                    )
                continue
            mount_mat = as_mount_pose_matrix(mount_raw)
            width_m = _resolve_gripper_width_m(observation, side)
            tcp_poses[side_idx] = mount_pose_base_to_canonical_tcp_model(
                mount_mat, model_from_base_link
            )
            gripper_open[side_idx, 0] = gripper_width_m_to_open(width_m)
            pts = sample_arm_gripper_points_model(
                side=side,
                mount_pose_base=mount_mat,
                gripper_width_m=width_m,
                model_from_base_link=model_from_base_link,
                surface_points=self.surface_points,
            )
            sl = slice(side_idx * n_per, (side_idx + 1) * n_per)
            robot_pts[sl] = pts
            if arm_valid:
                eef_exists[side_idx] = True
                robot_exists[sl] = True

        if not eef_exists.any():
            raise ValueError(
                "At least one arm pose ('left_mount_pose_base_link' or 'right_mount_pose_base_link') "
                "must be provided and active."
            )
        return GalbotHistoryFrame(
            robot_points_model=robot_pts,
            robot_exists=robot_exists,
            tcp_poses_model=tcp_poses,
            gripper_open=gripper_open,
            eef_exists=eef_exists,
            base_link_from_model=base_link_from_model,
        )

    def update_history(self, observation: dict[str, Any]) -> GalbotHistoryFrame:
        frame = self.capture(observation)
        self.history.append(frame)
        return frame

    def _camera_arrays(
        self,
        camera: dict[str, Any],
        *,
        base_link_from_model: np.ndarray,
        model_from_base_link: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rgb = np.asarray(camera["rgb"], dtype=np.uint8).copy()
        if rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError(f"camera rgb must be [H,W,3], got {rgb.shape}")
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        depth = _resolve_depth_meters(camera, h, w, drop_depth=self.drop_depth)
        intrinsic_raw = camera.get("intrinsic", camera.get("intrinsic_cv"))
        if intrinsic_raw is None:
            raise KeyError("camera payload requires 'intrinsic' (or 'intrinsic_cv')")
        intrinsic = np.asarray(intrinsic_raw, dtype=np.float32).reshape(3, 3).copy()
        extrinsic = _resolve_camera_extrinsic_model(
            camera,
            base_link_from_model=base_link_from_model,
            model_from_base_link=model_from_base_link,
        )
        rgb_t, depth_t, intrinsic_t = resize_rgb_depth_intrinsic(
            torch.from_numpy(rgb),
            torch.from_numpy(depth),
            torch.from_numpy(intrinsic),
            self.image_size,
        )
        return (rgb_t.numpy(), depth_t.numpy(), intrinsic_t.numpy(), extrinsic)

    def build_batch(self, observation: dict[str, Any], instruction: str) -> dict[str, Any]:
        current = self.capture(observation)
        if not self.history:
            self.history.append(current)
        frames, history_valid = padded_history(self.history, current, self.history_horizon)

        base_link_from_model = current.base_link_from_model
        model_from_base_link = np.linalg.inv(as_homogeneous(base_link_from_model)).astype(np.float32)

        raw_cameras = observation.get("cameras")
        if not isinstance(raw_cameras, dict) or "head_camera" not in raw_cameras:
            raise KeyError("observation['cameras'] must contain at least 'head_camera'")

        history_robot = np.stack([f.robot_points_model for f in frames], axis=0)
        history_robot_exists = (
            np.stack([f.robot_exists for f in frames], axis=0) & history_valid[:, None]
        )
        history_tcp = np.stack([f.tcp_poses_model for f in frames], axis=0)
        history_open = np.stack([f.gripper_open for f in frames], axis=0)
        history_eef_exists = (
            np.stack([f.eef_exists for f in frames], axis=0) & history_valid[:, None]
        )

        batch: dict[str, Any] = {
            "__key__": ["galbot-online"],
            "__domain__": ["galbot"],
            "language_instruction": [str(instruction)],
            "robot_type": [GALBOT_ROBOT_TYPE],
            "eef_pose_convention": [EEF_POSE_CONVENTION],
            "galbot_coordinate_frame": [GALBOT_COORDINATE_FRAME],
            "history_robot_flows": torch.from_numpy(history_robot[None].astype(np.float32)),
            "history_robot_exists": torch.from_numpy(history_robot_exists[None]),
            "history_eef_poses": torch.from_numpy(history_tcp[None].astype(np.float32)),
            "history_eef_open": torch.from_numpy(history_open[None].astype(np.float32)),
            "history_eef_exists": torch.from_numpy(history_eef_exists[None]),
            "history_valid_mask": torch.from_numpy(history_valid[None]),
            "gripper_flow_fps": torch.tensor([self.flow_fps], dtype=torch.float32),
            "eef_flow_fps": torch.tensor([self.flow_fps], dtype=torch.float32),
            "scene_flow_fps": torch.tensor([self.flow_fps], dtype=torch.float32),
            "gripper_flow_horizon": torch.tensor([self.prediction_horizon], dtype=torch.long),
            "eef_flow_horizon": torch.tensor([self.prediction_horizon], dtype=torch.long),
            "scene_flow_horizon": torch.tensor([self.prediction_horizon], dtype=torch.long),
            "__base_link_from_model__": torch.from_numpy(base_link_from_model[None]),
        }

        for model_name, source_name in GALBOT_CAMERA_LAYOUT:
            cam_payload = raw_cameras.get(source_name)
            if cam_payload is not None:
                rgb, depth, intrinsic, extrinsic = self._camera_arrays(
                    cam_payload,
                    base_link_from_model=base_link_from_model,
                    model_from_base_link=model_from_base_link,
                )
                exists = True
            else:
                rgb = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
                depth = np.zeros((self.image_size, self.image_size), dtype=np.float32)
                intrinsic = np.eye(3, dtype=np.float32)
                extrinsic = np.eye(4, dtype=np.float32)
                exists = False
            batch[f"{model_name}_initial_rgb"] = torch.from_numpy(rgb[None])
            batch[f"{model_name}_initial_depth"] = torch.from_numpy(depth[None])
            batch[f"{model_name}_intrinsic"] = torch.from_numpy(intrinsic[None])
            batch[f"{model_name}_extrinsic"] = torch.from_numpy(extrinsic[None])
            batch[f"{model_name}_exists"] = torch.tensor([exists], dtype=torch.bool)
        return batch


class GalbotActionConverter:
    """Pass-through converter from canonical model TCP predictions to `base_link` mount poses.

    Outputs `[chunk_size, 16]` float32 per call:
    `[left_x, left_y, left_z, left_qx, left_qy, left_qz, left_qw, left_width_m,
      right_x, right_y, right_z, right_qx, right_qy, right_qz, right_qw, right_width_m]`
    where poses are `*_arm_end_effector_mount_link` in `base_link` and gripper widths are
    physical widths in meters `[0.0, 0.1]`. No server-side step clamping or arm locking is applied.
    """

    def trajectory_to_actions(
        self,
        pred_eef_poses: np.ndarray,
        pred_eef_open: np.ndarray,
        *,
        base_link_from_model: np.ndarray,
        chunk_size: int | None = None,
    ) -> np.ndarray:
        poses = np.asarray(pred_eef_poses, dtype=np.float32)
        opens = np.asarray(pred_eef_open, dtype=np.float32)
        if opens.ndim == 2:
            opens = opens[..., None]
        if poses.ndim != 3 or poses.shape[1:] != (2, 7) or opens.shape != (len(poses), 2, 1):
            raise ValueError(
                f"invalid predicted EEF shapes: poses={poses.shape}, open={opens.shape}"
            )
        horizon = min(len(poses), int(chunk_size)) if chunk_size is not None else len(poses)
        b_from_m = as_homogeneous(base_link_from_model)
        actions = np.empty((horizon, 16), dtype=np.float32)
        for step in range(horizon):
            left_mount = canonical_tcp_model_to_mount_pose_base(poses[step, 0], b_from_m)
            right_mount = canonical_tcp_model_to_mount_pose_base(poses[step, 1], b_from_m)
            left_width_m = gripper_open_to_width_m(float(opens[step, 0, 0]))
            right_width_m = gripper_open_to_width_m(float(opens[step, 1, 0]))
            actions[step, 0:7] = left_mount
            actions[step, 7] = left_width_m
            actions[step, 8:15] = right_mount
            actions[step, 15] = right_width_m
        return actions


def validate_galbot_checkpoint_args(args: Any) -> None:
    if not _as_bool(getattr(args, "disable_center_shift", False)):
        raise ValueError("Galbot requires disable_center_shift=true")
    tokens = int(getattr(args, "action_flow_num_gripper_tokens", 0))
    if tokens != 20:
        raise ValueError(f"Galbot requires 20 gripper surface points per arm, got {tokens}")


__all__ = [
    "GalbotActionConverter",
    "GalbotHistoryFrame",
    "GalbotOnlineBatchBuilder",
    "validate_galbot_checkpoint_args",
]
