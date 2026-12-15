"""Galbot G1 (galbot_one_golf) kinematics, gripper surface points, and frame helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from unitas.inference.robots.assets import asset_root
from unitas.inference.robots.transforms import (
    as_homogeneous,
    matrix_to_pose_xyzw,
    pose_xyzw_to_matrix,
)

GALBOT_ROBOT_TYPE = "galbot_one_golf"
GALBOT_COORDINATE_FRAME = "bimanual_midpoint"
GALBOT_CAMERA_LAYOUT = (
    ("cam0", "head_camera"),
    ("cam1", "left_camera"),
    ("cam2", "right_camera"),
)

# Physical gripper width and URDF 4-bar linkage parameters (from galbot_one_golf.urdf).
GALBOT_MAX_GRIPPER_WIDTH_M = 0.1
GALBOT_URDF_JOINT_LOWER_RAD = 0.0
GALBOT_URDF_JOINT_UPPER_RAD = 1.703
_GRIPPER_GAP_OFFSET_M = 0.0396
_GRIPPER_GAP_AMPLITUDE_M = 0.090
_GRIPPER_KNUCKLE_ANGLE_RAD = 1.2465

# Exact rigid transform from `*_arm_end_effector_mount_link` to canonical UNITAS TCP
# (`+Z` forward along mount `+X`, `+X` finger opening along mount `+Y`, `+Y` camera side along mount `+Z`).
GALBOT_MOUNT_FROM_TCP = np.asarray(
    [
        [0.0, 0.0, 1.0, 0.14646],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)
GALBOT_TCP_FROM_MOUNT = np.linalg.inv(GALBOT_MOUNT_FROM_TCP).astype(np.float32)

# Nominal `base_link_from_model` (bimanual shoulder midpoint) for stationary-torso Galbot G1.
DEFAULT_BASE_LINK_FROM_MODEL = np.asarray(
    [
        [1.0, -8.5e-05, 0.0, 0.117994],
        [8.5e-05, 1.0, 0.0, 0.001113],
        [0.0, 0.0, 1.0, 1.293393],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


def _rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.asarray([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.asarray([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.asarray([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _tf(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _rpy_to_matrix(*rpy)
    mat[:3, 3] = xyz
    return mat


def _rot_axis(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    c, s = math.cos(angle), math.sin(angle)
    ux, uy, uz = ax
    skew = np.asarray(
        [[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = c * np.eye(3) + s * skew + (1.0 - c) * np.outer(ax, ax)
    return mat


# Precompute static URDF frames relative to `*_arm_end_effector_mount_link`.
_MOUNT_TO_GRIPPER_BASE = _tf((0.0, 0.0, 0.0), (math.pi / 2.0, 0.0, 0.0)) @ _tf(
    (0.0065, 0.0, 0.0), (0.0, 0.0, 0.0)
)
_BASE_TO_R_KNUCKLE = _tf((0.0745, 0.0, 0.0385), (math.pi / 2.0, -_GRIPPER_KNUCKLE_ANGLE_RAD, 0.0))
_BASE_TO_R_INNER = _tf((0.079, 0.0, 0.026), (math.pi / 2.0, -_GRIPPER_KNUCKLE_ANGLE_RAD, 0.0))
_R_INNER_TO_R_FINGER = _tf((0.045, 0.0, 0.0), (0.0, 0.0, -_GRIPPER_KNUCKLE_ANGLE_RAD))
_BASE_TO_L_KNUCKLE = _tf((0.0745, 0.0, -0.0385), (math.pi / 2.0, _GRIPPER_KNUCKLE_ANGLE_RAD, 0.0))
_BASE_TO_L_INNER = _tf((0.079, 0.0, -0.026), (math.pi / 2.0, _GRIPPER_KNUCKLE_ANGLE_RAD, 0.0))
_L_INNER_TO_L_FINGER = _tf((0.045, 0.0, 0.0), (0.0, 0.0, _GRIPPER_KNUCKLE_ANGLE_RAD))


def resolve_galbot_gripper_surface_points_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path).expanduser()
    return asset_root() / "galbot_one_golf" / "gripper_surface_points_20.json"


def load_galbot_gripper_surface_points(path: str | Path | None = None) -> dict[str, Any]:
    resolved = resolve_galbot_gripper_surface_points_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Galbot gripper surface points file not found: {resolved}"
        )
    with resolved.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    return payload


def gripper_width_m_to_open(width_m: float) -> float:
    """Convert physical gripper width in meters [0, 0.1] to normalized opening [0, 1]."""
    return float(np.clip(float(width_m) / GALBOT_MAX_GRIPPER_WIDTH_M, 0.0, 1.0))


def gripper_open_to_width_m(opening: float) -> float:
    """Convert normalized model opening [0, 1] to physical gripper width in meters [0, 0.1]."""
    return float(np.clip(float(opening), 0.0, 1.0) * GALBOT_MAX_GRIPPER_WIDTH_M)


def gripper_width_m_to_joint_rad(width_m: float) -> float:
    """Exact analytical 4-bar inner-gap inverse: width_m -> URDF gripper joint angle (rad)."""
    s = float(np.clip((float(width_m) - _GRIPPER_GAP_OFFSET_M) / _GRIPPER_GAP_AMPLITUDE_M, -1.0, 1.0))
    q = _GRIPPER_KNUCKLE_ANGLE_RAD - math.asin(s)
    return float(np.clip(q, GALBOT_URDF_JOINT_LOWER_RAD, GALBOT_URDF_JOINT_UPPER_RAD))


def gripper_link_transforms_from_mount(side: str, q_rad: float) -> dict[str, np.ndarray]:
    """Closed-form URDF 4-bar gripper link transforms expressed in `*_arm_end_effector_mount_link`."""
    if side not in {"left", "right"}:
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    q = float(q_rad)
    t_base = _MOUNT_TO_GRIPPER_BASE
    t_r_knuckle = t_base @ _BASE_TO_R_KNUCKLE @ _rot_axis((0.0, 0.0, -1.0), q)
    t_r_inner = t_base @ _BASE_TO_R_INNER @ _rot_axis((0.0, 0.0, 1.0), -q)
    t_r_finger = t_r_inner @ _R_INNER_TO_R_FINGER @ _rot_axis((0.0, 0.0, 1.0), q)
    t_l_knuckle = t_base @ _BASE_TO_L_KNUCKLE @ _rot_axis((0.0, 0.0, 1.0), q)
    t_l_inner = t_base @ _BASE_TO_L_INNER @ _rot_axis((0.0, 0.0, 1.0), q)
    t_l_finger = t_l_inner @ _L_INNER_TO_L_FINGER @ _rot_axis((0.0, 0.0, 1.0), -q)
    return {
        f"{side}_gripper_base_link": t_base,
        f"{side}_gripper_r_knuckle_link": t_r_knuckle,
        f"{side}_gripper_r_inner_knuckle_link": t_r_inner,
        f"{side}_gripper_r_finger_link": t_r_finger,
        f"{side}_gripper_l_knuckle_link": t_l_knuckle,
        f"{side}_gripper_l_inner_knuckle_link": t_l_inner,
        f"{side}_gripper_l_finger_link": t_l_finger,
    }


def galbot_base_link_from_model(
    left_arm_base_pos: np.ndarray, right_arm_base_pos: np.ndarray
) -> np.ndarray:
    """Build `base_link_from_model` (bimanual_midpoint) from shoulder positions in `base_link`."""
    left = np.asarray(left_arm_base_pos, dtype=np.float64).reshape(3)
    right = np.asarray(right_arm_base_pos, dtype=np.float64).reshape(3)
    origin = 0.5 * (left + right)
    z_axis = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    y_vec = left - right
    y_vec = y_vec - float(np.dot(y_vec, z_axis)) * z_axis
    y_norm = float(np.linalg.norm(y_vec))
    if y_norm <= 1e-8:
        raise ValueError("left and right arm base positions are too close to define bimanual_midpoint")
    y_axis = y_vec / y_norm
    x_axis = np.cross(y_axis, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    mat = np.eye(4, dtype=np.float32)
    mat[:3, 0] = x_axis.astype(np.float32)
    mat[:3, 1] = y_axis.astype(np.float32)
    mat[:3, 2] = z_axis.astype(np.float32)
    mat[:3, 3] = origin.astype(np.float32)
    return mat


def as_mount_pose_matrix(pose: Any) -> np.ndarray:
    """Accept either a `[4,4]` transform or `[7]` xyzw pose in `base_link`."""
    arr = np.asarray(pose, dtype=np.float64)
    if arr.shape == (4, 4):
        return as_homogeneous(arr)
    if arr.shape == (7,):
        return pose_xyzw_to_matrix(arr)
    raise ValueError(f"mount pose must have shape [4,4] or [7] (xyzw), got {arr.shape}")


def mount_pose_base_to_canonical_tcp_model(
    mount_pose_base: Any, model_from_base_link: np.ndarray
) -> np.ndarray:
    """Convert `base_link` mount_link pose -> canonical `[7]` xyzw TCP pose in model frame."""
    mount_mat = as_mount_pose_matrix(mount_pose_base)
    tcp_model = as_homogeneous(model_from_base_link) @ mount_mat @ GALBOT_MOUNT_FROM_TCP.astype(np.float64)
    return matrix_to_pose_xyzw(tcp_model)


def canonical_tcp_model_to_mount_pose_base(
    tcp_pose_model_xyzw: Any, base_link_from_model: np.ndarray
) -> np.ndarray:
    """Convert canonical `[7]` xyzw TCP pose in model frame -> `base_link` mount_link `[7]` xyzw."""
    tcp_model = pose_xyzw_to_matrix(tcp_pose_model_xyzw)
    mount_base = as_homogeneous(base_link_from_model) @ tcp_model @ GALBOT_TCP_FROM_MOUNT.astype(np.float64)
    return matrix_to_pose_xyzw(mount_base)


def sample_arm_gripper_points_model(
    *,
    side: str,
    mount_pose_base: Any,
    gripper_width_m: float,
    model_from_base_link: np.ndarray,
    surface_points: dict[str, Any],
) -> np.ndarray:
    """Compute the 20 gripper surface points for one arm in `bimanual_midpoint` model frame."""
    mount_mat = as_mount_pose_matrix(mount_pose_base)
    m_from_b = as_homogeneous(model_from_base_link)
    q_rad = gripper_width_m_to_joint_rad(gripper_width_m)
    link_tfs = gripper_link_transforms_from_mount(side, q_rad)
    parts = []
    for entry in surface_points["arms"][side]["links"]:
        link_name = entry["link_name"]
        local_pts = np.asarray(entry["points"], dtype=np.float64)
        t_model_from_link = m_from_b @ mount_mat @ link_tfs[link_name]
        parts.append(local_pts @ t_model_from_link[:3, :3].T + t_model_from_link[:3, 3])
    return np.concatenate(parts, axis=0).astype(np.float32)


__all__ = [
    "DEFAULT_BASE_LINK_FROM_MODEL",
    "GALBOT_CAMERA_LAYOUT",
    "GALBOT_COORDINATE_FRAME",
    "GALBOT_MAX_GRIPPER_WIDTH_M",
    "GALBOT_MOUNT_FROM_TCP",
    "GALBOT_ROBOT_TYPE",
    "GALBOT_TCP_FROM_MOUNT",
    "as_mount_pose_matrix",
    "canonical_tcp_model_to_mount_pose_base",
    "galbot_base_link_from_model",
    "gripper_link_transforms_from_mount",
    "gripper_open_to_width_m",
    "gripper_width_m_to_joint_rad",
    "gripper_width_m_to_open",
    "load_galbot_gripper_surface_points",
    "mount_pose_base_to_canonical_tcp_model",
    "resolve_galbot_gripper_surface_points_path",
    "sample_arm_gripper_points_model",
]
