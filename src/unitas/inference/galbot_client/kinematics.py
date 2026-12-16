"""Fast analytical-Jacobian 7-DoF URDF FK/IK and trajectory interpolation for Galbot G1."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .config import (
    DEFAULT_URDF_ARM_LIMITS,
    LEFT_ARM_JOINT_NAMES,
    RIGHT_ARM_JOINT_NAMES,
    resolve_urdf_path,
)


def quat_xyzw_to_rotmat(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert scalar-last quaternion ``[qx, qy, qz, qw]`` to a ``(3, 3)`` rotation matrix."""
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(-1)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError(f"Expected finite 4D quaternion [qx, qy, qz, qw], got {quat_xyzw!r}")
    norm = float(np.linalg.norm(q))
    if norm < 1e-8:
        raise ValueError(f"Degenerate near-zero quaternion norm: {norm}")
    x, y, z, w = q / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    """Convert a ``(3, 3)`` rotation matrix to a unit quaternion ``[qx, qy, qz, qw]``."""
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (r[2, 1] - r[1, 2]) * s
        y = (r[0, 2] - r[2, 0]) * s
        z = (r[1, 0] - r[0, 1]) * s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + r[0, 0] - r[1, 1] - r[2, 2], 1e-12))
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + r[1, 1] - r[0, 0] - r[2, 2], 1e-12))
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1.0 + r[2, 2] - r[0, 0] - r[1, 1], 1e-12))
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / norm


def pose_xyzw_to_matrix(pose_xyzw: np.ndarray) -> np.ndarray:
    """Convert ``[x, y, z, qx, qy, qz, qw]`` to a ``(4, 4)`` float64 homogeneous transform."""
    p = np.asarray(pose_xyzw, dtype=np.float64).reshape(7)
    if not np.all(np.isfinite(p)):
        raise ValueError(f"Non-finite pose: {pose_xyzw!r}")
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = quat_xyzw_to_rotmat(p[3:7])
    mat[:3, 3] = p[0:3]
    return mat


def matrix_to_pose_xyzw(mat: np.ndarray) -> np.ndarray:
    """Convert a ``(4, 4)`` homogeneous transform to ``[x, y, z, qx, qy, qz, qw]`` float64."""
    m = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    out = np.empty(7, dtype=np.float64)
    out[0:3] = m[:3, 3]
    out[3:7] = rotmat_to_quat_xyzw(m[:3, :3])
    return out


def so3_log(rot_err: np.ndarray) -> np.ndarray:
    """Exact SO(3) logarithmic map ``rot_err -> rotvec (3,)`` with numerical stability near 0 and pi."""
    r = np.asarray(rot_err, dtype=np.float64).reshape(3, 3)
    cos_theta = float(np.clip(0.5 * (r[0, 0] + r[1, 1] + r[2, 2] - 1.0), -1.0, 1.0))
    theta = math.acos(cos_theta)
    if theta < 1e-7:
        # First-order approximation: skew(rotvec) ~= 0.5 * (R - R^T)
        return 0.5 * np.array(
            [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]],
            dtype=np.float64,
        )
    if math.pi - theta < 1e-5:
        # Near pi: extract unit axis from (R + I) / 2 via quaternion.
        q = rotmat_to_quat_xyzw(r)
        v = q[0:3]
        v_norm = float(np.linalg.norm(v))
        if v_norm < 1e-12:
            return np.zeros(3, dtype=np.float64)
        axis = v / v_norm
        if q[3] < 0.0:
            axis = -axis
        return axis * theta
    scale = theta / (2.0 * math.sin(theta))
    return scale * np.array(
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]],
        dtype=np.float64,
    )


def slerp_quat_xyzw(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation between scalar-last unit quaternions."""
    a = np.asarray(q0, dtype=np.float64).reshape(4)
    b = np.asarray(q1, dtype=np.float64).reshape(4)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    t = float(np.clip(alpha, 0.0, 1.0))
    if dot > 0.99995:
        out = (1.0 - t) * a + t * b
        return out / max(float(np.linalg.norm(out)), 1e-12)
    theta = math.acos(min(dot, 1.0))
    sin_theta = math.sin(theta)
    w0 = math.sin((1.0 - t) * theta) / sin_theta
    w1 = math.sin(t * theta) / sin_theta
    out = w0 * a + w1 * b
    return out / max(float(np.linalg.norm(out)), 1e-12)


def interpolate_pose_xyzw(pose0: np.ndarray, pose1: np.ndarray, alpha: float) -> np.ndarray:
    """SE(3) interpolation (linear translation + SLERP rotation) for ``[x,y,z,qx,qy,qz,qw]``."""
    p0 = np.asarray(pose0, dtype=np.float64).reshape(7)
    p1 = np.asarray(pose1, dtype=np.float64).reshape(7)
    t = float(np.clip(alpha, 0.0, 1.0))
    out = np.empty(7, dtype=np.float64)
    out[0:3] = (1.0 - t) * p0[0:3] + t * p1[0:3]
    out[3:7] = slerp_quat_xyzw(p0[3:7], p1[3:7], t)
    return out


def _rpy_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _origin_to_matrix(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _rpy_to_rotmat(*rpy)
    mat[:3, 3] = xyz
    return mat


def _axis_angle_to_rotmat(axis_unit: np.ndarray, angle: float) -> np.ndarray:
    ux, uy, uz = float(axis_unit[0]), float(axis_unit[1]), float(axis_unit[2])
    c = math.cos(angle)
    s = math.sin(angle)
    omc = 1.0 - c
    return np.array(
        [
            [c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s],
            [uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s],
            [uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class _URDFJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_mat: np.ndarray
    axis_unit: np.ndarray
    lower: float | None
    upper: float | None


@dataclass(frozen=True)
class ArmIKResult:
    """Single-arm 7-DoF inverse kinematics result."""

    q: np.ndarray  # float64[7]
    pos_err_m: float
    rot_err_rad: float
    max_joint_delta_rad: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class ChunkIKDiagnostics:
    """Summary diagnostics for solving IK across an entire predicted action chunk."""

    max_pos_err_m: float
    max_rot_err_rad: float
    max_step_jump_rad: float
    total_solve_ms: float
    all_converged: bool


class URDF7DoFArmKinematics:
    """Analytical FK and geometric-Jacobian DLS 7-DoF IK for one Galbot G1 arm."""

    def __init__(
        self,
        *,
        side: Literal["left", "right"],
        joints: list[_URDFJoint],
        expected_joint_names: tuple[str, ...],
        fallback_limits: tuple[tuple[float, float], ...],
        soft_limit_margin_rad: float = 0.01,
    ) -> None:
        self.side = side
        self.joint_names = expected_joint_names

        # Fold any fixed joints into each revolute joint's pre-transform and the final tip transform.
        pre_transforms: list[np.ndarray] = []
        axes: list[np.ndarray] = []
        lowers: list[float] = []
        uppers: list[float] = []
        revolute_names: list[str] = []

        accum = np.eye(4, dtype=np.float64)
        for j in joints:
            accum = accum @ j.origin_mat
            if j.joint_type in {"revolute", "continuous"}:
                revolute_names.append(j.name)
                pre_transforms.append(accum.copy())
                axes.append(j.axis_unit.copy())
                idx = len(revolute_names) - 1
                lo = fallback_limits[idx][0] if j.lower is None else float(j.lower)
                hi = fallback_limits[idx][1] if j.upper is None else float(j.upper)
                lowers.append(lo)
                uppers.append(hi)
                accum = np.eye(4, dtype=np.float64)

        if tuple(revolute_names) != expected_joint_names:
            raise ValueError(
                f"URDF {side} arm revolute joints {tuple(revolute_names)} "
                f"do not match expected {expected_joint_names}"
            )

        self._pre_tfs = pre_transforms
        self._tip_tf = accum.copy()
        self._axes = axes
        self.urdf_lower = np.asarray(lowers, dtype=np.float64)
        self.urdf_upper = np.asarray(uppers, dtype=np.float64)
        margin = float(soft_limit_margin_rad)
        self.lower = self.urdf_lower + margin
        self.upper = self.urdf_upper - margin
        if np.any(self.lower >= self.upper):
            raise ValueError(f"soft_limit_margin_rad={margin} collapses {side} arm joint limits")

    def fk_and_jacobian(
        self,
        q: np.ndarray,
        arm_base_pose: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute ``(T_base_from_mount (4,4), J_base (6,7))`` analytically."""
        q_arr = np.asarray(q, dtype=np.float64).reshape(7)
        t_cur = np.eye(4, dtype=np.float64) if arm_base_pose is None else np.asarray(arm_base_pose, dtype=np.float64).reshape(4, 4).copy()

        origins = np.empty((7, 3), dtype=np.float64)
        axes_world = np.empty((7, 3), dtype=np.float64)

        for k in range(7):
            t_cur = t_cur @ self._pre_tfs[k]
            origins[k] = t_cur[:3, 3]
            ax_w = t_cur[:3, :3] @ self._axes[k]
            axes_world[k] = ax_w
            rot_q = _axis_angle_to_rotmat(self._axes[k], float(q_arr[k]))
            t_cur[:3, :3] = t_cur[:3, :3] @ rot_q

        t_ee = t_cur @ self._tip_tf
        p_ee = t_ee[:3, 3]

        jac = np.empty((6, 7), dtype=np.float64)
        diff = p_ee[None, :] - origins  # (7, 3)
        jac[0:3, :] = np.cross(axes_world, diff).T
        jac[3:6, :] = axes_world.T
        return t_ee, jac

    def fk(self, q: np.ndarray, arm_base_pose: np.ndarray | None = None) -> np.ndarray:
        """Compute ``T_base_from_mount (4,4)``."""
        t_ee, _ = self.fk_and_jacobian(q, arm_base_pose=arm_base_pose)
        return t_ee

    def solve_ik(
        self,
        target_pose: np.ndarray,
        q_seed: np.ndarray,
        *,
        arm_base_pose: np.ndarray | None = None,
        q_posture: np.ndarray | None = None,
        max_iters: int = 30,
        pos_tol_m: float = 5e-4,
        rot_tol_rad: float = 2e-3,
        rot_weight: float = 0.5,
        damping: float = 0.03,
        nullspace_gain: float = 0.05,
        max_step_rad: float = 0.25,
    ) -> ArmIKResult:
        """Warm-started Levenberg-Marquardt DLS + nullspace 7-DoF IK with joint limits."""
        t_tgt = (
            pose_xyzw_to_matrix(target_pose)
            if np.asarray(target_pose).shape == (7,)
            else np.asarray(target_pose, dtype=np.float64).reshape(4, 4)
        )
        p_tgt = t_tgt[:3, 3]
        r_tgt = t_tgt[:3, :3]

        q0 = np.clip(np.asarray(q_seed, dtype=np.float64).reshape(7), self.lower, self.upper)
        q_ref = q0 if q_posture is None else np.clip(np.asarray(q_posture, dtype=np.float64).reshape(7), self.lower, self.upper)
        q = q0.copy()

        weights = np.array([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight], dtype=np.float64)
        eye6 = np.eye(6, dtype=np.float64)
        eye7 = np.eye(7, dtype=np.float64)
        lam = float(damping)
        min_lam = 1e-4
        max_lam = 2.0

        t_ee, jac = self.fk_and_jacobian(q, arm_base_pose=arm_base_pose)
        e_pos = p_tgt - t_ee[:3, 3]
        e_rot = so3_log(r_tgt @ t_ee[:3, :3].T)
        pos_err = float(np.linalg.norm(e_pos))
        rot_err = float(np.linalg.norm(e_rot))
        cost = float(np.dot(weights * np.concatenate([e_pos, e_rot]), weights * np.concatenate([e_pos, e_rot])))

        best_q = q.copy()
        best_cost = cost
        best_pos_err = pos_err
        best_rot_err = rot_err

        iters_used = 0
        for it in range(1, max_iters + 1):
            iters_used = it
            if pos_err <= pos_tol_m and rot_err <= rot_tol_rad:
                break

            err6 = np.concatenate([e_pos, e_rot])
            err_w = weights * err6
            jac_w = weights[:, None] * jac

            jjt = jac_w @ jac_w.T + (lam * lam) * eye6
            try:
                y = np.linalg.solve(jjt, err_w)
            except np.linalg.LinAlgError:
                lam = min(lam * 4.0, max_lam)
                continue

            dq = jac_w.T @ y

            if nullspace_gain > 0.0:
                try:
                    j_pinv = jac_w.T @ np.linalg.solve(jjt, eye6)
                    null_proj = eye7 - j_pinv @ jac_w
                    dq = dq + null_proj @ (nullspace_gain * (q_ref - q))
                except np.linalg.LinAlgError:
                    pass

            max_dq = float(np.max(np.abs(dq)))
            if max_dq > max_step_rad:
                dq = dq * (max_step_rad / max_dq)

            q_cand = np.clip(q + dq, self.lower, self.upper)
            if float(np.max(np.abs(q_cand - q))) < 1e-9:
                break

            t_cand, jac_cand = self.fk_and_jacobian(q_cand, arm_base_pose=arm_base_pose)
            ep_c = p_tgt - t_cand[:3, 3]
            er_c = so3_log(r_tgt @ t_cand[:3, :3].T)
            ew_c = weights * np.concatenate([ep_c, er_c])
            cost_cand = float(np.dot(ew_c, ew_c))

            if cost_cand < cost:
                q = q_cand
                t_ee = t_cand
                jac = jac_cand
                e_pos = ep_c
                e_rot = er_c
                pos_err = float(np.linalg.norm(e_pos))
                rot_err = float(np.linalg.norm(e_rot))
                cost = cost_cand
                lam = max(lam * 0.5, min_lam)
                if cost < best_cost:
                    best_q = q.copy()
                    best_cost = cost
                    best_pos_err = pos_err
                    best_rot_err = rot_err
            else:
                lam = min(lam * 2.5, max_lam)
                if lam >= max_lam:
                    break

        converged = best_pos_err <= pos_tol_m and best_rot_err <= rot_tol_rad
        return ArmIKResult(
            q=best_q,
            pos_err_m=best_pos_err,
            rot_err_rad=best_rot_err,
            max_joint_delta_rad=float(np.max(np.abs(best_q - q0))),
            iterations=iters_used,
            converged=converged,
        )


def _parse_urdf_chain(urdf_path: Path, root_link: str, tip_link: str) -> list[_URDFJoint]:
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    by_child: dict[str, _URDFJoint] = {}
    for j_el in root.findall("joint"):
        parent_el = j_el.find("parent")
        child_el = j_el.find("child")
        if parent_el is None or child_el is None:
            continue
        parent = parent_el.attrib["link"]
        child = child_el.attrib["link"]
        jtype = j_el.attrib.get("type", "fixed")
        origin_el = j_el.find("origin")
        if origin_el is not None:
            xyz_vals = [float(x) for x in origin_el.attrib.get("xyz", "0 0 0").split()]
            rpy_vals = [float(x) for x in origin_el.attrib.get("rpy", "0 0 0").split()]
        else:
            xyz_vals = [0.0, 0.0, 0.0]
            rpy_vals = [0.0, 0.0, 0.0]
        axis_el = j_el.find("axis")
        if axis_el is not None:
            axis_vals = np.asarray([float(x) for x in axis_el.attrib.get("xyz", "0 0 1").split()], dtype=np.float64)
        else:
            axis_vals = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        ax_norm = float(np.linalg.norm(axis_vals))
        axis_unit = axis_vals / ax_norm if ax_norm > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

        limit_el = j_el.find("limit")
        lower: float | None = None
        upper: float | None = None
        if limit_el is not None and "lower" in limit_el.attrib and "upper" in limit_el.attrib:
            lower = float(limit_el.attrib["lower"])
            upper = float(limit_el.attrib["upper"])

        by_child[child] = _URDFJoint(
            name=j_el.attrib["name"],
            joint_type=jtype,
            parent=parent,
            child=child,
            origin_mat=_origin_to_matrix(
                (xyz_vals[0], xyz_vals[1], xyz_vals[2]),
                (rpy_vals[0], rpy_vals[1], rpy_vals[2]),
            ),
            axis_unit=axis_unit,
            lower=lower,
            upper=upper,
        )

    chain: list[_URDFJoint] = []
    cur = tip_link
    visited: set[str] = set()
    while cur != root_link:
        if cur in visited or cur not in by_child:
            raise ValueError(f"URDF {urdf_path} has no kinematic path from {root_link!r} to {tip_link!r}")
        visited.add(cur)
        joint = by_child[cur]
        chain.append(joint)
        cur = joint.parent
    chain.reverse()
    return chain


class GalbotBimanualKinematics:
    """Dual-arm 7-DoF FK/IK engine backed by the robot's calibrated URDF."""

    def __init__(
        self,
        urdf_path: str | Path | None = None,
        *,
        soft_limit_margin_rad: float = 0.01,
        base_frame: str = "base_link",
        left_arm_base_frame: str = "left_arm_base_link",
        right_arm_base_frame: str = "right_arm_base_link",
        left_eef_frame: str = "left_arm_end_effector_mount_link",
        right_eef_frame: str = "right_arm_end_effector_mount_link",
    ) -> None:
        self.urdf_path = resolve_urdf_path(urdf_path)
        self.base_frame = base_frame

        left_joints = _parse_urdf_chain(self.urdf_path, left_arm_base_frame, left_eef_frame)
        right_joints = _parse_urdf_chain(self.urdf_path, right_arm_base_frame, right_eef_frame)

        self.left = URDF7DoFArmKinematics(
            side="left",
            joints=left_joints,
            expected_joint_names=LEFT_ARM_JOINT_NAMES,
            fallback_limits=DEFAULT_URDF_ARM_LIMITS[0:7],
            soft_limit_margin_rad=soft_limit_margin_rad,
        )
        self.right = URDF7DoFArmKinematics(
            side="right",
            joints=right_joints,
            expected_joint_names=RIGHT_ARM_JOINT_NAMES,
            fallback_limits=DEFAULT_URDF_ARM_LIMITS[7:14],
            soft_limit_margin_rad=soft_limit_margin_rad,
        )

        # Also parse leg/torso chains so mock/offline mode can compute arm_base_pose from leg_q.
        self._left_base_chain = _parse_urdf_chain(self.urdf_path, base_frame, left_arm_base_frame)
        self._right_base_chain = _parse_urdf_chain(self.urdf_path, base_frame, right_arm_base_frame)

    @property
    def urdf_arm_limits_14(self) -> tuple[tuple[float, float], ...]:
        lows = np.concatenate([self.left.urdf_lower, self.right.urdf_lower])
        highs = np.concatenate([self.left.urdf_upper, self.right.urdf_upper])
        return tuple((float(lo), float(hi)) for lo, hi in zip(lows, highs, strict=True))

    def arm_base_poses_from_leg(self, leg_q_5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute ``(T_base_from_left_arm_base, T_base_from_right_arm_base)`` from 5 leg joints."""
        q_map = {f"leg_joint{i}": float(leg_q_5[i - 1]) for i in range(1, 6)}

        def _eval(chain: list[_URDFJoint]) -> np.ndarray:
            t_cur = np.eye(4, dtype=np.float64)
            for j in chain:
                t_cur = t_cur @ j.origin_mat
                if j.joint_type in {"revolute", "continuous"}:
                    rot_q = _axis_angle_to_rotmat(j.axis_unit, q_map.get(j.name, 0.0))
                    t_cur[:3, :3] = t_cur[:3, :3] @ rot_q
            return t_cur

        return _eval(self._left_base_chain), _eval(self._right_base_chain)

    def solve_chunk_ik(
        self,
        actions_16d: np.ndarray,
        q_seed_14: np.ndarray,
        *,
        left_arm_base_pose: np.ndarray,
        right_arm_base_pose: np.ndarray,
        left_enabled: bool = True,
        right_enabled: bool = True,
        max_iters: int = 30,
        pos_tol_m: float = 5e-4,
        rot_tol_rad: float = 2e-3,
        rot_weight: float = 0.5,
        damping: float = 0.03,
        nullspace_gain: float = 0.05,
        max_step_rad: float = 0.25,
        max_pos_err_m: float = 0.03,
        max_rot_err_rad: float = 0.25,
        max_joint_jump_rad: float = 0.45,
        gripper_min_m: float = 0.0,
        gripper_max_m: float = 0.10,
    ) -> tuple[np.ndarray, ChunkIKDiagnostics]:
        """Solve sequential warm-started 7-DoF IK for a `[H, 16]` UNITAS Cartesian action chunk.

        Input ``actions_16d`` layout (per UNITAS ``GalbotActionConverter``):
            ``[left_x..qw (7), left_width_m (1), right_x..qw (7), right_width_m (1)]``
        Output ``joint_chunk_16d`` layout (Galbot G1 motor space):
            ``[left_q1..7 (7), left_width_m (1), right_q1..7 (7), right_width_m (1)]``
        """
        import time

        t0 = time.perf_counter()
        acts = np.asarray(actions_16d, dtype=np.float64)
        if acts.ndim != 2 or acts.shape[1] != 16 or acts.shape[0] == 0:
            raise ValueError(f"Expected UNITAS action chunk shape [H, 16], got {acts.shape}")
        if not np.all(np.isfinite(acts)):
            raise ValueError("UNITAS action chunk contains non-finite values")

        seed = np.asarray(q_seed_14, dtype=np.float64).reshape(14)
        if not np.all(np.isfinite(seed)):
            raise ValueError("IK seed contains non-finite joint positions")

        q_left = np.clip(seed[0:7], self.left.lower, self.left.upper)
        q_right = np.clip(seed[7:14], self.right.lower, self.right.upper)

        horizon = acts.shape[0]
        out = np.empty((horizon, 16), dtype=np.float64)
        worst_pos_err = 0.0
        worst_rot_err = 0.0
        worst_jump = 0.0
        all_converged = True

        for k in range(horizon):
            row = acts[k]
            if left_enabled:
                res_l = self.left.solve_ik(
                    row[0:7],
                    q_left,
                    arm_base_pose=left_arm_base_pose,
                    max_iters=max_iters,
                    pos_tol_m=pos_tol_m,
                    rot_tol_rad=rot_tol_rad,
                    rot_weight=rot_weight,
                    damping=damping,
                    nullspace_gain=nullspace_gain,
                    max_step_rad=max_step_rad,
                )
                if res_l.pos_err_m > max_pos_err_m or res_l.rot_err_rad > max_rot_err_rad:
                    raise RuntimeError(
                        f"Left arm IK residual exceeded safety limit at chunk step {k}: "
                        f"pos_err={res_l.pos_err_m * 1000:.1f}mm (max {max_pos_err_m * 1000:.1f}mm), "
                        f"rot_err={math.degrees(res_l.rot_err_rad):.2f}deg (max {math.degrees(max_rot_err_rad):.2f}deg)"
                    )
                if res_l.max_joint_delta_rad > max_joint_jump_rad:
                    raise RuntimeError(
                        f"Left arm IK joint jump {res_l.max_joint_delta_rad:.3f} rad exceeded "
                        f"branch-flip limit {max_joint_jump_rad:.3f} rad at chunk step {k}"
                    )
                q_left = res_l.q
                worst_pos_err = max(worst_pos_err, res_l.pos_err_m)
                worst_rot_err = max(worst_rot_err, res_l.rot_err_rad)
                worst_jump = max(worst_jump, res_l.max_joint_delta_rad)
                all_converged = all_converged and res_l.converged

            if right_enabled:
                res_r = self.right.solve_ik(
                    row[8:15],
                    q_right,
                    arm_base_pose=right_arm_base_pose,
                    max_iters=max_iters,
                    pos_tol_m=pos_tol_m,
                    rot_tol_rad=rot_tol_rad,
                    rot_weight=rot_weight,
                    damping=damping,
                    nullspace_gain=nullspace_gain,
                    max_step_rad=max_step_rad,
                )
                if res_r.pos_err_m > max_pos_err_m or res_r.rot_err_rad > max_rot_err_rad:
                    raise RuntimeError(
                        f"Right arm IK residual exceeded safety limit at chunk step {k}: "
                        f"pos_err={res_r.pos_err_m * 1000:.1f}mm (max {max_pos_err_m * 1000:.1f}mm), "
                        f"rot_err={math.degrees(res_r.rot_err_rad):.2f}deg (max {math.degrees(max_rot_err_rad):.2f}deg)"
                    )
                if res_r.max_joint_delta_rad > max_joint_jump_rad:
                    raise RuntimeError(
                        f"Right arm IK joint jump {res_r.max_joint_delta_rad:.3f} rad exceeded "
                        f"branch-flip limit {max_joint_jump_rad:.3f} rad at chunk step {k}"
                    )
                q_right = res_r.q
                worst_pos_err = max(worst_pos_err, res_r.pos_err_m)
                worst_rot_err = max(worst_rot_err, res_r.rot_err_rad)
                worst_jump = max(worst_jump, res_r.max_joint_delta_rad)
                all_converged = all_converged and res_r.converged

            out[k, 0:7] = q_left
            out[k, 7] = float(np.clip(row[7], gripper_min_m, gripper_max_m))
            out[k, 8:15] = q_right
            out[k, 15] = float(np.clip(row[15], gripper_min_m, gripper_max_m))

        solve_ms = (time.perf_counter() - t0) * 1000.0
        diag = ChunkIKDiagnostics(
            max_pos_err_m=worst_pos_err,
            max_rot_err_rad=worst_rot_err,
            max_step_jump_rad=worst_jump,
            total_solve_ms=solve_ms,
            all_converged=all_converged,
        )
        return out, diag


def upsample_joint_chunk(
    start_state_16d: np.ndarray,
    chunk_16d: np.ndarray,
    *,
    model_fps: float,
    control_fps: float,
) -> np.ndarray:
    """Upsample a `[H, 16]` model-rate joint+gripper chunk (at `t_obs + 1/model_fps .. H/model_fps`)
    to `control_fps` ticks starting at `t_obs + 1/control_fps`.
    """
    start = np.asarray(start_state_16d, dtype=np.float64).reshape(16)
    chunk = np.asarray(chunk_16d, dtype=np.float64)
    if chunk.ndim != 2 or chunk.shape[1] != 16 or chunk.shape[0] == 0:
        raise ValueError(f"Expected chunk shape [H, 16], got {chunk.shape}")
    horizon = chunk.shape[0]
    total_s = horizon / float(model_fps)
    n_ticks = max(1, int(round(total_s * float(control_fps))))
    if n_ticks == horizon and abs(control_fps - model_fps) < 1e-6:
        return chunk.copy()

    t_in = np.arange(0, horizon + 1, dtype=np.float64) / float(model_fps)
    t_out = np.arange(1, n_ticks + 1, dtype=np.float64) / float(control_fps)
    t_out = np.clip(t_out, 0.0, t_in[-1])
    pts = np.vstack([start[None, :], chunk])
    out = np.empty((n_ticks, 16), dtype=np.float64)
    for col in range(16):
        out[:, col] = np.interp(t_out, t_in, pts[:, col])
    return out


def upsample_eef_chunk(
    start_eef_16d: np.ndarray,
    eef_chunk_16d: np.ndarray,
    *,
    model_fps: float,
    control_fps: float,
) -> np.ndarray:
    """Upsample `[H, 16]` Cartesian mount poses + gripper widths via linear pos + SLERP rot."""
    start = np.asarray(start_eef_16d, dtype=np.float64).reshape(16)
    chunk = np.asarray(eef_chunk_16d, dtype=np.float64)
    horizon = chunk.shape[0]
    total_s = horizon / float(model_fps)
    n_ticks = max(1, int(round(total_s * float(control_fps))))
    if n_ticks == horizon and abs(control_fps - model_fps) < 1e-6:
        return chunk.copy()

    pts = np.vstack([start[None, :], chunk])
    out = np.empty((n_ticks, 16), dtype=np.float64)
    for tick in range(n_ticks):
        u = min((tick + 1) * float(model_fps) / float(control_fps), float(horizon))
        idx0 = min(int(math.floor(u)), horizon - 1)
        idx1 = idx0 + 1
        alpha = u - idx0
        out[tick, 0:7] = interpolate_pose_xyzw(pts[idx0, 0:7], pts[idx1, 0:7], alpha)
        out[tick, 7] = (1.0 - alpha) * pts[idx0, 7] + alpha * pts[idx1, 7]
        out[tick, 8:15] = interpolate_pose_xyzw(pts[idx0, 8:15], pts[idx1, 8:15], alpha)
        out[tick, 15] = (1.0 - alpha) * pts[idx0, 15] + alpha * pts[idx1, 15]
    return out
