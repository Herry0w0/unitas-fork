"""Galbot G1 hardware interface (GalbotSDK + Mock adapter) for UNITAS inference."""

from __future__ import annotations

import importlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .config import (
    ARM_JOINT_NAMES_14,
    HEAD_JOINT_NAMES,
    LEFT_ARM_JOINT_NAMES,
    LEG_JOINT_NAMES,
    RIGHT_ARM_JOINT_NAMES,
    UNITAS_CAMERA_NAMES,
    GalbotClientConfig,
    resolve_optional_ft_calibration_path,
)
from .controller import CapturedObservation
from .kinematics import (
    GalbotBimanualKinematics,
    matrix_to_pose_xyzw,
    pose_xyzw_to_matrix,
    quat_xyzw_to_rotmat,
)
from .protocol import resize_rgb_and_intrinsic
from .safety import CausalWristForceFilter, GripperCommandPlan

logger = logging.getLogger(__name__)

_DEFAULT_OPTICAL_FRAMES: dict[str, str] = {
    "head_left": "head_left_camera_color_optical_frame",
    "head_right": "head_right_camera_color_optical_frame",
    "left_camera": "left_arm_camera_color_optical_frame",
    "right_camera": "right_arm_camera_color_optical_frame",
}


def _load_galbot_sdk() -> Any:
    try:
        return importlib.import_module("galbot_sdk.g1")
    except ImportError as exc:
        raise ImportError(
            "Failed to import 'galbot_sdk.g1'. Ensure GALBOT_SDK_LIB (e.g. /data/galbot/lib) "
            "is in LD_LIBRARY_PATH and PYTHONPATH."
        ) from exc


def _is_control_success(status: Any, control_status_cls: Any) -> bool:
    success_enum = getattr(control_status_cls, "SUCCESS", None)
    if success_enum is not None and status == success_enum:
        return True
    return str(status).startswith("ControlStatus.SUCCESS")


def decode_galbot_rgb(frame_dict: dict[str, Any] | None) -> np.ndarray:
    """Decode a GalbotSDK compressed RGB camera dict into contiguous HWC uint8 RGB."""
    if not isinstance(frame_dict, dict) or not frame_dict.get("data"):
        raise ValueError("Empty or malformed GalbotSDK camera frame dictionary")
    fmt = str(frame_dict.get("format", "")).lower()
    if fmt == "16uc1" or "depth" in fmt:
        raise ValueError(f"Expected RGB camera frame, got depth format {frame_dict.get('format')!r}")
    raw = np.frombuffer(frame_dict["data"], dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cv2.imdecode failed for camera frame (format={frame_dict.get('format')!r})")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def decode_galbot_depth_mm(depth_dict: dict[str, Any] | None) -> np.ndarray:
    """Decode a GalbotSDK 16UC1 depth message into a uint16 millimeter [H, W] array."""
    if not isinstance(depth_dict, dict) or not depth_dict.get("data"):
        raise ValueError("Empty or malformed GalbotSDK depth frame dictionary")
    h = int(depth_dict.get("height", 0))
    w = int(depth_dict.get("width", 0))
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid depth image dimensions: {h}x{w}")
    arr = np.frombuffer(depth_dict["data"], dtype=np.uint16).reshape(h, w).copy()
    scale = float(depth_dict.get("depth_scale", 1000.0))
    if scale > 0.0 and abs(scale - 1000.0) > 1e-3:
        # Normalize to millimeters uint16 for consistent server decoding (mm * 0.001 -> m).
        arr = np.clip(np.rint(arr.astype(np.float32) * (1000.0 / scale)), 0, 65535).astype(np.uint16)
    return arr


def parse_transform_pose_xyzw(tf_result: Any) -> np.ndarray | None:
    """Extract normalized ``[x, y, z, qx, qy, qz, qw]`` float64 from ``robot.get_transform()``."""
    if not isinstance(tf_result, (tuple, list)) or not tf_result:
        return None
    pose_vec = tf_result[0]
    if not pose_vec or len(pose_vec) < 7:
        return None
    arr = np.asarray(pose_vec[0:7], dtype=np.float64).reshape(7)
    if not np.all(np.isfinite(arr)):
        return None
    q_norm = float(np.linalg.norm(arr[3:7]))
    if q_norm < 1e-8:
        return None
    arr[3:7] = arr[3:7] / q_norm
    return arr


def parse_force_xyz(force_dict: dict[str, Any] | None) -> np.ndarray | None:
    if not isinstance(force_dict, dict) or not force_dict:
        return None
    force = force_dict.get("force")
    if not isinstance(force, dict):
        return None
    try:
        vals = np.array([float(force["x"]), float(force["y"]), float(force["z"])], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None
    return vals if np.all(np.isfinite(vals)) else None


@dataclass
class RobotStateSnapshot:
    """Fast per-tick proprioception, EEF TF, and optional wrist-force reading."""

    joint_state_16d: np.ndarray  # float64[16]
    eef_pose_16d: np.ndarray  # float64[16]: [L_mount_xyzw(7), L_grip_m, R_mount_xyzw(7), R_grip_m]
    left_arm_base_pose: np.ndarray  # float64[4, 4]
    right_arm_base_pose: np.ndarray  # float64[4, 4]
    state_only_obs: dict[str, Any]
    gripper_efforts_lr: tuple[float, float]
    raw_force_6d: np.ndarray | None
    comp_sensor_force_6d: np.ndarray | None
    comp_base_force_6d: np.ndarray | None
    asinh_force_6d: np.ndarray | None
    wrist_force_norm_lr: tuple[float, float] | None
    tare_counts_lr: tuple[int, int]


class GalbotG1Hardware:
    """Real Galbot G1 hardware interface wrapping ``galbot_sdk.g1`` for UNITAS."""

    def __init__(
        self,
        config: GalbotClientConfig,
        *,
        sdk_loader: Callable[[], Any] | None = None,
        confirm_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.config = config
        self._sdk_loader = _load_galbot_sdk if sdk_loader is None else sdk_loader
        self._confirm_fn = input if confirm_fn is None else confirm_fn

        self._sdk: Any = None
        self._robot: Any = None
        self._connected: bool = False

        self._camera_intrinsics: dict[str, np.ndarray] = {}
        self._camera_frame_ids: dict[str, str] = {}
        self._left_arm_base_pose: np.ndarray | None = None
        self._right_arm_base_pose: np.ndarray | None = None

        self._force_filter: CausalWristForceFilter | None = None
        self._force_sensors_available: bool = False
        self._consecutive_tf_failures: int = 0
        self._consecutive_force_failures: int = 0
        self._last_snapshot: RobotStateSnapshot | None = None

    @property
    def is_connected(self) -> bool:
        return self._connected

    def is_running(self) -> bool:
        """Return False once GalbotSDK's C++ SIGINT handler has caught Ctrl-C."""
        if self._robot is None:
            return False
        fn = getattr(self._robot, "is_running", None)
        return True if fn is None else bool(fn())

    @property
    def force_guard_active(self) -> bool:
        return self.config.force_guard_enabled and self._force_filter is not None and self._force_sensors_available

    def _camera_sensor_attrs(self) -> dict[str, str]:
        head_attr = "HEAD_LEFT_CAMERA" if self.config.head_camera == "left" else "HEAD_RIGHT_CAMERA"
        return {
            "head_camera": head_attr,
            "left_camera": "LEFT_ARM_CAMERA",
            "right_camera": "RIGHT_ARM_CAMERA",
        }

    def _depth_sensor_attrs(self) -> dict[str, str]:
        head_attr = "HEAD_LEFT_DEPTH_CAMERA" if self.config.head_camera == "left" else "HEAD_RIGHT_DEPTH_CAMERA"
        return {
            "head_camera": head_attr,
            "left_camera": "LEFT_ARM_DEPTH_CAMERA",
            "right_camera": "RIGHT_ARM_DEPTH_CAMERA",
        }

    def reset_episode_filters(self) -> None:
        if self._force_filter is not None:
            self._force_filter.reset()
        self._consecutive_tf_failures = 0
        self._consecutive_force_failures = 0

    def connect(self) -> None:
        if self._connected:
            raise RuntimeError("GalbotG1Hardware is already connected")

        # 1. Load optional FT gravity calibration before touching hardware.
        if self.config.force_guard_enabled:
            calib_path = resolve_optional_ft_calibration_path(self.config.ft_calibration_path)
            if calib_path is not None:
                self._force_filter = CausalWristForceFilter.from_json(
                    calib_path,
                    asinh_scale_n=self.config.force_asinh_scale_n,
                    causal_tare_frames=self.config.force_causal_tare_frames,
                )
                logger.info("[GalbotG1] Loaded wrist FT calibration from %s", calib_path)
            else:
                logger.warning(
                    "[GalbotG1] No ft_calibration JSON found; wrist-force overload guard disabled "
                    "(pass --ft-calibration=<path> to enable)."
                )

        # 2. Initialize GalbotRobot with only the required camera sensors.
        self._sdk = self._sdk_loader()
        robot = self._sdk.GalbotRobot()
        sensor_set = {getattr(self._sdk.SensorType, attr) for attr in self._camera_sensor_attrs().values()}
        if self.config.send_depth:
            for attr in self._depth_sensor_attrs().values():
                if hasattr(self._sdk.SensorType, attr):
                    sensor_set.add(getattr(self._sdk.SensorType, attr))

        self._robot = robot
        try:
            logger.info("[GalbotG1] Initializing GalbotRobot SDK (%d camera sensors)...", len(sensor_set))
            if not robot.init(sensor_set):
                raise RuntimeError("GalbotRobot.init() returned False")
            logger.info("[GalbotG1] GalbotRobot.init() succeeded; waiting %.1fs...", self.config.sdk_init_wait_s)
            if self.config.sdk_init_wait_s > 0.0:
                time.sleep(self.config.sdk_init_wait_s)

            # 3. Warm up cameras, intrinsics, camera TFs, joints, arm_base TFs, and EEF TFs.
            self._warmup_sensors()

            if self.config.dry_run:
                logger.warning(
                    "[GalbotG1] DRY-RUN enabled: controllers will NOT be started and NO motor or gripper "
                    "commands will be dispatched."
                )
            else:
                st = robot.start_controller("all")
                logger.info("[GalbotG1] start_controller('all') -> %s", st)
                if not _is_control_success(st, self._sdk.ControlStatus):
                    raise RuntimeError(
                        f"GalbotRobot.start_controller('all') failed ({st}); check E-stop and motor power"
                    )
                if self.config.reset_start_pose:
                    self._run_start_pose_reset()
                    # Refresh arm_base TFs after leg/torso reset!
                    self._refresh_arm_base_poses(required=True)

            self.reset_episode_filters()
            self._connected = True
            logger.info(
                "[GalbotG1] Connected (dry_run=%s | head_cam=%s | active_arms=%s | "
                "gripper=%s stall_hold=%s | force_guard=%s)",
                self.config.dry_run,
                self.config.head_camera,
                self.config.active_arms,
                self.config.gripper_control_mode,
                self.config.gripper_hold_on_stall,
                self.force_guard_active,
            )
        except BaseException:
            self.disconnect()
            raise

    def confirm_live_motion(self) -> None:
        if self.config.dry_run or not self.config.confirm_before_motion:
            return
        prompt = (
            f"\n[GalbotG1] Ready to enter LIVE {self.config.control_fps:g} Hz UNITAS closed-loop control "
            f"(mode={self.config.execution_mode}, instruction={self.config.instruction!r}).\n"
            "  Verify physical E-stop is within reach and dual-arm workspace is clear.\n"
            "  Press ENTER to start, or type 'q' + ENTER to abort: "
        )
        try:
            reply = self._confirm_fn(prompt)
        except (EOFError, KeyboardInterrupt) as exc:
            raise RuntimeError("Live motion aborted before operator confirmation") from exc
        if reply is not None and reply.strip().lower() in {"q", "quit", "n", "no", "abort"}:
            raise RuntimeError("Live motion aborted by operator")

    def _refresh_arm_base_poses(self, *, required: bool = False) -> bool:
        lb_pose = parse_transform_pose_xyzw(
            self._robot.get_transform(
                self.config.base_frame, self.config.left_arm_base_frame, 0, self.config.tf_timeout_ms
            )
        )
        rb_pose = parse_transform_pose_xyzw(
            self._robot.get_transform(
                self.config.base_frame, self.config.right_arm_base_frame, 0, self.config.tf_timeout_ms
            )
        )
        if lb_pose is not None and rb_pose is not None:
            self._left_arm_base_pose = pose_xyzw_to_matrix(lb_pose)
            self._right_arm_base_pose = pose_xyzw_to_matrix(rb_pose)
            return True
        if required:
            raise RuntimeError(
                f"Failed to read arm_base TF ({self.config.base_frame} -> "
                f"{self.config.left_arm_base_frame}/{self.config.right_arm_base_frame})"
            )
        return False

    def _warmup_sensors(self) -> None:
        deadline = time.monotonic() + float(self.config.sensor_warmup_timeout_s)
        cam_attrs = self._camera_sensor_attrs()
        ready_cams: set[str] = set()
        state_ok = False
        eef_tf_ok = False
        base_tf_ok = False
        force_checked = False

        while time.monotonic() < deadline:
            for cam_name, attr in cam_attrs.items():
                if cam_name in ready_cams:
                    continue
                sensor = getattr(self._sdk.SensorType, attr)
                try:
                    frame = self._robot.get_rgb_data(sensor)
                    img = decode_galbot_rgb(frame)
                    intr = self._robot.get_camera_intrinsic(sensor)
                    if not isinstance(intr, dict) or not intr.get("K") or len(intr["K"]) != 9:
                        continue
                    k_mat = np.asarray(intr["K"], dtype=np.float32).reshape(3, 3)
                    hdr = frame.get("header") if isinstance(frame, dict) else None
                    fid = (
                        str(hdr["frame_id"])
                        if isinstance(hdr, dict) and hdr.get("frame_id")
                        else _DEFAULT_OPTICAL_FRAMES.get(
                            f"head_{self.config.head_camera}" if cam_name == "head_camera" else cam_name, ""
                        )
                    )
                    cam_tf = parse_transform_pose_xyzw(
                        self._robot.get_transform(self.config.base_frame, fid, 0, self.config.tf_timeout_ms)
                    )
                    if cam_tf is None:
                        continue
                    self._camera_intrinsics[cam_name] = k_mat
                    self._camera_frame_ids[cam_name] = fid
                    ready_cams.add(cam_name)
                    logger.info(
                        "[GalbotG1] Camera %s (%s) ready: shape=%s frame_id=%s fx=%.1f fy=%.1f",
                        cam_name,
                        attr,
                        img.shape,
                        fid,
                        float(k_mat[0, 0]),
                        float(k_mat[1, 1]),
                    )
                except Exception:
                    pass

            if not state_ok:
                try:
                    self._read_joints_and_grippers()
                    state_ok = True
                    logger.info("[GalbotG1] 16D arm joint & gripper state ready")
                except Exception:
                    pass

            if not base_tf_ok:
                if self._refresh_arm_base_poses(required=False):
                    base_tf_ok = True
                    assert self._left_arm_base_pose is not None and self._right_arm_base_pose is not None
                    mid = 0.5 * (self._left_arm_base_pose[:3, 3] + self._right_arm_base_pose[:3, 3])
                    logger.info("[GalbotG1] Arm-base TF ready (bimanual midpoint=%s)", np.round(mid, 4).tolist())

            if not eef_tf_ok:
                lp = parse_transform_pose_xyzw(
                    self._robot.get_transform(
                        self.config.base_frame, self.config.left_eef_frame, 0, self.config.tf_timeout_ms
                    )
                )
                rp = parse_transform_pose_xyzw(
                    self._robot.get_transform(
                        self.config.base_frame, self.config.right_eef_frame, 0, self.config.tf_timeout_ms
                    )
                )
                if lp is not None and rp is not None:
                    eef_tf_ok = True
                    logger.info(
                        "[GalbotG1] EEF mount TF ready: L=%s R=%s",
                        np.round(lp[:3], 4).tolist(),
                        np.round(rp[:3], 4).tolist(),
                    )

            if self._force_filter is not None and not force_checked:
                f6 = self._read_raw_force_6d()
                if f6 is not None:
                    self._force_sensors_available = True
                    force_checked = True
                    logger.info(
                        "[GalbotG1] Wrist force sensors ready: L=%s N R=%s N",
                        np.round(f6[0:3], 2).tolist(),
                        np.round(f6[3:6], 2).tolist(),
                    )

            if len(ready_cams) == len(UNITAS_CAMERA_NAMES) and state_ok and base_tf_ok and eef_tf_ok:
                if self._force_filter is not None and not self._force_sensors_available:
                    f6 = self._read_raw_force_6d()
                    if f6 is not None:
                        self._force_sensors_available = True
                    else:
                        logger.warning("[GalbotG1] Wrist force sensors unavailable; proceeding without force guard")
                return
            time.sleep(0.1)

        missing = [c for c in UNITAS_CAMERA_NAMES if c not in ready_cams]
        if not state_ok:
            missing.append("joints_and_grippers")
        if not base_tf_ok:
            missing.append("arm_base_tf")
        if not eef_tf_ok:
            missing.append("eef_mount_tf")
        raise TimeoutError(
            f"GalbotG1 sensor warmup timed out after {self.config.sensor_warmup_timeout_s:g}s; "
            f"missing: {', '.join(missing)}"
        )

    def _run_start_pose_reset(self) -> None:
        logger.info(
            "[GalbotG1] Resetting to standard start pose (arm/head=%.2f rad/s, leg=%s, gripper=%.3f m)...",
            self.config.start_pose_arm_speed_rad_s,
            "skipped" if self.config.skip_leg_reset else f"{self.config.start_pose_leg_speed_rad_s:.2f} rad/s",
            self.config.start_pose_gripper_m,
        )
        left_group = getattr(self._sdk.G1JointGroup, "left_gripper", "left_gripper")
        right_group = getattr(self._sdk.G1JointGroup, "right_gripper", "right_gripper")
        w = float(self.config.start_pose_gripper_m)
        st_lg = self._robot.set_gripper_command(left_group, w, 0.05, self.config.gripper_effort_n, False)
        st_rg = self._robot.set_gripper_command(right_group, w, 0.05, self.config.gripper_effort_n, False)
        if not _is_control_success(st_lg, self._sdk.ControlStatus) or not _is_control_success(
            st_rg, self._sdk.ControlStatus
        ):
            raise RuntimeError(f"Start-pose gripper open command failed: left={st_lg}, right={st_rg}")

        arm_head_names = list(LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES + HEAD_JOINT_NAMES)
        arm_head_targets = (
            list(self.config.start_pose_left_arm)
            + list(self.config.start_pose_right_arm)
            + list(self.config.start_pose_head)
        )
        t0 = time.monotonic()
        st_arm = self._robot.set_joint_positions(
            arm_head_targets,
            joint_names=arm_head_names,
            is_blocking=True,
            speed_rad_s=self.config.start_pose_arm_speed_rad_s,
            timeout_s=self.config.start_pose_timeout_s,
        )
        logger.info("[GalbotG1] Arm + head reset -> %s (%.1fs)", st_arm, time.monotonic() - t0)
        if not _is_control_success(st_arm, self._sdk.ControlStatus):
            raise RuntimeError(f"Start-pose arm+head reset failed: {st_arm}")
        if self.config.start_pose_settle_arm_s > 0.0:
            time.sleep(self.config.start_pose_settle_arm_s)

        if not self.config.skip_leg_reset:
            t1 = time.monotonic()
            st_leg = self._robot.set_joint_positions(
                list(self.config.start_pose_leg),
                joint_names=list(LEG_JOINT_NAMES),
                is_blocking=True,
                speed_rad_s=self.config.start_pose_leg_speed_rad_s,
                timeout_s=self.config.start_pose_timeout_s,
            )
            logger.info("[GalbotG1] Leg reset -> %s (%.1fs)", st_leg, time.monotonic() - t1)
            if not _is_control_success(st_leg, self._sdk.ControlStatus):
                raise RuntimeError(f"Start-pose leg reset failed: {st_leg}")
            if self.config.start_pose_settle_leg_s > 0.0:
                time.sleep(self.config.start_pose_settle_leg_s)

        state_16d, _ = self._read_joints_and_grippers()
        expected = np.array(
            list(self.config.start_pose_left_arm) + list(self.config.start_pose_right_arm),
            dtype=np.float64,
        )
        actual = np.concatenate([state_16d[0:7], state_16d[8:15]])
        logger.info(
            "[GalbotG1] Start-pose verified: max_arm_err=%.4f rad | grippers L=%.3fm R=%.3fm",
            float(np.max(np.abs(expected - actual))),
            float(state_16d[7]),
            float(state_16d[15]),
        )

    def _read_joints_and_grippers(self) -> tuple[np.ndarray, tuple[float, float]]:
        arm_pos = self._robot.get_joint_positions([], list(ARM_JOINT_NAMES_14))
        if not arm_pos or len(arm_pos) != 14:
            got = 0 if not arm_pos else len(arm_pos)
            raise RuntimeError(f"Expected 14 arm joint positions, got {got}")

        left_group = getattr(self._sdk.G1JointGroup, "left_gripper", "left_gripper")
        right_group = getattr(self._sdk.G1JointGroup, "right_gripper", "right_gripper")
        left_gs = self._robot.get_gripper_state(left_group)
        right_gs = self._robot.get_gripper_state(right_group)
        if left_gs is None or right_gs is None:
            raise RuntimeError(f"Failed to read gripper state: left={left_gs is not None}, right={right_gs is not None}")

        state_16d = np.empty(16, dtype=np.float64)
        state_16d[0:7] = np.asarray(arm_pos[0:7], dtype=np.float64)
        state_16d[7] = float(left_gs.width)  # Native meters (0.00 ~ 0.10 m)
        state_16d[8:15] = np.asarray(arm_pos[7:14], dtype=np.float64)
        state_16d[15] = float(right_gs.width)
        if not np.all(np.isfinite(state_16d)):
            raise RuntimeError(f"Non-finite values in 16D joint/gripper state: {state_16d}")

        eff_l = float(getattr(left_gs, "effort", 0.0))
        eff_r = float(getattr(right_gs, "effort", 0.0))
        efforts = (eff_l if np.isfinite(eff_l) else 0.0, eff_r if np.isfinite(eff_r) else 0.0)
        return state_16d, efforts

    def _read_raw_force_6d(self) -> np.ndarray | None:
        if not hasattr(self._sdk, "GalbotOneFoxtrotSensor"):
            return None
        try:
            lfd = self._robot.get_force_sensor_data(self._sdk.GalbotOneFoxtrotSensor.LEFT_WRIST_FORCE)
            rfd = self._robot.get_force_sensor_data(self._sdk.GalbotOneFoxtrotSensor.RIGHT_WRIST_FORCE)
        except Exception:
            return None
        fl = parse_force_xyz(lfd)
        fr = parse_force_xyz(rfd)
        if fl is None or fr is None:
            return None
        return np.concatenate([fl, fr], axis=0)

    def _build_state_only_obs(
        self,
        *,
        left_mount_xyzw: np.ndarray,
        right_mount_xyzw: np.ndarray,
        left_grip_m: float,
        right_grip_m: float,
        left_arm_base_pose: np.ndarray,
        right_arm_base_pose: np.ndarray,
    ) -> dict[str, Any]:
        return {
            "left_arm_base_pos_base_link": left_arm_base_pose[:3, 3].astype(np.float32).copy(),
            "right_arm_base_pos_base_link": right_arm_base_pose[:3, 3].astype(np.float32).copy(),
            "left_mount_pose_base_link": left_mount_xyzw.astype(np.float32).copy(),
            "right_mount_pose_base_link": right_mount_xyzw.astype(np.float32).copy(),
            "left_gripper_width_m": float(np.clip(left_grip_m, self.config.gripper_min_m, self.config.gripper_max_m)),
            "right_gripper_width_m": float(np.clip(right_grip_m, self.config.gripper_min_m, self.config.gripper_max_m)),
            "left_arm_exists": bool(self.config.left_arm_enabled),
            "right_arm_exists": bool(self.config.right_arm_enabled),
        }

    def read_state_snapshot(self) -> RobotStateSnapshot:
        """Fast per-tick proprioception, EEF TF, and optional wrist-force read (~1-2 ms)."""
        if not self._connected or self._robot is None:
            raise RuntimeError("GalbotG1Hardware is not connected")

        state_16d, efforts = self._read_joints_and_grippers()

        lp = parse_transform_pose_xyzw(
            self._robot.get_transform(self.config.base_frame, self.config.left_eef_frame, 0, self.config.tf_timeout_ms)
        )
        rp = parse_transform_pose_xyzw(
            self._robot.get_transform(self.config.base_frame, self.config.right_eef_frame, 0, self.config.tf_timeout_ms)
        )
        if lp is None or rp is None:
            self._consecutive_tf_failures += 1
            if (
                self._consecutive_tf_failures >= self.config.max_consecutive_sensor_failures
                or self._last_snapshot is None
            ):
                raise RuntimeError(
                    f"EEF mount TF lookup failed for {self._consecutive_tf_failures} consecutive ticks "
                    f"(left_ok={lp is not None}, right_ok={rp is not None})"
                )
            lp = self._last_snapshot.eef_pose_16d[0:7].copy()
            rp = self._last_snapshot.eef_pose_16d[8:15].copy()
            tf_ok = False
        else:
            self._consecutive_tf_failures = 0
            tf_ok = True

        assert self._left_arm_base_pose is not None and self._right_arm_base_pose is not None
        eef_16d = np.empty(16, dtype=np.float64)
        eef_16d[0:7] = lp
        eef_16d[7] = float(state_16d[7])
        eef_16d[8:15] = rp
        eef_16d[15] = float(state_16d[15])

        raw_f6: np.ndarray | None = None
        comp_sensor: np.ndarray | None = None
        comp_base: np.ndarray | None = None
        asinh_f6: np.ndarray | None = None
        force_norms: tuple[float, float] | None = None
        tare_counts = (0, 0)

        if self._force_filter is not None and self._force_sensors_available:
            raw_f6 = self._read_raw_force_6d()
            if raw_f6 is None:
                self._consecutive_force_failures += 1
                if self._consecutive_force_failures >= self.config.max_consecutive_sensor_failures:
                    raise RuntimeError(
                        f"Wrist force sensors returned invalid data for {self._consecutive_force_failures} ticks"
                    )
                f_in = np.full(6, np.nan, dtype=np.float64)
                f_valid = False
            else:
                self._consecutive_force_failures = 0
                f_in = raw_f6
                f_valid = True
            comp_sensor, comp_base, asinh_f6, force_norms = self._force_filter.step(
                state_16d,
                f_in,
                quat_xyzw_to_rotmat(lp[3:7]),
                quat_xyzw_to_rotmat(rp[3:7]),
                valid_tf=f_valid and tf_ok,
            )
            tare_counts = (self._force_filter.left.tare_count, self._force_filter.right.tare_count)

        state_only = self._build_state_only_obs(
            left_mount_xyzw=lp,
            right_mount_xyzw=rp,
            left_grip_m=float(state_16d[7]),
            right_grip_m=float(state_16d[15]),
            left_arm_base_pose=self._left_arm_base_pose,
            right_arm_base_pose=self._right_arm_base_pose,
        )
        snap = RobotStateSnapshot(
            joint_state_16d=state_16d,
            eef_pose_16d=eef_16d,
            left_arm_base_pose=self._left_arm_base_pose.copy(),
            right_arm_base_pose=self._right_arm_base_pose.copy(),
            state_only_obs=state_only,
            gripper_efforts_lr=efforts,
            raw_force_6d=raw_f6,
            comp_sensor_force_6d=comp_sensor,
            comp_base_force_6d=comp_base,
            asinh_force_6d=asinh_f6,
            wrist_force_norm_lr=force_norms,
            tare_counts_lr=tare_counts,
        )
        self._last_snapshot = snap
        return snap

    def capture_policy_observation(
        self,
        *,
        snapshot: RobotStateSnapshot | None = None,
    ) -> CapturedObservation:
        """Capture 3 calibrated RGB(-D) cameras + live camera extrinsics + robot state for UNITAS ``/act``."""
        if not self._connected or self._robot is None:
            raise RuntimeError("GalbotG1Hardware is not connected")

        t0 = time.perf_counter()
        if self.config.ik_use_live_arm_base_tf:
            self._refresh_arm_base_poses(required=False)
        snap = self.read_state_snapshot() if snapshot is None else snapshot

        cam_attrs = self._camera_sensor_attrs()
        depth_attrs = self._depth_sensor_attrs()
        cameras_payload: dict[str, dict[str, Any]] = {}

        for cam_name in UNITAS_CAMERA_NAMES:
            sensor = getattr(self._sdk.SensorType, cam_attrs[cam_name])
            frame = self._robot.get_rgb_data(sensor)
            rgb = decode_galbot_rgb(frame)
            k_mat = self._camera_intrinsics[cam_name]

            hdr = frame.get("header") if isinstance(frame, dict) else None
            fid = (
                str(hdr["frame_id"])
                if isinstance(hdr, dict) and hdr.get("frame_id")
                else self._camera_frame_ids[cam_name]
            )
            cam_tf_pose = parse_transform_pose_xyzw(
                self._robot.get_transform(self.config.base_frame, fid, 0, self.config.tf_timeout_ms)
            )
            if cam_tf_pose is None:
                raise RuntimeError(f"Camera TF lookup failed for {self.config.base_frame} -> {fid}")
            cam_to_base = pose_xyzw_to_matrix(cam_tf_pose).astype(np.float32)

            depth_raw: np.ndarray | None = None
            if self.config.send_depth:
                d_attr = depth_attrs[cam_name]
                if hasattr(self._sdk.SensorType, d_attr):
                    d_frame = self._robot.get_depth_data(getattr(self._sdk.SensorType, d_attr))
                    depth_raw = decode_galbot_depth_mm(d_frame)

            rgb_resized, k_resized, depth_resized = resize_rgb_and_intrinsic(
                rgb,
                k_mat,
                image_size=self.config.image_size,
                depth_hw=depth_raw,
            )
            entry: dict[str, Any] = {
                "rgb": rgb_resized,
                "intrinsic": k_resized,
                "camera_to_base_link": cam_to_base,
            }
            if depth_resized is not None:
                entry["depth"] = depth_resized
            cameras_payload[cam_name] = entry

        policy_obs = {**snap.state_only_obs, "cameras": cameras_payload}
        capture_ms = (time.perf_counter() - t0) * 1000.0
        return CapturedObservation(
            policy_obs=policy_obs,
            state_only_obs=snap.state_only_obs,
            joint_state_16d=snap.joint_state_16d.copy(),
            eef_pose_16d=snap.eef_pose_16d.copy(),
            left_arm_base_pose=snap.left_arm_base_pose.copy(),
            right_arm_base_pose=snap.right_arm_base_pose.copy(),
            capture_ms=capture_ms,
        )

    def capture_mcap_cameras(
        self,
        image_mode: str,
    ) -> tuple[dict[str, bytes] | None, dict[str, np.ndarray] | None]:
        """Lightweight camera grab for Foxglove MCAP (zero-decode when ``image_mode='raw'``)."""
        if not self._connected or self._robot is None:
            return None, None
        want_raw = image_mode in {"raw", "both"}
        want_model = image_mode in {"model_input", "both"}
        raw_bytes: dict[str, bytes] = {}
        model_imgs: dict[str, np.ndarray] = {}
        for cam_name, attr in self._camera_sensor_attrs().items():
            sensor = getattr(self._sdk.SensorType, attr)
            frame = self._robot.get_rgb_data(sensor)
            if not isinstance(frame, dict) or not frame.get("data"):
                continue
            if want_raw:
                raw_bytes[cam_name] = bytes(frame["data"])
            if want_model:
                rgb = decode_galbot_rgb(frame)
                rgb_224 = cv2.resize(
                    rgb,
                    (self.config.image_size, self.config.image_size),
                    interpolation=cv2.INTER_LINEAR,
                )
                model_imgs[cam_name] = np.ascontiguousarray(rgb_224, dtype=np.uint8)
        return (raw_bytes or None), (model_imgs or None)

    def send_arm_positions(self, arm_14: np.ndarray) -> None:
        if self.config.dry_run:
            return
        cmds = []
        for pos in arm_14:
            cmd = self._sdk.JointCommand()
            cmd.position = float(pos)
            cmds.append(cmd)
        st = self._robot.set_joint_commands(
            cmds,
            joint_names=list(ARM_JOINT_NAMES_14),
            time_from_start_s=self.config.time_from_start_s,
        )
        if not _is_control_success(st, self._sdk.ControlStatus):
            self.safe_stop_trajectory()
            raise RuntimeError(f"GalbotRobot.set_joint_commands(arms) failed: {st}")

    def send_grippers(
        self,
        left_plan: GripperCommandPlan | None,
        right_plan: GripperCommandPlan | None,
    ) -> None:
        if self.config.dry_run:
            return
        if self.config.gripper_control_mode == "joint":
            cmds = []
            groups = []
            for side, plan in (("left", left_plan), ("right", right_plan)):
                if plan is None or not plan.should_send:
                    continue
                cmd = self._sdk.JointCommand()
                cmd.position = float(plan.width_m)
                cmd.velocity = float(plan.velocity_mps)
                cmd.effort = float(plan.effort)
                cmds.append(cmd)
                group_attr = f"{side}_gripper"
                groups.append(getattr(self._sdk.G1JointGroup, group_attr, group_attr))
            if not cmds:
                return
            st = self._robot.set_joint_commands(
                cmds,
                joint_groups=groups,
                time_from_start_s=self.config.time_from_start_s,
            )
            if not _is_control_success(st, self._sdk.ControlStatus):
                self.safe_stop_trajectory()
                raise RuntimeError(f"GalbotRobot.set_joint_commands(grippers={groups}) failed: {st}")
            return

        # Legacy set_gripper_command mode.
        for side, plan in (("left", left_plan), ("right", right_plan)):
            if plan is None or not plan.should_send:
                continue
            group_attr = f"{side}_gripper"
            group = getattr(self._sdk.G1JointGroup, group_attr, group_attr)
            st = self._robot.set_gripper_command(
                group,
                float(plan.width_m),
                float(plan.velocity_mps),
                float(plan.effort),
                False,
            )
            if not _is_control_success(st, self._sdk.ControlStatus):
                self.safe_stop_trajectory()
                raise RuntimeError(f"GalbotRobot.set_gripper_command({group_attr}) failed: {st}")

    def safe_stop_trajectory(self) -> None:
        if self._robot is None or self.config.dry_run:
            return
        try:
            st = self._robot.stop_trajectory_execution()
            logger.warning("[GalbotG1] stop_trajectory_execution() -> %s", st)
        except Exception:
            logger.exception("[GalbotG1] stop_trajectory_execution() raised an exception")

    def disconnect(self) -> None:
        robot = self._robot
        self._robot = None
        self._connected = False
        if robot is None:
            return
        if not self.config.dry_run:
            try:
                st = robot.stop_trajectory_execution()
                logger.info("[GalbotG1] disconnect stop_trajectory_execution() -> %s", st)
            except Exception:
                logger.exception("[GalbotG1] stop_trajectory_execution() failed during disconnect")
        for method_name in ("request_shutdown", "wait_for_shutdown", "destroy"):
            try:
                getattr(robot, method_name)()
            except KeyboardInterrupt:
                pass
            except Exception:
                logger.exception("[GalbotG1] %s() failed during disconnect", method_name)


class MockGalbotG1Hardware:
    """Offline/mock Galbot G1 hardware backed by real URDF FK for unit tests and ``--mock`` runs."""

    def __init__(self, config: GalbotClientConfig, kinematics: GalbotBimanualKinematics) -> None:
        self.config = config
        self.kinematics = kinematics
        self._connected = False
        self._state_16d = np.zeros(16, dtype=np.float64)
        self._state_16d[0:7] = np.asarray(config.start_pose_left_arm, dtype=np.float64)
        self._state_16d[7] = float(config.start_pose_gripper_m)
        self._state_16d[8:15] = np.asarray(config.start_pose_right_arm, dtype=np.float64)
        self._state_16d[15] = float(config.start_pose_gripper_m)

        self._left_base_pose, self._right_base_pose = kinematics.arm_base_poses_from_leg(
            np.asarray(config.start_pose_leg, dtype=np.float64)
        )
        self.sent_arm_cmds: list[np.ndarray] = []
        self.sent_gripper_cmds: list[tuple[float | None, float | None]] = []

        # Nominal 640x480 camera intrinsics & OpenCV optical extrinsics matching real G1.
        self._mock_intrinsics = {
            "head_camera": np.array([[294.5, 0.0, 301.1], [0.0, 294.5, 214.0], [0.0, 0.0, 1.0]], dtype=np.float32),
            "left_camera": np.array([[395.0, 0.0, 313.7], [0.0, 394.8, 245.0], [0.0, 0.0, 1.0]], dtype=np.float32),
            "right_camera": np.array([[395.9, 0.0, 315.8], [0.0, 395.7, 244.3], [0.0, 0.0, 1.0]], dtype=np.float32),
        }
        self._mock_head_cam_to_base = pose_xyzw_to_matrix(
            np.array([0.2502, 0.0305, 1.5098, -0.6683, 0.6684, -0.2294, 0.2324], dtype=np.float64)
        ).astype(np.float32)

    @property
    def is_connected(self) -> bool:
        return self._connected

    def is_running(self) -> bool:
        return self._connected

    @property
    def force_guard_active(self) -> bool:
        return False

    def reset_episode_filters(self) -> None:
        pass

    def connect(self) -> None:
        self._connected = True
        logger.info("[MockGalbotG1] Connected (URDF=%s, dry_run=%s)", self.kinematics.urdf_path.name, self.config.dry_run)

    def confirm_live_motion(self) -> None:
        pass

    def read_state_snapshot(self) -> RobotStateSnapshot:
        t_left = self.kinematics.left.fk(self._state_16d[0:7], arm_base_pose=self._left_base_pose)
        t_right = self.kinematics.right.fk(self._state_16d[8:15], arm_base_pose=self._right_base_pose)
        lp = matrix_to_pose_xyzw(t_left)
        rp = matrix_to_pose_xyzw(t_right)
        eef_16d = np.empty(16, dtype=np.float64)
        eef_16d[0:7] = lp
        eef_16d[7] = float(self._state_16d[7])
        eef_16d[8:15] = rp
        eef_16d[15] = float(self._state_16d[15])
        state_only = {
            "left_arm_base_pos_base_link": self._left_base_pose[:3, 3].astype(np.float32).copy(),
            "right_arm_base_pos_base_link": self._right_base_pose[:3, 3].astype(np.float32).copy(),
            "left_mount_pose_base_link": lp.astype(np.float32).copy(),
            "right_mount_pose_base_link": rp.astype(np.float32).copy(),
            "left_gripper_width_m": float(self._state_16d[7]),
            "right_gripper_width_m": float(self._state_16d[15]),
            "left_arm_exists": bool(self.config.left_arm_enabled),
            "right_arm_exists": bool(self.config.right_arm_enabled),
        }
        return RobotStateSnapshot(
            joint_state_16d=self._state_16d.copy(),
            eef_pose_16d=eef_16d,
            left_arm_base_pose=self._left_base_pose.copy(),
            right_arm_base_pose=self._right_base_pose.copy(),
            state_only_obs=state_only,
            gripper_efforts_lr=(0.0, 0.0),
            raw_force_6d=None,
            comp_sensor_force_6d=None,
            comp_base_force_6d=None,
            asinh_force_6d=None,
            wrist_force_norm_lr=None,
            tare_counts_lr=(0, 0),
        )

    def capture_policy_observation(
        self,
        *,
        snapshot: RobotStateSnapshot | None = None,
    ) -> CapturedObservation:
        t0 = time.perf_counter()
        snap = self.read_state_snapshot() if snapshot is None else snapshot
        sz = self.config.image_size
        cameras: dict[str, dict[str, Any]] = {}
        t_left = pose_xyzw_to_matrix(snap.eef_pose_16d[0:7]).astype(np.float32)
        t_right = pose_xyzw_to_matrix(snap.eef_pose_16d[8:15]).astype(np.float32)
        ext_map = {
            "head_camera": self._mock_head_cam_to_base,
            "left_camera": t_left,
            "right_camera": t_right,
        }
        for cam_name in UNITAS_CAMERA_NAMES:
            rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
            rgb_r, k_r, _ = resize_rgb_and_intrinsic(rgb, self._mock_intrinsics[cam_name], image_size=sz)
            cameras[cam_name] = {
                "rgb": rgb_r,
                "intrinsic": k_r,
                "camera_to_base_link": ext_map[cam_name].copy(),
            }
        policy_obs = {**snap.state_only_obs, "cameras": cameras}
        return CapturedObservation(
            policy_obs=policy_obs,
            state_only_obs=snap.state_only_obs,
            joint_state_16d=snap.joint_state_16d.copy(),
            eef_pose_16d=snap.eef_pose_16d.copy(),
            left_arm_base_pose=snap.left_arm_base_pose.copy(),
            right_arm_base_pose=snap.right_arm_base_pose.copy(),
            capture_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def capture_mcap_cameras(
        self,
        image_mode: str,
    ) -> tuple[dict[str, bytes] | None, dict[str, np.ndarray] | None]:
        sz = self.config.image_size
        img = np.full((sz, sz, 3), 120, dtype=np.uint8)
        want_raw = image_mode in {"raw", "both"}
        want_model = image_mode in {"model_input", "both"}
        raw_b: dict[str, bytes] | None = None
        if want_raw:
            ok, buf = cv2.imencode(".jpg", img)
            raw_b = {cam: buf.tobytes() for cam in UNITAS_CAMERA_NAMES} if ok else None
        model_i = {cam: img.copy() for cam in UNITAS_CAMERA_NAMES} if want_model else None
        return raw_b, model_i

    def send_arm_positions(self, arm_14: np.ndarray) -> None:
        if self.config.dry_run:
            return
        arr = np.asarray(arm_14, dtype=np.float64).reshape(14).copy()
        self.sent_arm_cmds.append(arr)
        self._state_16d[0:7] = arr[0:7]
        self._state_16d[8:15] = arr[7:14]

    def send_grippers(
        self,
        left_plan: GripperCommandPlan | None,
        right_plan: GripperCommandPlan | None,
    ) -> None:
        if self.config.dry_run:
            return
        lw = left_plan.width_m if (left_plan and left_plan.should_send) else None
        rw = right_plan.width_m if (right_plan and right_plan.should_send) else None
        if lw is not None:
            self._state_16d[7] = float(lw)
        if rw is not None:
            self._state_16d[15] = float(rw)
        if lw is not None or rw is not None:
            self.sent_gripper_cmds.append((lw, rw))

    def safe_stop_trajectory(self) -> None:
        pass

    def disconnect(self) -> None:
        self._connected = False
