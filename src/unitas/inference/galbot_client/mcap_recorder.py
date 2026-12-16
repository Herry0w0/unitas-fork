"""Asynchronous Foxglove-ready MCAP recorder for Galbot G1 UNITAS rollouts.

Note: ``foxglove`` is imported lazily INSIDE the writer thread (always AFTER
``GalbotRobot.init()`` completes) to prevent native shared-library initialization
interference with FastDDS / ``libgalbot_sdk.so``.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from .config import STATE_NAMES_16, UNITAS_CAMERA_NAMES
from .kinematics import quat_xyzw_to_rotmat
from .safety import SafetyFilterResult

logger = logging.getLogger(__name__)

# Exact fixed offset from *_arm_end_effector_mount_link to *_gripper_tcp_link (galbot_one_golf.urdf).
GRIPPER_TCP_OFFSET_IN_MOUNT_M: tuple[float, float, float] = (0.14646, 0.0, 0.0)

_STOP_SENTINEL = object()

_CAMERA_FRAME_IDS: dict[str, str] = {
    "head_camera": "head_camera",
    "left_camera": "left_camera",
    "right_camera": "right_camera",
}


def _vec3_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "x": {"type": "number"},
            "y": {"type": "number"},
            "z": {"type": "number"},
        },
    }


def _vec3_norm_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "x": {"type": "number"},
            "y": {"type": "number"},
            "z": {"type": "number"},
            "norm": {"type": "number"},
        },
    }


def _joint_16d_properties() -> dict[str, Any]:
    return {name: {"type": "number"} for name in STATE_NAMES_16}


_ROBOT_STATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "galbot.RobotState16D",
    "properties": {
        "step": {"type": "integer"},
        **_joint_16d_properties(),
        "left_gripper_effort": {"type": "number"},
        "right_gripper_effort": {"type": "number"},
    },
}

_ACTION_16D_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "galbot.Action16D",
    "properties": {
        "step": {"type": "integer"},
        **_joint_16d_properties(),
    },
}

_EEF_TARGET_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "unitas.EefTargetSummary",
    "properties": {
        "step": {"type": "integer"},
        "chunk_id": {"type": "integer"},
        "measured_left_eef": _vec3_schema(),
        "measured_right_eef": _vec3_schema(),
        "target_left_eef": _vec3_schema(),
        "target_right_eef": _vec3_schema(),
        "left_eef_err_m": {"type": "number"},
        "right_eef_err_m": {"type": "number"},
        "ik_max_pos_err_mm": {"type": "number"},
        "ik_max_rot_err_deg": {"type": "number"},
        "ik_solve_ms": {"type": "number"},
    },
}

_WRIST_FORCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "galbot.WristForce",
    "properties": {
        "step": {"type": "integer"},
        "raw_n": _vec3_norm_schema(),
        "comp_sensor_n": _vec3_norm_schema(),
        "comp_base_n": _vec3_norm_schema(),
        "asinh": _vec3_schema(),
        "tare_count": {"type": "integer"},
    },
}

_SAFETY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "title": "galbot.SafetyDiagnostics",
    "properties": {
        "step": {"type": "integer"},
        "dry_run": {"type": "boolean"},
        "phase": {"type": "string"},
        "gripper_mode": {"type": "string"},
        "send_left_gripper": {"type": "boolean"},
        "send_right_gripper": {"type": "boolean"},
        "gripper_hold_left": {"type": "boolean"},
        "gripper_hold_right": {"type": "boolean"},
        "max_target_gap_rad": {"type": "number"},
        "max_cmd_delta_rad": {"type": "number"},
        "max_tracking_lead_rad": {"type": "number"},
        "hit_soft_limit": {"type": "boolean"},
        "hit_velocity_limit": {"type": "boolean"},
        "hit_tracking_lead_clamp": {"type": "boolean"},
        "consecutive_lead_clamps": {"type": "integer"},
        "hit_soft_force_limit": {"type": "boolean"},
        "left_force_norm_n": {"type": "number"},
        "right_force_norm_n": {"type": "number"},
        "safety_violation": {"type": "string"},
    },
}


def detect_compressed_image_format(data: bytes) -> str | None:
    if len(data) >= 3 and data[0] == 0xFF and data[1] == 0xD8 and data[2] == 0xFF:
        return "jpeg"
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return None


def quat_from_pos_x_to_vec(vec_3d: np.ndarray) -> tuple[float, float, float, float]:
    v = np.asarray(vec_3d, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    ux, uy, uz = (float(v[0] / norm), float(v[1] / norm), float(v[2] / norm))
    if ux >= 1.0 - 1e-6:
        return (0.0, 0.0, 0.0, 1.0)
    if ux <= -1.0 + 1e-6:
        return (0.0, 0.0, 1.0, 0.0)
    qx, qy, qz, qw = 0.0, -uz, uy, 1.0 + ux
    qnorm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    return (qx / qnorm, qy / qnorm, qz / qnorm, qw / qnorm)


def _safe_float(val: Any, default: float = 0.0) -> float:
    f = float(val)
    return f if math.isfinite(f) else default


def _vec3_dict(arr: np.ndarray) -> dict[str, float]:
    return {"x": _safe_float(arr[0]), "y": _safe_float(arr[1]), "z": _safe_float(arr[2])}


def _vec3_norm_dict(arr: np.ndarray) -> dict[str, float]:
    x, y, z = _safe_float(arr[0]), _safe_float(arr[1]), _safe_float(arr[2])
    return {"x": x, "y": y, "z": z, "norm": float(math.sqrt(x * x + y * y + z * z))}


@dataclass(frozen=True)
class McapTickPayload:
    ts_ns: int
    step: int
    chunk_id: int
    dry_run: bool
    gripper_mode: str
    measured_16d: np.ndarray  # float64[16] joints+grippers
    target_16d: np.ndarray  # float64[16] IK target joints+grippers
    applied_16d: np.ndarray | None  # float64[16] or None on safety violation
    measured_eef_16d: np.ndarray | None  # float64[16] [L_xyzw, L_g, R_xyzw, R_g]
    target_eef_16d: np.ndarray | None  # float64[16] [L_xyzw, L_g, R_xyzw, R_g]
    chunk_eef_traj_16d: np.ndarray | None  # optional [H, 16] full predicted chunk
    ik_max_pos_err_mm: float
    ik_max_rot_err_deg: float
    ik_solve_ms: float
    gripper_efforts_lr: tuple[float, float]
    raw_force_6d: np.ndarray | None
    comp_sensor_force_6d: np.ndarray | None
    comp_base_force_6d: np.ndarray | None
    asinh_force_6d: np.ndarray | None
    tare_counts_lr: tuple[int, int]
    safety_result: SafetyFilterResult | None
    safety_violation: str = ""
    raw_camera_bytes: dict[str, bytes] | None = None
    model_images_rgb: dict[str, np.ndarray] | None = None


class GalbotUnitasMcapRecorder:
    """Non-blocking background Foxglove MCAP writer for Galbot G1 UNITAS rollouts."""

    def __init__(
        self,
        path: str | Path,
        *,
        base_frame: str = "base_link",
        left_eef_frame: str = "left_arm_end_effector_mount_link",
        right_eef_frame: str = "right_arm_end_effector_mount_link",
        image_mode: Literal["raw", "model_input", "both"] = "raw",
        jpeg_quality: int = 85,
        queue_maxsize: int = 120,
        soft_force_limit_n: float = 35.0,
        sustained_force_limit_n: float = 55.0,
    ) -> None:
        if image_mode not in {"raw", "model_input", "both"}:
            raise ValueError(f"Unsupported mcap image_mode: {image_mode!r}")
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.base_frame = str(base_frame)
        self.left_eef_frame = str(left_eef_frame)
        self.right_eef_frame = str(right_eef_frame)
        self.image_mode = image_mode
        self.jpeg_quality = int(jpeg_quality)
        self.soft_force_limit_n = float(soft_force_limit_n)
        self.sustained_force_limit_n = float(sustained_force_limit_n)

        self._queue: queue.Queue[Any] = queue.Queue(maxsize=int(queue_maxsize))
        self._closed = False
        self._lock = threading.Lock()
        self._written_frames = 0
        self._dropped_frames = 0
        self._writer_error: BaseException | None = None
        self._ready_event = threading.Event()
        self._init_error: BaseException | None = None

        self._thread = threading.Thread(
            target=self._writer_loop,
            name="unitas-mcap-writer",
            daemon=True,
        )
        self._thread.start()
        self._ready_event.wait(timeout=10.0)
        if self._init_error is not None:
            self._thread.join(timeout=2.0)
            raise RuntimeError(f"Failed to initialize MCAP recorder at {self.path}: {self._init_error}") from (
                self._init_error
            )
        if not self._ready_event.is_set():
            raise TimeoutError(f"Timed out initializing MCAP recorder at {self.path}")

    @property
    def written_frames(self) -> int:
        return self._written_frames

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    def record(self, payload: McapTickPayload) -> bool:
        if self._closed or self._writer_error is not None:
            return False
        try:
            self._queue.put_nowait(payload)
            return True
        except queue.Full:
            self._dropped_frames += 1
            if self._dropped_frames == 1 or self._dropped_frames % 30 == 0:
                logger.warning(
                    "[GalbotUnitasMcapRecorder] Queue full (%d); dropped %d frame(s)",
                    self._queue.maxsize,
                    self._dropped_frames,
                )
            return False

    def close(self, timeout_s: float = 10.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True

        while True:
            try:
                self._queue.put(_STOP_SENTINEL, timeout=0.5)
                break
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self._dropped_frames += 1
                except queue.Empty:
                    pass

        self._thread.join(timeout=timeout_s)
        if self._thread.is_alive():
            logger.warning("[GalbotUnitasMcapRecorder] Writer thread did not exit within %.1fs", timeout_s)
        elif self._writer_error is not None:
            logger.error("[GalbotUnitasMcapRecorder] Writer exited with error: %s", self._writer_error)
        else:
            size_mb = self.path.stat().st_size / (1024.0 * 1024.0) if self.path.exists() else 0.0
            logger.info(
                "[GalbotUnitasMcapRecorder] Closed %s (frames=%d, dropped=%d, size=%.2f MB)",
                self.path,
                self._written_frames,
                self._dropped_frames,
                size_mb,
            )

    def _encode_rgb_jpeg(self, rgb_hwc: np.ndarray) -> bytes:
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb_hwc, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            raise RuntimeError("cv2.imencode('.jpg', ...) failed during MCAP recording")
        return buf.tobytes()

    def _writer_loop(self) -> None:
        import foxglove
        from foxglove.channels import (
            CompressedImageChannel,
            FrameTransformsChannel,
            SceneUpdateChannel,
        )
        from foxglove.messages import (
            ArrowPrimitive,
            Color,
            CompressedImage,
            Duration,
            FrameTransform,
            FrameTransforms,
            Pose,
            Quaternion,
            SceneEntity,
            SceneUpdate,
            SpherePrimitive,
            Timestamp,
            Vector3,
        )

        writer: Any = None
        try:
            ctx = foxglove.Context()
            writer = foxglove.open_mcap(str(self.path), allow_overwrite=True, context=ctx)

            cam_raw_channels: dict[str, Any] = {}
            cam_model_channels: dict[str, Any] = {}
            for cam_name in UNITAS_CAMERA_NAMES:
                if self.image_mode in {"raw", "both"}:
                    cam_raw_channels[cam_name] = CompressedImageChannel(
                        f"/camera/{cam_name}/compressed", context=ctx
                    )
                if self.image_mode == "model_input":
                    cam_model_channels[cam_name] = CompressedImageChannel(
                        f"/camera/{cam_name}/compressed", context=ctx
                    )
                elif self.image_mode == "both":
                    cam_model_channels[cam_name] = CompressedImageChannel(
                        f"/camera/{cam_name}/model_input/compressed", context=ctx
                    )

            tf_channel = FrameTransformsChannel("/tf", context=ctx)
            scene_channel = SceneUpdateChannel("/policy/eef_markers_3d", context=ctx)

            eef_target_channel = foxglove.Channel(
                "/policy/eef_target", schema=_EEF_TARGET_SCHEMA, message_encoding="json", context=ctx
            )
            state_channel = foxglove.Channel(
                "/robot/state", schema=_ROBOT_STATE_SCHEMA, message_encoding="json", context=ctx
            )
            target_channel = foxglove.Channel(
                "/robot/action_target", schema=_ACTION_16D_SCHEMA, message_encoding="json", context=ctx
            )
            applied_channel = foxglove.Channel(
                "/robot/action_applied", schema=_ACTION_16D_SCHEMA, message_encoding="json", context=ctx
            )
            force_left_channel = foxglove.Channel(
                "/wrist_force/left", schema=_WRIST_FORCE_SCHEMA, message_encoding="json", context=ctx
            )
            force_right_channel = foxglove.Channel(
                "/wrist_force/right", schema=_WRIST_FORCE_SCHEMA, message_encoding="json", context=ctx
            )
            safety_channel = foxglove.Channel(
                "/robot/safety", schema=_SAFETY_SCHEMA, message_encoding="json", context=ctx
            )
        except BaseException as exc:
            self._init_error = exc
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    pass
            self._ready_event.set()
            return

        self._ready_event.set()

        tcp_offset = np.array(GRIPPER_TCP_OFFSET_IN_MOUNT_M, dtype=np.float64)
        entity_lifetime = Duration(sec=0, nsec=300_000_000)

        def _tcp_from_mount(pose7: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            pos = pose7[0:3]
            quat = pose7[3:7]
            rot = quat_xyzw_to_rotmat(quat)
            return pos, quat, pos + rot @ tcp_offset

        try:
            while True:
                item = self._queue.get()
                if item is _STOP_SENTINEL:
                    break
                p: McapTickPayload = item
                ts_ns = int(p.ts_ns)
                ts_msg = Timestamp(sec=ts_ns // 1_000_000_000, nsec=ts_ns % 1_000_000_000)

                # 1. Camera streams.
                if p.raw_camera_bytes:
                    for cam_name, ch in cam_raw_channels.items():
                        raw_bytes = p.raw_camera_bytes.get(cam_name)
                        if not raw_bytes:
                            continue
                        fmt = detect_compressed_image_format(raw_bytes)
                        if fmt is None and p.model_images_rgb and cam_name in p.model_images_rgb:
                            raw_bytes = self._encode_rgb_jpeg(p.model_images_rgb[cam_name])
                            fmt = "jpeg"
                        if fmt is not None:
                            ch.log(
                                CompressedImage(
                                    timestamp=ts_msg,
                                    frame_id=_CAMERA_FRAME_IDS.get(cam_name, cam_name),
                                    data=raw_bytes,
                                    format=fmt,
                                ),
                                log_time=ts_ns,
                            )

                if p.model_images_rgb:
                    for cam_name, ch in cam_model_channels.items():
                        rgb = p.model_images_rgb.get(cam_name)
                        if rgb is None:
                            continue
                        ch.log(
                            CompressedImage(
                                timestamp=ts_msg,
                                frame_id=_CAMERA_FRAME_IDS.get(cam_name, cam_name),
                                data=self._encode_rgb_jpeg(rgb),
                                format="jpeg",
                            ),
                            log_time=ts_ns,
                        )

                # 2. TF tree & 3D markers (measured vs UNITAS target EEF + TCP + trajectory).
                transforms: list[Any] = []
                entities: list[Any] = []
                meas_l_pos = np.zeros(3, dtype=np.float64)
                meas_r_pos = np.zeros(3, dtype=np.float64)
                tgt_l_pos = np.zeros(3, dtype=np.float64)
                tgt_r_pos = np.zeros(3, dtype=np.float64)

                if p.measured_eef_16d is not None:
                    for side, sl, eef_f, tcp_f, color in (
                        ("left", slice(0, 7), self.left_eef_frame, "left_gripper_tcp_link", Color(r=0.1, g=0.6, b=1.0, a=0.95)),
                        ("right", slice(8, 15), self.right_eef_frame, "right_gripper_tcp_link", Color(r=0.0, g=0.9, b=0.9, a=0.95)),
                    ):
                        pos, quat, tcp = _tcp_from_mount(p.measured_eef_16d[sl])
                        if side == "left":
                            meas_l_pos = pos
                        else:
                            meas_r_pos = pos
                        transforms.append(
                            FrameTransform(
                                timestamp=ts_msg,
                                parent_frame_id=self.base_frame,
                                child_frame_id=eef_f,
                                translation=Vector3(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])),
                                rotation=Quaternion(x=float(quat[0]), y=float(quat[1]), z=float(quat[2]), w=float(quat[3])),
                            )
                        )
                        transforms.append(
                            FrameTransform(
                                timestamp=ts_msg,
                                parent_frame_id=eef_f,
                                child_frame_id=tcp_f,
                                translation=Vector3(x=float(tcp_offset[0]), y=float(tcp_offset[1]), z=float(tcp_offset[2])),
                                rotation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
                            )
                        )
                        entities.append(
                            SceneEntity(
                                timestamp=ts_msg,
                                frame_id=self.base_frame,
                                id=f"measured_{side}_tcp",
                                lifetime=entity_lifetime,
                                spheres=[
                                    SpherePrimitive(
                                        pose=Pose(
                                            position=Vector3(x=float(tcp[0]), y=float(tcp[1]), z=float(tcp[2])),
                                            orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
                                        ),
                                        size=Vector3(x=0.024, y=0.024, z=0.024),
                                        color=color,
                                    )
                                ],
                            )
                        )

                if p.target_eef_16d is not None:
                    for side, sl, tgt_f, color in (
                        ("left", slice(0, 7), "left_target_mount_link", Color(r=0.2, g=1.0, b=0.2, a=0.9)),
                        ("right", slice(8, 15), "right_target_mount_link", Color(r=1.0, g=0.85, b=0.1, a=0.9)),
                    ):
                        pos, quat, tcp = _tcp_from_mount(p.target_eef_16d[sl])
                        if side == "left":
                            tgt_l_pos = pos
                        else:
                            tgt_r_pos = pos
                        transforms.append(
                            FrameTransform(
                                timestamp=ts_msg,
                                parent_frame_id=self.base_frame,
                                child_frame_id=tgt_f,
                                translation=Vector3(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])),
                                rotation=Quaternion(x=float(quat[0]), y=float(quat[1]), z=float(quat[2]), w=float(quat[3])),
                            )
                        )
                        entities.append(
                            SceneEntity(
                                timestamp=ts_msg,
                                frame_id=self.base_frame,
                                id=f"target_{side}_tcp",
                                lifetime=entity_lifetime,
                                spheres=[
                                    SpherePrimitive(
                                        pose=Pose(
                                            position=Vector3(x=float(tcp[0]), y=float(tcp[1]), z=float(tcp[2])),
                                            orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
                                        ),
                                        size=Vector3(x=0.020, y=0.020, z=0.020),
                                        color=color,
                                    )
                                ],
                            )
                        )

                if p.chunk_eef_traj_16d is not None:
                    traj_spheres_l = []
                    traj_spheres_r = []
                    for row in p.chunk_eef_traj_16d:
                        _, _, tl = _tcp_from_mount(row[0:7])
                        _, _, tr = _tcp_from_mount(row[8:15])
                        traj_spheres_l.append(
                            SpherePrimitive(
                                pose=Pose(
                                    position=Vector3(x=float(tl[0]), y=float(tl[1]), z=float(tl[2])),
                                    orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
                                ),
                                size=Vector3(x=0.010, y=0.010, z=0.010),
                                color=Color(r=0.2, g=0.95, b=0.35, a=0.6),
                            )
                        )
                        traj_spheres_r.append(
                            SpherePrimitive(
                                pose=Pose(
                                    position=Vector3(x=float(tr[0]), y=float(tr[1]), z=float(tr[2])),
                                    orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
                                ),
                                size=Vector3(x=0.010, y=0.010, z=0.010),
                                color=Color(r=1.0, g=0.75, b=0.1, a=0.6),
                            )
                        )
                    entities.append(
                        SceneEntity(
                            timestamp=ts_msg,
                            frame_id=self.base_frame,
                            id="pred_chunk_left_tcp",
                            lifetime=Duration(sec=1, nsec=500_000_000),
                            spheres=traj_spheres_l,
                        )
                    )
                    entities.append(
                        SceneEntity(
                            timestamp=ts_msg,
                            frame_id=self.base_frame,
                            id="pred_chunk_right_tcp",
                            lifetime=Duration(sec=1, nsec=500_000_000),
                            spheres=traj_spheres_r,
                        )
                    )

                if p.comp_base_force_6d is not None and p.measured_eef_16d is not None:
                    for side, origin, f_vec in (
                        ("left", meas_l_pos, p.comp_base_force_6d[0:3]),
                        ("right", meas_r_pos, p.comp_base_force_6d[3:6]),
                    ):
                        f_norm = float(np.linalg.norm(f_vec))
                        if not math.isfinite(f_norm) or f_norm < 0.5:
                            continue
                        length_m = min(0.35, f_norm * 0.005)
                        qx, qy, qz, qw = quat_from_pos_x_to_vec(f_vec)
                        if self.sustained_force_limit_n > 0 and f_norm > self.sustained_force_limit_n:
                            f_col = Color(r=1.0, g=0.15, b=0.15, a=0.95)
                        elif self.soft_force_limit_n > 0 and f_norm > self.soft_force_limit_n:
                            f_col = Color(r=1.0, g=0.6, b=0.1, a=0.9)
                        else:
                            f_col = Color(r=0.2, g=0.85, b=0.35, a=0.85)
                        entities.append(
                            SceneEntity(
                                timestamp=ts_msg,
                                frame_id=self.base_frame,
                                id=f"wrist_force_{side}",
                                lifetime=entity_lifetime,
                                arrows=[
                                    ArrowPrimitive(
                                        pose=Pose(
                                            position=Vector3(x=float(origin[0]), y=float(origin[1]), z=float(origin[2])),
                                            orientation=Quaternion(x=qx, y=qy, z=qz, w=qw),
                                        ),
                                        shaft_length=float(length_m * 0.78),
                                        shaft_diameter=0.008,
                                        head_length=float(length_m * 0.22),
                                        head_diameter=0.018,
                                        color=f_col,
                                    )
                                ],
                            )
                        )

                if transforms:
                    tf_channel.log(FrameTransforms(transforms=transforms), log_time=ts_ns)
                if entities:
                    scene_channel.log(SceneUpdate(entities=entities), log_time=ts_ns)

                eef_target_channel.log(
                    {
                        "step": int(p.step),
                        "chunk_id": int(p.chunk_id),
                        "measured_left_eef": _vec3_dict(meas_l_pos),
                        "measured_right_eef": _vec3_dict(meas_r_pos),
                        "target_left_eef": _vec3_dict(tgt_l_pos),
                        "target_right_eef": _vec3_dict(tgt_r_pos),
                        "left_eef_err_m": _safe_float(np.linalg.norm(tgt_l_pos - meas_l_pos)),
                        "right_eef_err_m": _safe_float(np.linalg.norm(tgt_r_pos - meas_r_pos)),
                        "ik_max_pos_err_mm": _safe_float(p.ik_max_pos_err_mm),
                        "ik_max_rot_err_deg": _safe_float(p.ik_max_rot_err_deg),
                        "ik_solve_ms": _safe_float(p.ik_solve_ms),
                    },
                    log_time=ts_ns,
                )

                # 3. 16D joint state / target / applied.
                state_msg: dict[str, Any] = {
                    "step": int(p.step),
                    "left_gripper_effort": _safe_float(p.gripper_efforts_lr[0]),
                    "right_gripper_effort": _safe_float(p.gripper_efforts_lr[1]),
                }
                target_msg: dict[str, Any] = {"step": int(p.step)}
                for idx, name in enumerate(STATE_NAMES_16):
                    state_msg[name] = _safe_float(p.measured_16d[idx])
                    target_msg[name] = _safe_float(p.target_16d[idx])
                state_channel.log(state_msg, log_time=ts_ns)
                target_channel.log(target_msg, log_time=ts_ns)

                if p.applied_16d is not None:
                    applied_msg: dict[str, Any] = {"step": int(p.step)}
                    for idx, name in enumerate(STATE_NAMES_16):
                        applied_msg[name] = _safe_float(p.applied_16d[idx])
                    applied_channel.log(applied_msg, log_time=ts_ns)

                # 4. Optional wrist force telemetry.
                if p.raw_force_6d is not None and p.comp_sensor_force_6d is not None and p.comp_base_force_6d is not None and p.asinh_force_6d is not None:
                    force_left_channel.log(
                        {
                            "step": int(p.step),
                            "raw_n": _vec3_norm_dict(p.raw_force_6d[0:3]),
                            "comp_sensor_n": _vec3_norm_dict(p.comp_sensor_force_6d[0:3]),
                            "comp_base_n": _vec3_norm_dict(p.comp_base_force_6d[0:3]),
                            "asinh": _vec3_dict(p.asinh_force_6d[0:3]),
                            "tare_count": int(p.tare_counts_lr[0]),
                        },
                        log_time=ts_ns,
                    )
                    force_right_channel.log(
                        {
                            "step": int(p.step),
                            "raw_n": _vec3_norm_dict(p.raw_force_6d[3:6]),
                            "comp_sensor_n": _vec3_norm_dict(p.comp_sensor_force_6d[3:6]),
                            "comp_base_n": _vec3_norm_dict(p.comp_base_force_6d[3:6]),
                            "asinh": _vec3_dict(p.asinh_force_6d[3:6]),
                            "tare_count": int(p.tare_counts_lr[1]),
                        },
                        log_time=ts_ns,
                    )

                # 5. Safety diagnostics.
                res = p.safety_result
                if res is not None:
                    safety_msg = {
                        "step": int(p.step),
                        "dry_run": bool(p.dry_run),
                        "phase": str(res.phase),
                        "gripper_mode": str(p.gripper_mode),
                        "send_left_gripper": bool(res.send_left_gripper),
                        "send_right_gripper": bool(res.send_right_gripper),
                        "gripper_hold_left": bool(res.left_gripper_plan and res.left_gripper_plan.stall_hold_active),
                        "gripper_hold_right": bool(res.right_gripper_plan and res.right_gripper_plan.stall_hold_active),
                        "max_target_gap_rad": _safe_float(res.max_target_gap_rad),
                        "max_cmd_delta_rad": _safe_float(res.max_cmd_delta_rad),
                        "max_tracking_lead_rad": _safe_float(res.max_tracking_lead_rad),
                        "hit_soft_limit": bool(res.hit_soft_limit),
                        "hit_velocity_limit": bool(res.hit_velocity_limit),
                        "hit_tracking_lead_clamp": bool(res.hit_tracking_lead_clamp),
                        "consecutive_lead_clamps": int(res.consecutive_lead_clamps),
                        "hit_soft_force_limit": bool(res.hit_soft_force_limit),
                        "left_force_norm_n": _safe_float(res.left_force_norm_n),
                        "right_force_norm_n": _safe_float(res.right_force_norm_n),
                        "safety_violation": str(p.safety_violation),
                    }
                else:
                    safety_msg = {
                        "step": int(p.step),
                        "dry_run": bool(p.dry_run),
                        "phase": "safety_violation",
                        "gripper_mode": str(p.gripper_mode),
                        "send_left_gripper": False,
                        "send_right_gripper": False,
                        "gripper_hold_left": False,
                        "gripper_hold_right": False,
                        "max_target_gap_rad": 0.0,
                        "max_cmd_delta_rad": 0.0,
                        "max_tracking_lead_rad": 0.0,
                        "hit_soft_limit": False,
                        "hit_velocity_limit": False,
                        "hit_tracking_lead_clamp": False,
                        "consecutive_lead_clamps": 0,
                        "hit_soft_force_limit": False,
                        "left_force_norm_n": 0.0,
                        "right_force_norm_n": 0.0,
                        "safety_violation": str(p.safety_violation),
                    }
                safety_channel.log(safety_msg, log_time=ts_ns)
                self._written_frames += 1
        except BaseException as exc:
            self._writer_error = exc
            logger.exception("[GalbotUnitasMcapRecorder] Writer thread crashed")
        finally:
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    logger.exception("[GalbotUnitasMcapRecorder] Failed to close MCAP file cleanly")
