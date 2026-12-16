"""Configuration and hardware constants for the Galbot G1 UNITAS client."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

LEFT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"left_arm_joint{i}" for i in range(1, 8))
RIGHT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"right_arm_joint{i}" for i in range(1, 8))
ARM_JOINT_NAMES_14: tuple[str, ...] = LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES
HEAD_JOINT_NAMES: tuple[str, ...] = ("head_joint1", "head_joint2")
LEG_JOINT_NAMES: tuple[str, ...] = tuple(f"leg_joint{i}" for i in range(1, 6))

# Canonical UNITAS Galbot camera names (matching unitas.inference.robots.galbot.GALBOT_CAMERA_LAYOUT).
UNITAS_CAMERA_NAMES: tuple[str, str, str] = ("head_camera", "left_camera", "right_camera")

# Default 16D joint/gripper vector layout:
# [left_arm_joint1..7, left_arm_gripper, right_arm_joint1..7, right_arm_gripper]
STATE_NAMES_16: tuple[str, ...] = (
    *LEFT_ARM_JOINT_NAMES,
    "left_arm_gripper",
    *RIGHT_ARM_JOINT_NAMES,
    "right_arm_gripper",
)

# Exact dual-arm joint limits (rad) from galbot_one_golf.urdf (mirror-asymmetric on j4 and j6).
DEFAULT_URDF_ARM_LIMITS: tuple[tuple[float, float], ...] = (
    (-3.00432619, 3.00432619),  # left_arm_joint1
    (-1.608062789, 1.608062789),  # left_arm_joint2
    (-2.916972222, 2.916972222),  # left_arm_joint3
    (-2.5679938779914946, 1.869862177),  # left_arm_joint4
    (-2.916972222, 2.916972222),  # left_arm_joint5
    (-0.8226646259971648, 0.7353981633974483),  # left_arm_joint6
    (-1.538202778, 1.538202778),  # left_arm_joint7
    (-3.00432619, 3.00432619),  # right_arm_joint1
    (-1.608062789, 1.608062789),  # right_arm_joint2
    (-2.916972222, 2.916972222),  # right_arm_joint3
    (-1.869862177, 2.5679938779914946),  # right_arm_joint4
    (-2.916972222, 2.916972222),  # right_arm_joint5
    (-0.7353981633974483, 0.8226646259971648),  # right_arm_joint6
    (-1.538202778, 1.538202778),  # right_arm_joint7
)

# Standard Galbot G1 starting pose (aligned with tools/set_start_pose.py & DEFAULT_BASE_LINK_FROM_MODEL).
DEFAULT_START_POSE_LEFT_ARM: tuple[float, ...] = (
    1.5203,
    -0.6245,
    -0.9635,
    -1.5254,
    -0.7034,
    -0.1852,
    1.3015,
)
DEFAULT_START_POSE_RIGHT_ARM: tuple[float, ...] = (
    -1.5203,
    0.6245,
    0.9635,
    1.5254,
    0.7034,
    0.1852,
    -1.3015,
)
DEFAULT_START_POSE_HEAD: tuple[float, float] = (-0.0006, 0.4936)
DEFAULT_START_POSE_LEG: tuple[float, ...] = (0.7068, 1.9138, 1.3607, -0.0002, 0.0)
DEFAULT_START_POSE_GRIPPER_M: float = 0.10

# On-robot factory-calibrated URDF search order (matches live GalbotSDK TF to <0.05 mm).
DEFAULT_URDF_CANDIDATES: tuple[str, ...] = (
    "/data/galbot/config/galbot_description/galbot_one_golf_description/galbot_one_golf_cali_user.urdf",
    "/data/galbot/config/galbot_description/galbot_one_golf_description/galbot_one_golf_cali.urdf",
    "/data/galbot/config/galbot_description/galbot_one_golf_description/galbot_one_golf.urdf",
    "/home/galbot/jiangxirui/galbot_one_golf_description/urdf/galbot_one_golf.urdf",
)

# Optional default FT calibration path for hardware wrist-force overload protection.
DEFAULT_FT_CALIBRATION_CANDIDATES: tuple[str, ...] = (
    "/home/galbot/jiangxirui/lerobot-fork/configs/ft_calibration_parcel_sorting.json",
)


def resolve_urdf_path(explicit_path: str | Path | None = None) -> Path:
    """Resolve the Galbot G1 URDF path, preferring on-robot factory-calibrated URDFs."""
    if explicit_path is not None and str(explicit_path).strip():
        candidate = Path(explicit_path).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"Configured URDF file not found: {explicit_path}")

    repo_relative = (
        Path(__file__).resolve().parents[5]
        / "galbot_one_golf_description"
        / "urdf"
        / "galbot_one_golf.urdf"
    )
    for raw in (*DEFAULT_URDF_CANDIDATES, str(repo_relative)):
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        "Could not locate a Galbot G1 URDF file. Checked: "
        + ", ".join(DEFAULT_URDF_CANDIDATES)
        + ". Pass --urdf /path/to/galbot_one_golf_cali_user.urdf."
    )


def resolve_optional_ft_calibration_path(explicit_path: str | Path | None = None) -> Path | None:
    """Resolve optional FT gravity-compensation JSON, returning None if unavailable."""
    if explicit_path is not None and str(explicit_path).strip():
        candidate = Path(explicit_path).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"Configured FT calibration file not found: {explicit_path}")

    for raw in DEFAULT_FT_CALIBRATION_CANDIDATES:
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            return candidate.resolve()
    return None


@dataclass
class GalbotClientConfig:
    """Complete configuration for the Galbot G1 UNITAS real-robot inference client."""

    # UNITAS HTTP server connection.
    host: str = "127.0.0.1"
    port: int = 8000
    domain: str = "galbot"
    instruction: str = "grasp the package"
    http_timeout_s: float = 30.0
    image_size: int = 224
    send_depth: bool = False
    warmup_infer: bool = True

    # Execution & safety mode.
    dry_run: bool = False
    mock: bool = False
    duration_s: float = 0.0  # 0 = run until Ctrl-C
    max_steps: int = 0  # 0 = unlimited ticks (unless duration_s > 0)

    # Camera selection & TF frames.
    head_camera: Literal["left", "right"] = "left"
    base_frame: str = "base_link"
    left_arm_base_frame: str = "left_arm_base_link"
    right_arm_base_frame: str = "right_arm_base_link"
    left_eef_frame: str = "left_arm_end_effector_mount_link"
    right_eef_frame: str = "right_arm_end_effector_mount_link"
    tf_timeout_ms: int = 100
    active_arms: Literal["both", "left", "right"] = "both"

    # Execution loop timing & async chunking.
    execution_mode: Literal["async", "sync"] = "async"
    control_fps: float = 30.0
    model_fps: float = 15.0  # Overridden automatically from server /health temporal_spec if present.
    refetch_below_ticks: int = 16  # At 30 Hz, 40-tick chunk -> refetch when <=16 ticks (0.53s) remain.
    min_exec_ticks_before_refetch: int = 14  # Minimum ticks (~0.47s) to execute/settle current chunk before refetching (prevents period-2 ping-pong).
    blend_ticks: int = 4  # Cosine handover blend between old queue tail and new time-aligned chunk.
    sync_execute_steps: int = 15  # Model steps (15 Hz) executed per chunk in --sync mode (30 ticks = 1.0s).
    sync_settle_max_s: float = 0.25  # Max pre-fetch wait for in-flight gripper motion to settle in --sync mode.
    sync_settle_gripper_tol_m: float = 0.003  # Gripper error threshold below which --sync skips settling wait.
    sync_settle_poll_s: float = 0.015  # Poll interval during --sync pre-fetch gripper settling.
    sync_freeze_gripper_on_fetch: bool = True  # Hold gripper at measured width before blocking --sync /act call if still mid-stroke.
    infer_timeout_s: float = 15.0  # Background inference watchdog timeout.
    time_from_start_s: float = 0.0

    # Local 7-DoF URDF Inverse Kinematics.
    urdf_path: str | None = None
    ik_use_live_arm_base_tf: bool = True
    ik_max_iters: int = 30
    ik_pos_tol_m: float = 5e-4
    ik_rot_tol_rad: float = 2e-3
    ik_rot_weight: float = 0.5
    ik_damping: float = 0.03
    ik_nullspace_gain: float = 0.05
    ik_max_step_rad: float = 0.25
    ik_max_pos_err_m: float = 0.03
    ik_max_rot_err_rad: float = 0.25
    ik_max_joint_jump_rad: float = 0.45

    # Sensor initialization & runtime drop protection.
    sdk_init_wait_s: float = 1.0
    sensor_warmup_timeout_s: float = 15.0
    max_consecutive_sensor_failures: int = 5

    # Startup sequence (active only when dry_run=False and mock=False).
    reset_start_pose: bool = True
    skip_leg_reset: bool = False
    confirm_before_motion: bool = True
    start_pose_arm_speed_rad_s: float = 0.15
    start_pose_leg_speed_rad_s: float = 0.20
    start_pose_timeout_s: float = 45.0
    start_pose_settle_arm_s: float = 1.0
    start_pose_settle_leg_s: float = 2.0
    start_pose_left_arm: list[float] = field(default_factory=lambda: list(DEFAULT_START_POSE_LEFT_ARM))
    start_pose_right_arm: list[float] = field(default_factory=lambda: list(DEFAULT_START_POSE_RIGHT_ARM))
    start_pose_head: list[float] = field(default_factory=lambda: list(DEFAULT_START_POSE_HEAD))
    start_pose_leg: list[float] = field(default_factory=lambda: list(DEFAULT_START_POSE_LEG))
    start_pose_gripper_m: float = DEFAULT_START_POSE_GRIPPER_M

    # Gripper streaming control + stall-hold guard (carrying over proven Galbot G1 settings).
    gripper_control_mode: Literal["joint", "command"] = "joint"
    gripper_min_m: float = 0.0
    gripper_max_m: float = 0.10
    gripper_velocity_mps: float = 0.15
    gripper_joint_effort: float = 25.0
    gripper_effort_n: float = 30.0
    gripper_deadband_m: float = 0.002
    gripper_hold_on_stall: bool = True
    gripper_hold_gap_m: float = 0.005
    gripper_hold_exit_m: float = 0.003
    gripper_hold_margin_m: float = 0.001
    gripper_hold_plateau_m: float = 0.0008
    gripper_hold_max_entry_m: float = 0.090
    gripper_hold_window: int = 12
    gripper_hold_effort: float = 4.0
    gripper_hold_velocity_mps: float = 0.05
    gripper_hold_relax_m: float = 0.0  # G1 gripper effort reads constant 100.0 even when unloaded.
    gripper_hold_relax_effort: float = 90.0
    gripper_hold_quiet_ticks: int = 9

    # Multi-layer arm motion safety guardrails.
    soft_limit_margin_rad: float = 0.01
    auto_approach_enabled: bool = True
    auto_approach_speed_rad_s: float = 0.25
    auto_approach_done_tol_rad: float = 0.03
    max_joint_delta_rad: float = 0.05
    soft_tracking_lead_rad: float = 0.20
    hard_tracking_lead_rad: float = 0.35
    max_consecutive_tracking_clamps: int = 15
    max_excursion_rad: float = 3.0

    # Optional hardware wrist-force overload protection (independent of UNITAS policy inputs).
    force_guard_enabled: bool = True
    ft_calibration_path: str | None = None
    force_asinh_scale_n: float = 5.0
    force_causal_tare_frames: int = 10
    soft_force_limit_n: float = 35.0
    force_soft_step_scale: float = 0.25
    sustained_force_limit_n: float = 55.0
    max_consecutive_force_violations: int = 5
    hard_force_limit_n: float = 80.0

    # Unified logging (single log_dir; JSONL on by default; Foxglove MCAP optional).
    log_every_n_steps: int = 15
    log_dir: str | None = "logs"
    log_name_prefix: str = "unitas_galbot"
    log_add_timestamp: bool = True
    record_jsonl: bool = True
    record_mcap: bool = False
    mcap_image_mode: Literal["raw", "model_input", "both"] = "raw"
    mcap_jpeg_quality: int = 85
    mcap_queue_maxsize: int = 120

    def __post_init__(self) -> None:
        if self.port <= 0 or self.port > 65535:
            raise ValueError(f"Invalid server port: {self.port}")
        if self.image_size <= 0:
            raise ValueError(f"image_size must be > 0, got {self.image_size}")
        if self.head_camera not in {"left", "right"}:
            raise ValueError(f"head_camera must be 'left' or 'right', got {self.head_camera!r}")
        if self.active_arms not in {"both", "left", "right"}:
            raise ValueError(f"active_arms must be 'both', 'left', or 'right', got {self.active_arms!r}")
        if self.execution_mode not in {"async", "sync"}:
            raise ValueError(f"execution_mode must be 'async' or 'sync', got {self.execution_mode!r}")
        if self.control_fps <= 0.0 or self.model_fps <= 0.0:
            raise ValueError(f"control_fps ({self.control_fps}) and model_fps ({self.model_fps}) must be > 0")
        if self.refetch_below_ticks < 0:
            raise ValueError(f"refetch_below_ticks must be >= 0, got {self.refetch_below_ticks}")
        if self.min_exec_ticks_before_refetch < 0:
            raise ValueError(
                f"min_exec_ticks_before_refetch must be >= 0, got {self.min_exec_ticks_before_refetch}"
            )
        if self.blend_ticks < 0:
            raise ValueError(f"blend_ticks must be >= 0, got {self.blend_ticks}")
        if self.sync_execute_steps <= 0:
            raise ValueError(f"sync_execute_steps must be > 0, got {self.sync_execute_steps}")
        if self.sync_settle_max_s < 0.0:
            raise ValueError(f"sync_settle_max_s must be >= 0, got {self.sync_settle_max_s}")
        if self.sync_settle_gripper_tol_m < 0.0:
            raise ValueError(
                f"sync_settle_gripper_tol_m must be >= 0, got {self.sync_settle_gripper_tol_m}"
            )
        if self.sync_settle_poll_s <= 0.0:
            raise ValueError(f"sync_settle_poll_s must be > 0, got {self.sync_settle_poll_s}")
        if self.gripper_joint_effort <= 0.0:
            raise ValueError(f"gripper_joint_effort must be > 0, got {self.gripper_joint_effort}")
        if self.infer_timeout_s <= 0.0 or self.http_timeout_s <= 0.0:
            raise ValueError("HTTP and inference timeouts must be > 0")
        if self.duration_s < 0.0 or self.max_steps < 0:
            raise ValueError("duration_s and max_steps must be >= 0")
        if self.gripper_control_mode not in {"joint", "command"}:
            raise ValueError(
                f"gripper_control_mode must be 'joint' or 'command', got {self.gripper_control_mode!r}"
            )
        if not (0.0 <= self.gripper_min_m < self.gripper_max_m):
            raise ValueError(f"Invalid gripper range: [{self.gripper_min_m}, {self.gripper_max_m}]")
        if self.soft_limit_margin_rad < 0.0:
            raise ValueError(f"soft_limit_margin_rad must be >= 0, got {self.soft_limit_margin_rad}")
        if self.max_joint_delta_rad <= 0.0:
            raise ValueError(f"max_joint_delta_rad must be > 0, got {self.max_joint_delta_rad}")
        if self.hard_tracking_lead_rad < self.soft_tracking_lead_rad:
            raise ValueError("hard_tracking_lead_rad must be >= soft_tracking_lead_rad")
        if self.ik_max_iters <= 0 or self.ik_damping <= 0.0 or self.ik_max_step_rad <= 0.0:
            raise ValueError("IK solver parameters must be positive")
        if self.log_dir is not None and isinstance(self.log_dir, str) and not self.log_dir.strip():
            self.log_dir = None
        if not self.log_name_prefix or not self.log_name_prefix.strip():
            raise ValueError("log_name_prefix must be non-empty")
        if self.mcap_image_mode not in {"raw", "model_input", "both"}:
            raise ValueError(f"Invalid mcap_image_mode: {self.mcap_image_mode!r}")
        if not (1 <= self.mcap_jpeg_quality <= 100):
            raise ValueError(f"mcap_jpeg_quality must be in [1, 100], got {self.mcap_jpeg_quality}")
        if self.mcap_queue_maxsize <= 0:
            raise ValueError(f"mcap_queue_maxsize must be > 0, got {self.mcap_queue_maxsize}")
        if len(self.start_pose_left_arm) != 7 or len(self.start_pose_right_arm) != 7:
            raise ValueError("start_pose_left_arm and start_pose_right_arm must have 7 joints each")
        if len(self.start_pose_head) != 2 or len(self.start_pose_leg) != 5:
            raise ValueError("start_pose_head must have 2 joints and start_pose_leg must have 5 joints")

    @property
    def left_arm_enabled(self) -> bool:
        return self.active_arms in {"both", "left"}

    @property
    def right_arm_enabled(self) -> bool:
        return self.active_arms in {"both", "right"}
