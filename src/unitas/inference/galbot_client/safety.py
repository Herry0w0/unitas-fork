"""Tiered safety guardrails, gripper stall-hold, causal wrist-force filter, and log path helpers."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .config import DEFAULT_URDF_ARM_LIMITS, GalbotClientConfig

# Indices inside the 16D [left_arm(7), left_gripper(1), right_arm(7), right_gripper(1)] vector.
ARM_INDICES_14: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14)
LEFT_GRIPPER_INDEX: int = 7
RIGHT_GRIPPER_INDEX: int = 15


class SafetyViolationError(RuntimeError):
    """Raised when a hard safety guardrail trips and immediate trajectory stop is required."""


def extract_arm_14(state_or_action_16d: np.ndarray) -> np.ndarray:
    arr = np.asarray(state_or_action_16d, dtype=np.float64).reshape(16)
    return arr[list(ARM_INDICES_14)].copy()


def assemble_16d(arm_14: np.ndarray, left_gripper_m: float, right_gripper_m: float) -> np.ndarray:
    arm = np.asarray(arm_14, dtype=np.float32).reshape(14)
    out = np.empty(16, dtype=np.float32)
    out[0:7] = arm[0:7]
    out[LEFT_GRIPPER_INDEX] = float(left_gripper_m)
    out[8:15] = arm[7:14]
    out[RIGHT_GRIPPER_INDEX] = float(right_gripper_m)
    return out


def _sanitize_filename_token(token: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", token.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return cleaned or "rollout"


def build_rollout_log_paths(
    config: GalbotClientConfig,
    *,
    now: datetime | None = None,
) -> tuple[Path | None, Path | None]:
    """Generate collision-free ``(jsonl_path, mcap_path)`` under ``config.log_dir``.

    - Default (``log_add_timestamp=True``): both JSONL and MCAP share the exact same stem
      ``<log_name_prefix>_<dryrun|live>_<YYYYMMDD_HHMMSS>[_<NN>].{jsonl,mcap}``.
    - When ``log_add_timestamp=False``: JSONL omits the timestamp while MCAP always appends
      a timestamp so prior MCAP recordings are never overwritten.
    """
    if not config.log_dir or (not config.record_jsonl and not config.record_mcap):
        return None, None

    out_dir = Path(config.log_dir).expanduser()
    prefix = _sanitize_filename_token(config.log_name_prefix)
    if config.mock:
        mode_tag = "mock"
    elif config.dry_run:
        mode_tag = "dryrun"
    else:
        mode_tag = "live"
    dt = datetime.now().astimezone() if now is None else now
    ts_str = dt.strftime("%Y%m%d_%H%M%S")

    if config.log_add_timestamp:
        base_stem = f"{prefix}_{mode_tag}_{ts_str}"

        def _pair(stem: str) -> tuple[Path | None, Path | None]:
            return (
                (out_dir / f"{stem}.jsonl") if config.record_jsonl else None,
                (out_dir / f"{stem}.mcap") if config.record_mcap else None,
            )

        jsonl_path, mcap_path = _pair(base_stem)
        suffix = 1
        while (jsonl_path is not None and jsonl_path.exists()) or (
            mcap_path is not None and mcap_path.exists()
        ):
            jsonl_path, mcap_path = _pair(f"{base_stem}_{suffix:02d}")
            suffix += 1
        return jsonl_path, mcap_path

    jsonl_path = (out_dir / f"{prefix}_{mode_tag}.jsonl") if config.record_jsonl else None
    mcap_path: Path | None = None
    if config.record_mcap:
        mcap_stem = f"{prefix}_{mode_tag}_{ts_str}"
        mcap_path = out_dir / f"{mcap_stem}.mcap"
        suffix = 1
        while mcap_path.exists():
            mcap_path = out_dir / f"{mcap_stem}_{suffix:02d}.mcap"
            suffix += 1
    return jsonl_path, mcap_path


class _SingleArmCausalForceFilter:
    """Strictly causal SO(3) gravity compensation and initial open-gripper tare for one wrist FT sensor."""

    def __init__(
        self,
        calib: Mapping[str, Any],
        *,
        asinh_scale_n: float = 5.0,
        causal_tare_frames: int = 10,
    ) -> None:
        self.R_se = np.asarray(calib.get("R_sensor_eef", np.eye(3, dtype=np.float64)), dtype=np.float64).reshape(
            3, 3
        )
        self.mg = float(calib.get("mg_n", 0.0))
        self.b_global = np.asarray(calib.get("bias_xyz", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        self.calib_mode = str(calib.get("mode", "none"))
        self.asinh_scale_n = float(asinh_scale_n)
        self.causal_tare_frames = max(0, int(causal_tare_frames))
        self.reset()

    def reset(self) -> None:
        self._step_idx = 0
        self._prev_q: np.ndarray | None = None
        self._sum_s = np.zeros(3, dtype=np.float64)
        self._cnt_s = 0

    @property
    def tare_count(self) -> int:
        return self._cnt_s

    def step(
        self,
        raw_force_3d: np.ndarray,
        arm_q_7d: np.ndarray,
        gripper_m: float,
        rot_base_eef: np.ndarray,
        *,
        valid_tf: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(comp_sensor_n[3], comp_base_n[3], asinh_force[3])``."""
        f_raw = np.asarray(raw_force_3d, dtype=np.float64).reshape(3)
        q = np.asarray(arm_q_7d, dtype=np.float64).reshape(7)
        grip = float(gripper_m)
        r_be = np.asarray(rot_base_eef, dtype=np.float64).reshape(3, 3)

        frame_ok = bool(valid_tf) and bool(np.all(np.isfinite(f_raw))) and bool(np.all(np.isfinite(r_be)))
        r_vec = np.zeros(3, dtype=np.float64)
        if frame_ok:
            g_eef = -r_be[2, :]
            g_sensor = self.mg * (g_eef @ self.R_se.T)
            r_vec = f_raw - g_sensor

        if self._step_idx < self.causal_tare_frames and frame_ok:
            if self._step_idx == 0:
                motion_ok = True
            else:
                motion_ok = (
                    self._prev_q is not None
                    and bool(np.all(np.isfinite(q)))
                    and bool(np.all(np.isfinite(self._prev_q)))
                    and float(np.max(np.abs(q - self._prev_q))) < 0.015
                )
            gripper_ok = bool(np.isfinite(grip)) and grip > 0.085
            bias_ok = not (
                self.calib_mode != "none" and float(np.linalg.norm(r_vec - self.b_global)) > 10.0
            )
            if motion_ok and gripper_ok and bias_ok:
                self._sum_s += r_vec
                self._cnt_s += 1

        if frame_ok:
            bias = (self._sum_s / self._cnt_s) if self._cnt_s > 0 else self.b_global
            f_net_sensor = r_vec - bias
            f_net_base = r_be @ (self.R_se.T @ f_net_sensor)
        else:
            f_net_sensor = np.zeros(3, dtype=np.float64)
            f_net_base = np.zeros(3, dtype=np.float64)

        self._prev_q = q.copy()
        self._step_idx += 1
        f_asinh = np.arcsinh(f_net_sensor / self.asinh_scale_n)
        return f_net_sensor, f_net_base, f_asinh


class CausalWristForceFilter:
    """Dual-wrist gravity-compensated force estimator for hardware collision protection."""

    def __init__(
        self,
        ft_calibration: Mapping[str, Any],
        *,
        asinh_scale_n: float = 5.0,
        causal_tare_frames: int = 10,
    ) -> None:
        self.left = _SingleArmCausalForceFilter(
            ft_calibration["left_arm"],
            asinh_scale_n=asinh_scale_n,
            causal_tare_frames=causal_tare_frames,
        )
        self.right = _SingleArmCausalForceFilter(
            ft_calibration["right_arm"],
            asinh_scale_n=asinh_scale_n,
            causal_tare_frames=causal_tare_frames,
        )

    @classmethod
    def from_json(
        cls,
        calib_path: str | Path,
        *,
        asinh_scale_n: float = 5.0,
        causal_tare_frames: int = 10,
    ) -> CausalWristForceFilter:
        data = json.loads(Path(calib_path).read_text(encoding="utf-8"))
        return cls(data, asinh_scale_n=asinh_scale_n, causal_tare_frames=causal_tare_frames)

    def reset(self) -> None:
        self.left.reset()
        self.right.reset()

    def step(
        self,
        state_16d: np.ndarray,
        raw_force_6d: np.ndarray,
        rot_base_left_eef: np.ndarray,
        rot_base_right_eef: np.ndarray,
        *,
        valid_tf: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
        """Return ``(comp_sensor_6d, comp_base_6d, asinh_6d, (norm_left_n, norm_right_n))``."""
        s16 = np.asarray(state_16d, dtype=np.float64).reshape(16)
        f6 = np.asarray(raw_force_6d, dtype=np.float64).reshape(6)
        ls, lb, la = self.left.step(f6[0:3], s16[0:7], float(s16[7]), rot_base_left_eef, valid_tf=valid_tf)
        rs, rb, ra = self.right.step(f6[3:6], s16[8:15], float(s16[15]), rot_base_right_eef, valid_tf=valid_tf)
        comp_sensor = np.concatenate([ls, rs], axis=0)
        comp_base = np.concatenate([lb, rb], axis=0)
        asinh_6d = np.concatenate([la, ra], axis=0)
        norms = (float(np.linalg.norm(ls)), float(np.linalg.norm(rs)))
        return comp_sensor, comp_base, asinh_6d, norms


@dataclass
class _GripperSideStallState:
    active: bool = False
    hist: list[tuple[float, bool]] = field(default_factory=list)
    hold_target_m: float | None = None
    floor_m: float | None = None
    high_effort_ticks: int = 0
    quiet_ticks: int = 0

    def copy(self) -> _GripperSideStallState:
        return _GripperSideStallState(
            active=self.active,
            hist=list(self.hist),
            hold_target_m=self.hold_target_m,
            floor_m=self.floor_m,
            high_effort_ticks=self.high_effort_ticks,
            quiet_ticks=self.quiet_ticks,
        )


@dataclass(frozen=True)
class GripperCommandPlan:
    width_m: float
    velocity_mps: float
    effort: float
    should_send: bool
    stall_hold_active: bool = False
    quiet_skipped: bool = False


class GripperStallHoldGuard:
    """Transactional stall-hold guard for ``set_joint_commands`` streaming gripper control."""

    def __init__(self, config: GalbotClientConfig) -> None:
        self.config = config
        self._states: dict[str, _GripperSideStallState] = {}
        self.reset()

    def reset(self) -> None:
        self._states = {
            "left": _GripperSideStallState(),
            "right": _GripperSideStallState(),
        }

    def evaluate_side(
        self,
        side: Literal["left", "right"],
        target_m: float,
        measured_m: float,
        effort_meas: float = 0.0,
    ) -> tuple[GripperCommandPlan, _GripperSideStallState]:
        cfg = self.config
        st = self._states[side].copy()
        w = float(np.clip(target_m, cfg.gripper_min_m, cfg.gripper_max_m))
        phys = float(measured_m)
        eff_val = float(effort_meas) if math.isfinite(effort_meas) else 0.0

        if not cfg.gripper_hold_on_stall:
            plan = GripperCommandPlan(
                width_m=w,
                velocity_mps=float(cfg.gripper_velocity_mps),
                effort=float(cfg.gripper_joint_effort),
                should_send=True,
                stall_hold_active=False,
                quiet_skipped=False,
            )
            return plan, st

        window = max(2, int(cfg.gripper_hold_window))
        st.hist.append((phys, w <= phys - cfg.gripper_hold_gap_m))
        if len(st.hist) > window:
            del st.hist[:-window]

        plateau = (
            len(st.hist) >= window
            and (max(p for p, _ in st.hist) - min(p for p, _ in st.hist)) <= cfg.gripper_hold_plateau_m
        )
        deep_all = all(is_deep for _, is_deep in st.hist)

        if st.active:
            max_exit_m = max(cfg.gripper_min_m, cfg.gripper_max_m - min(cfg.gripper_hold_exit_m, 0.002))
            exit_thresh_m = min(max_exit_m, phys + cfg.gripper_hold_exit_m)
            if w >= exit_thresh_m:
                st.active = False
                st.hist.clear()
                st.hold_target_m = None
                st.floor_m = None
                st.high_effort_ticks = 0
                st.quiet_ticks = 0
        elif plateau and deep_all and phys <= cfg.gripper_hold_max_entry_m:
            st.active = True
            st.hold_target_m = max(cfg.gripper_min_m, phys - cfg.gripper_hold_margin_m)
            st.floor_m = phys
            st.high_effort_ticks = 0
            st.quiet_ticks = 0

        if st.active:
            assert st.hold_target_m is not None
            if cfg.gripper_hold_relax_m > 0.0 and st.floor_m is not None:
                if eff_val >= cfg.gripper_hold_relax_effort:
                    st.high_effort_ticks += 1
                else:
                    st.high_effort_ticks = 0
                if st.high_effort_ticks >= 6 and st.hold_target_m < st.floor_m - 1e-6:
                    st.hold_target_m = min(st.floor_m, st.hold_target_m + cfg.gripper_hold_relax_m)
                    st.high_effort_ticks = 0
                    st.quiet_ticks = 0

            w_sent = float(st.hold_target_m)
            eff_sent = (
                float(cfg.gripper_hold_effort)
                if cfg.gripper_hold_effort > 0.0
                else float(cfg.gripper_joint_effort)
            )
            vel_sent = (
                min(float(cfg.gripper_hold_velocity_mps), float(cfg.gripper_velocity_mps))
                if cfg.gripper_hold_velocity_mps > 0.0
                else float(cfg.gripper_velocity_mps)
            )
            quiet_skipped = False
            if cfg.gripper_hold_quiet_ticks > 0:
                if st.quiet_ticks >= cfg.gripper_hold_quiet_ticks:
                    quiet_skipped = True
                else:
                    st.quiet_ticks += 1
            plan = GripperCommandPlan(
                width_m=w_sent,
                velocity_mps=vel_sent,
                effort=eff_sent,
                should_send=not quiet_skipped,
                stall_hold_active=True,
                quiet_skipped=quiet_skipped,
            )
            return plan, st

        plan = GripperCommandPlan(
            width_m=w,
            velocity_mps=float(cfg.gripper_velocity_mps),
            effort=float(cfg.gripper_joint_effort),
            should_send=True,
            stall_hold_active=False,
            quiet_skipped=False,
        )
        return plan, st

    def commit_side(self, side: Literal["left", "right"], next_state: _GripperSideStallState) -> None:
        self._states[side] = next_state


@dataclass(frozen=True)
class SafetyFilterResult:
    arm_cmd_14: np.ndarray  # float32[14]
    left_gripper_m: float
    right_gripper_m: float
    send_left_gripper: bool
    send_right_gripper: bool
    phase: Literal["auto_approach", "closed_loop", "hold", "dry_run"]
    max_target_gap_rad: float
    max_cmd_delta_rad: float
    max_tracking_lead_rad: float
    hit_soft_limit: bool
    hit_velocity_limit: bool
    hit_tracking_lead_clamp: bool
    consecutive_lead_clamps: int
    left_force_norm_n: float = 0.0
    right_force_norm_n: float = 0.0
    hit_soft_force_limit: bool = False
    consecutive_force_violations: int = 0
    left_gripper_plan: GripperCommandPlan | None = None
    right_gripper_plan: GripperCommandPlan | None = None
    _pending_left_stall: _GripperSideStallState | None = field(default=None, repr=False, compare=False)
    _pending_right_stall: _GripperSideStallState | None = field(default=None, repr=False, compare=False)


class GalbotSafetyGuard:
    """Tiered motion, force, and gripper safety guardrails for 30 Hz Galbot G1 control."""

    def __init__(
        self,
        config: GalbotClientConfig,
        urdf_arm_limits: Sequence[tuple[float, float]] = DEFAULT_URDF_ARM_LIMITS,
    ) -> None:
        if len(urdf_arm_limits) != 14:
            raise ValueError(f"Expected 14 URDF arm joint limits, got {len(urdf_arm_limits)}")
        self.config = config
        margin = float(config.soft_limit_margin_rad)
        lower = np.array([lo + margin for lo, _ in urdf_arm_limits], dtype=np.float64)
        upper = np.array([hi - margin for _, hi in urdf_arm_limits], dtype=np.float64)
        if np.any(lower >= upper):
            raise ValueError(f"soft_limit_margin_rad={margin} collapses URDF joint limits")
        self.soft_lower_14 = lower
        self.soft_upper_14 = upper
        self._auto_approach_step_rad = min(
            float(config.auto_approach_speed_rad_s) / float(config.control_fps),
            float(config.max_joint_delta_rad),
        )
        self._gripper_stall_guard = GripperStallHoldGuard(config)
        self.reset()

    def reset(self) -> None:
        self._last_cmd_arm: np.ndarray | None = None
        self._initial_arm: np.ndarray | None = None
        self._last_sent_left_gripper: float | None = None
        self._last_sent_right_gripper: float | None = None
        self._phase: Literal["auto_approach", "closed_loop"] = (
            "auto_approach" if self.config.auto_approach_enabled else "closed_loop"
        )
        self._consecutive_lead_clamps: int = 0
        self._consecutive_force_violations: int = 0
        self._gripper_stall_guard.reset()

    @property
    def last_cmd_arm(self) -> np.ndarray | None:
        return None if self._last_cmd_arm is None else self._last_cmd_arm.copy()

    @property
    def last_sent_grippers_lr(self) -> tuple[float | None, float | None]:
        return (self._last_sent_left_gripper, self._last_sent_right_gripper)

    def sync_sent_grippers(self, left_m: float | None = None, right_m: float | None = None) -> None:
        """Record an out-of-band gripper hold command (e.g. --sync pre-fetch freeze)."""
        if left_m is not None:
            self._last_sent_left_gripper = float(left_m)
        if right_m is not None:
            self._last_sent_right_gripper = float(right_m)

    def hold_target(self, measured_16d: np.ndarray) -> np.ndarray:
        """Return safe 14D arm hold target without driving arms if already near a joint limit."""
        if self._last_cmd_arm is not None:
            return self._last_cmd_arm.astype(np.float32, copy=True)
        meas_arm = extract_arm_14(measured_16d)
        if not np.all(np.isfinite(meas_arm)):
            raise SafetyViolationError("Cannot compute hold target from non-finite measured arm positions")
        return meas_arm.astype(np.float32, copy=True)

    def _plan_grippers(
        self,
        left_grip_m: float,
        right_grip_m: float,
        measured_16d: np.ndarray,
        gripper_efforts_lr: tuple[float, float] | None,
        *,
        dry_run: bool,
        hold_freeze: bool,
    ) -> tuple[
        float,
        float,
        bool,
        bool,
        GripperCommandPlan,
        GripperCommandPlan,
        _GripperSideStallState | None,
        _GripperSideStallState | None,
    ]:
        cfg = self.config
        eff_l, eff_r = (0.0, 0.0) if gripper_efforts_lr is None else gripper_efforts_lr

        if hold_freeze:
            hold_l = (
                float(self._last_sent_left_gripper)
                if self._last_sent_left_gripper is not None
                else float(np.clip(measured_16d[LEFT_GRIPPER_INDEX], cfg.gripper_min_m, cfg.gripper_max_m))
            )
            hold_r = (
                float(self._last_sent_right_gripper)
                if self._last_sent_right_gripper is not None
                else float(np.clip(measured_16d[RIGHT_GRIPPER_INDEX], cfg.gripper_min_m, cfg.gripper_max_m))
            )
            eff = float(cfg.gripper_joint_effort if cfg.gripper_control_mode == "joint" else cfg.gripper_effort_n)
            plan_l = GripperCommandPlan(hold_l, float(cfg.gripper_velocity_mps), eff, should_send=False)
            plan_r = GripperCommandPlan(hold_r, float(cfg.gripper_velocity_mps), eff, should_send=False)
            return hold_l, hold_r, False, False, plan_l, plan_r, None, None

        if cfg.gripper_control_mode == "joint":
            plan_l, st_l = self._gripper_stall_guard.evaluate_side(
                "left", left_grip_m, float(measured_16d[LEFT_GRIPPER_INDEX]), eff_l
            )
            plan_r, st_r = self._gripper_stall_guard.evaluate_side(
                "right", right_grip_m, float(measured_16d[RIGHT_GRIPPER_INDEX]), eff_r
            )
            send_l = plan_l.should_send and cfg.left_arm_enabled
            send_r = plan_r.should_send and cfg.right_arm_enabled
            if send_l != plan_l.should_send:
                plan_l = GripperCommandPlan(
                    plan_l.width_m,
                    plan_l.velocity_mps,
                    plan_l.effort,
                    should_send=send_l,
                    stall_hold_active=plan_l.stall_hold_active,
                    quiet_skipped=plan_l.quiet_skipped,
                )
            if send_r != plan_r.should_send:
                plan_r = GripperCommandPlan(
                    plan_r.width_m,
                    plan_r.velocity_mps,
                    plan_r.effort,
                    should_send=send_r,
                    stall_hold_active=plan_r.stall_hold_active,
                    quiet_skipped=plan_r.quiet_skipped,
                )
            return plan_l.width_m, plan_r.width_m, send_l, send_r, plan_l, plan_r, st_l, st_r

        if dry_run:
            send_l = cfg.left_arm_enabled and (
                abs(left_grip_m - float(measured_16d[LEFT_GRIPPER_INDEX])) >= cfg.gripper_deadband_m
            )
            send_r = cfg.right_arm_enabled and (
                abs(right_grip_m - float(measured_16d[RIGHT_GRIPPER_INDEX])) >= cfg.gripper_deadband_m
            )
        else:
            send_l = cfg.left_arm_enabled and (
                self._last_sent_left_gripper is None
                or abs(left_grip_m - self._last_sent_left_gripper) >= cfg.gripper_deadband_m
            )
            send_r = cfg.right_arm_enabled and (
                self._last_sent_right_gripper is None
                or abs(right_grip_m - self._last_sent_right_gripper) >= cfg.gripper_deadband_m
            )
        plan_l = GripperCommandPlan(left_grip_m, float(cfg.gripper_velocity_mps), float(cfg.gripper_effort_n), send_l)
        plan_r = GripperCommandPlan(right_grip_m, float(cfg.gripper_velocity_mps), float(cfg.gripper_effort_n), send_r)
        return left_grip_m, right_grip_m, send_l, send_r, plan_l, plan_r, None, None

    def evaluate(
        self,
        target_16d: np.ndarray,
        measured_16d: np.ndarray,
        *,
        dry_run: bool = False,
        hold: bool = False,
        wrist_force_norm_lr: tuple[float, float] | None = None,
        gripper_efforts_lr: tuple[float, float] | None = None,
    ) -> SafetyFilterResult:
        tgt = np.asarray(target_16d, dtype=np.float64).reshape(16)
        meas = np.asarray(measured_16d, dtype=np.float64).reshape(16)
        if not np.all(np.isfinite(tgt)):
            raise SafetyViolationError("Non-finite value in target 16D motor command")
        if not np.all(np.isfinite(meas)):
            raise SafetyViolationError("Non-finite value in measured 16D robot state")

        raw_arm = tgt[list(ARM_INDICES_14)]
        meas_arm = meas[list(ARM_INDICES_14)]

        left_f, right_f = (0.0, 0.0)
        if wrist_force_norm_lr is not None:
            left_f = float(wrist_force_norm_lr[0])
            right_f = float(wrist_force_norm_lr[1])
            if not (math.isfinite(left_f) and math.isfinite(right_f)):
                raise SafetyViolationError(f"Non-finite compensated wrist force: L={left_f}, R={right_f}")
        max_f = max(left_f, right_f)

        clamped_arm_target = np.clip(raw_arm, self.soft_lower_14, self.soft_upper_14)
        hit_soft_limit = bool(np.any(np.abs(clamped_arm_target - raw_arm) > 1e-7))
        raw_left_grip = float(np.clip(tgt[LEFT_GRIPPER_INDEX], self.config.gripper_min_m, self.config.gripper_max_m))
        raw_right_grip = float(
            np.clip(tgt[RIGHT_GRIPPER_INDEX], self.config.gripper_min_m, self.config.gripper_max_m)
        )
        max_target_gap = float(np.max(np.abs(clamped_arm_target - meas_arm)))

        force_active = self.config.force_guard_enabled and wrist_force_norm_lr is not None
        left_soft_force = force_active and self.config.soft_force_limit_n > 0.0 and left_f > self.config.soft_force_limit_n
        right_soft_force = (
            force_active and self.config.soft_force_limit_n > 0.0 and right_f > self.config.soft_force_limit_n
        )
        left_sustained_force = (
            force_active
            and self.config.sustained_force_limit_n > 0.0
            and left_f > self.config.sustained_force_limit_n
        )
        right_sustained_force = (
            force_active
            and self.config.sustained_force_limit_n > 0.0
            and right_f > self.config.sustained_force_limit_n
        )
        hit_soft_force_limit = bool(left_soft_force or right_soft_force)

        if dry_run:
            base_cap = (
                self._auto_approach_step_rad
                if self.config.auto_approach_enabled and max_target_gap > self.config.auto_approach_done_tol_rad
                else float(self.config.max_joint_delta_rad)
            )
            step_caps = np.full(14, base_cap, dtype=np.float64)
            delta = clamped_arm_target - meas_arm
            if left_soft_force:
                delta[0:7] *= self.config.force_soft_step_scale
                step_caps[0:7] *= self.config.force_soft_step_scale
            if right_soft_force:
                delta[7:14] *= self.config.force_soft_step_scale
                step_caps[7:14] *= self.config.force_soft_step_scale
            clamped_delta = np.clip(delta, -step_caps, step_caps)
            hit_vel = bool(np.any(np.abs(clamped_delta - delta) > 1e-7))
            cand_arm = np.clip(meas_arm + clamped_delta, self.soft_lower_14, self.soft_upper_14)
            lg, rg, send_l, send_r, plan_l, plan_r, _, _ = self._plan_grippers(
                raw_left_grip,
                raw_right_grip,
                meas,
                gripper_efforts_lr,
                dry_run=True,
                hold_freeze=hold,
            )
            return SafetyFilterResult(
                arm_cmd_14=cand_arm.astype(np.float32),
                left_gripper_m=lg,
                right_gripper_m=rg,
                send_left_gripper=send_l,
                send_right_gripper=send_r,
                phase="dry_run",
                max_target_gap_rad=max_target_gap,
                max_cmd_delta_rad=float(np.max(np.abs(cand_arm - meas_arm))),
                max_tracking_lead_rad=float(np.max(np.abs(cand_arm - meas_arm))),
                hit_soft_limit=hit_soft_limit,
                hit_velocity_limit=hit_vel,
                hit_tracking_lead_clamp=False,
                consecutive_lead_clamps=0,
                left_force_norm_n=left_f,
                right_force_norm_n=right_f,
                hit_soft_force_limit=hit_soft_force_limit,
                consecutive_force_violations=0,
                left_gripper_plan=plan_l,
                right_gripper_plan=plan_r,
            )

        # 1. Hard & sustained wrist-force overload checks (always active when force_guard_enabled).
        if force_active and self.config.hard_force_limit_n > 0.0 and max_f > self.config.hard_force_limit_n:
            raise SafetyViolationError(
                f"Hard wrist-force limit exceeded: L={left_f:.1f}N R={right_f:.1f}N "
                f"> {self.config.hard_force_limit_n:.1f}N"
            )
        if force_active and self.config.sustained_force_limit_n > 0.0 and max_f > self.config.sustained_force_limit_n:
            next_force_violations = self._consecutive_force_violations + 1
            if next_force_violations >= self.config.max_consecutive_force_violations:
                raise SafetyViolationError(
                    f"Sustained wrist-force overload for {next_force_violations} consecutive ticks: "
                    f"L={left_f:.1f}N R={right_f:.1f}N > {self.config.sustained_force_limit_n:.1f}N"
                )
        else:
            next_force_violations = 0

        # 2. Tracking-lead check on previously committed command.
        if self._last_cmd_arm is not None:
            prev_lead = float(np.max(np.abs(self._last_cmd_arm - meas_arm)))
            if prev_lead > self.config.hard_tracking_lead_rad:
                raise SafetyViolationError(
                    f"Hard tracking-lead limit exceeded: |last_cmd - q_meas|={prev_lead:.4f} rad "
                    f"> {self.config.hard_tracking_lead_rad:.4f} rad"
                )
            ref_arm = self._last_cmd_arm
        else:
            ref_arm = np.clip(meas_arm, self.soft_lower_14, self.soft_upper_14)

        if hold:
            hold_arm = self._last_cmd_arm.copy() if self._last_cmd_arm is not None else meas_arm.copy()
            # During starvation/hold under wrist-force overload, relieve the overloaded arm back
            # toward meas_arm rather than keeping a stale penetrating command in last_cmd_arm.
            if left_soft_force or right_soft_force:
                relief_target = hold_arm.copy()
                if left_soft_force and self.config.left_arm_enabled:
                    relief_target[0:7] = np.clip(meas_arm[0:7], self.soft_lower_14[0:7], self.soft_upper_14[0:7])
                if right_soft_force and self.config.right_arm_enabled:
                    relief_target[7:14] = np.clip(meas_arm[7:14], self.soft_lower_14[7:14], self.soft_upper_14[7:14])
                relief_delta = np.clip(
                    relief_target - hold_arm,
                    -float(self.config.max_joint_delta_rad),
                    float(self.config.max_joint_delta_rad),
                )
                hold_arm = hold_arm + relief_delta
            lg, rg, send_l, send_r, plan_l, plan_r, st_l, st_r = self._plan_grippers(
                raw_left_grip,
                raw_right_grip,
                meas,
                gripper_efforts_lr,
                dry_run=False,
                hold_freeze=True,
            )
            return SafetyFilterResult(
                arm_cmd_14=hold_arm.astype(np.float32),
                left_gripper_m=lg,
                right_gripper_m=rg,
                send_left_gripper=send_l,
                send_right_gripper=send_r,
                phase="hold",
                max_target_gap_rad=0.0,
                max_cmd_delta_rad=float(np.max(np.abs(hold_arm - ref_arm))),
                max_tracking_lead_rad=float(np.max(np.abs(hold_arm - meas_arm))),
                hit_soft_limit=False,
                hit_velocity_limit=False,
                hit_tracking_lead_clamp=False,
                consecutive_lead_clamps=0,
                left_force_norm_n=left_f,
                right_force_norm_n=right_f,
                hit_soft_force_limit=hit_soft_force_limit,
                consecutive_force_violations=next_force_violations,
                left_gripper_plan=plan_l,
                right_gripper_plan=plan_r,
                _pending_left_stall=st_l,
                _pending_right_stall=st_r,
            )

        # 3. Auto-approach vs closed-loop velocity cap.
        phase: Literal["auto_approach", "closed_loop"] = (
            "closed_loop" if not self.config.auto_approach_enabled else self._phase
        )
        if phase == "auto_approach":
            tol = float(self.config.auto_approach_done_tol_rad)
            if max_target_gap <= tol and float(np.max(np.abs(clamped_arm_target - ref_arm))) <= tol:
                phase = "closed_loop"

        base_cap = (
            self._auto_approach_step_rad if phase == "auto_approach" else float(self.config.max_joint_delta_rad)
        )
        step_caps = np.full(14, base_cap, dtype=np.float64)

        # Freeze inactive arm if single-arm mode is selected.
        if not self.config.left_arm_enabled:
            clamped_arm_target[0:7] = ref_arm[0:7]
        if not self.config.right_arm_enabled:
            clamped_arm_target[7:14] = ref_arm[7:14]

        # Sustained warning tier (between sustained_force_limit_n and hard trip): actively yield
        # overloaded arm back toward measured pose to shed contact force instead of pushing deeper.
        if left_sustained_force and self.config.left_arm_enabled:
            clamped_arm_target[0:7] = np.clip(meas_arm[0:7], self.soft_lower_14[0:7], self.soft_upper_14[0:7])
        if right_sustained_force and self.config.right_arm_enabled:
            clamped_arm_target[7:14] = np.clip(meas_arm[7:14], self.soft_lower_14[7:14], self.soft_upper_14[7:14])

        delta = clamped_arm_target - ref_arm
        # Soft-force tier: proportionally attenuate delta itself (not only the max cap), so small
        # steady downward presses (e.g. 0.002 rad/tick) are actually damped as well.
        if left_soft_force and not left_sustained_force:
            delta[0:7] *= self.config.force_soft_step_scale
            step_caps[0:7] *= self.config.force_soft_step_scale
        if right_soft_force and not right_sustained_force:
            delta[7:14] *= self.config.force_soft_step_scale
            step_caps[7:14] *= self.config.force_soft_step_scale

        clamped_delta = np.clip(delta, -step_caps, step_caps)
        hit_velocity_limit = bool(np.any(np.abs(clamped_delta - delta) > 1e-7))
        arm_cmd = ref_arm + clamped_delta

        # 4. Tiered tracking-lead protection.
        raw_lead_vec = arm_cmd - meas_arm
        raw_max_lead = float(np.max(np.abs(raw_lead_vec)))
        if raw_max_lead > self.config.hard_tracking_lead_rad:
            raise SafetyViolationError(
                f"Hard tracking-lead limit exceeded: |cmd - q_meas|={raw_max_lead:.4f} rad "
                f"> {self.config.hard_tracking_lead_rad:.4f} rad"
            )
        hit_tracking_lead_clamp = raw_max_lead > self.config.soft_tracking_lead_rad + 1e-6
        if hit_tracking_lead_clamp:
            soft_lead = float(self.config.soft_tracking_lead_rad)
            arm_cmd = meas_arm + np.clip(raw_lead_vec, -soft_lead, soft_lead)
            next_consecutive = self._consecutive_lead_clamps + 1
            if next_consecutive >= self.config.max_consecutive_tracking_clamps:
                raise SafetyViolationError(
                    f"Sustained tracking-lead saturation for {next_consecutive} consecutive ticks "
                    f"(soft limit {soft_lead:.3f} rad, raw lead {raw_max_lead:.3f} rad)"
                )
        else:
            next_consecutive = 0

        arm_cmd_final = np.clip(arm_cmd, self.soft_lower_14, self.soft_upper_14)
        if np.any(np.abs(arm_cmd_final - arm_cmd) > 1e-7):
            hit_soft_limit = True
            arm_cmd = arm_cmd_final

        # 5. Maximum excursion check relative to initial arm pose.
        initial_arm = meas_arm if self._initial_arm is None else self._initial_arm
        if self.config.max_excursion_rad > 0.0:
            excursion = float(np.max(np.abs(arm_cmd - initial_arm)))
            if excursion > self.config.max_excursion_rad:
                raise SafetyViolationError(
                    f"Joint excursion {excursion:.4f} rad exceeds max_excursion_rad "
                    f"({self.config.max_excursion_rad:.4f} rad)"
                )

        # 6. Gripper planning.
        lg, rg, send_l, send_r, plan_l, plan_r, st_l, st_r = self._plan_grippers(
            raw_left_grip,
            raw_right_grip,
            meas,
            gripper_efforts_lr,
            dry_run=False,
            hold_freeze=False,
        )

        return SafetyFilterResult(
            arm_cmd_14=arm_cmd.astype(np.float32),
            left_gripper_m=lg,
            right_gripper_m=rg,
            send_left_gripper=send_l,
            send_right_gripper=send_r,
            phase=phase,
            max_target_gap_rad=max_target_gap,
            max_cmd_delta_rad=float(np.max(np.abs(arm_cmd - ref_arm))),
            max_tracking_lead_rad=float(np.max(np.abs(arm_cmd - meas_arm))),
            hit_soft_limit=hit_soft_limit,
            hit_velocity_limit=hit_velocity_limit,
            hit_tracking_lead_clamp=hit_tracking_lead_clamp,
            consecutive_lead_clamps=next_consecutive,
            left_force_norm_n=left_f,
            right_force_norm_n=right_f,
            hit_soft_force_limit=hit_soft_force_limit,
            consecutive_force_violations=next_force_violations,
            left_gripper_plan=plan_l,
            right_gripper_plan=plan_r,
            _pending_left_stall=st_l,
            _pending_right_stall=st_r,
        )

    def commit(self, result: SafetyFilterResult, measured_16d: np.ndarray) -> None:
        if result.phase == "dry_run":
            return
        if self._initial_arm is None:
            self._initial_arm = extract_arm_14(measured_16d)
        self._last_cmd_arm = result.arm_cmd_14.astype(np.float64, copy=True)
        if result.phase in {"auto_approach", "closed_loop"}:
            self._phase = result.phase
        self._consecutive_lead_clamps = result.consecutive_lead_clamps
        self._consecutive_force_violations = result.consecutive_force_violations
        if result.send_left_gripper:
            self._last_sent_left_gripper = result.left_gripper_m
        if result.send_right_gripper:
            self._last_sent_right_gripper = result.right_gripper_m
        if result._pending_left_stall is not None:
            self._gripper_stall_guard.commit_side("left", result._pending_left_stall)
        if result._pending_right_stall is not None:
            self._gripper_stall_guard.commit_side("right", result._pending_right_stall)
