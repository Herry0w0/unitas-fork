"""CLI entrypoint and 30 Hz closed-loop runner for Galbot G1 UNITAS remote inference."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import signal
import time
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from .config import GalbotClientConfig
from .controller import PlannedTick, UnitasChunkController
from .kinematics import GalbotBimanualKinematics
from .mcap_recorder import GalbotUnitasMcapRecorder, McapTickPayload
from .protocol import UnitasHttpClient
from .robot import GalbotG1Hardware, MockGalbotG1Hardware, RobotStateSnapshot
from .safety import (
    GalbotSafetyGuard,
    GripperCommandPlan,
    SafetyFilterResult,
    SafetyViolationError,
    assemble_16d,
    build_rollout_log_paths,
)

logger = logging.getLogger(__name__)


def _finite_list(arr: np.ndarray) -> list[float | None]:
    return [float(x) if math.isfinite(float(x)) else None for x in arr.reshape(-1)]


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else float("nan")


class GalbotUnitasRunner:
    """Orchestrates server verification, hardware setup, warmup, closed-loop execution, and logging."""

    def __init__(
        self,
        config: GalbotClientConfig,
        *,
        server_client: UnitasHttpClient | None = None,
        hardware: GalbotG1Hardware | MockGalbotG1Hardware | None = None,
        kinematics: GalbotBimanualKinematics | None = None,
    ) -> None:
        self.config = config
        self.kinematics = (
            GalbotBimanualKinematics(
                config.urdf_path,
                soft_limit_margin_rad=config.soft_limit_margin_rad,
                base_frame=config.base_frame,
                left_arm_base_frame=config.left_arm_base_frame,
                right_arm_base_frame=config.right_arm_base_frame,
                left_eef_frame=config.left_eef_frame,
                right_eef_frame=config.right_eef_frame,
            )
            if kinematics is None
            else kinematics
        )
        self.client = (
            UnitasHttpClient(
                host=config.host,
                port=config.port,
                domain=config.domain,
                timeout_s=config.http_timeout_s,
            )
            if server_client is None
            else server_client
        )
        self.hardware: GalbotG1Hardware | MockGalbotG1Hardware = (
            (MockGalbotG1Hardware(config, self.kinematics) if config.mock else GalbotG1Hardware(config))
            if hardware is None
            else hardware
        )
        self.safety_guard = GalbotSafetyGuard(config, urdf_arm_limits=self.kinematics.urdf_arm_limits_14)

        self._telemetry_file: TextIO | None = None
        self._telemetry_log_path: Path | None = None
        self._mcap_recorder: GalbotUnitasMcapRecorder | None = None
        self._mcap_log_path: Path | None = None
        self._last_wall_ts_ns: int = 0
        self._prev_phase: str | None = None

    @property
    def telemetry_log_path(self) -> Path | None:
        return self._telemetry_log_path

    @property
    def mcap_log_path(self) -> Path | None:
        return self._mcap_log_path

    def _next_wall_ts_ns(self) -> int:
        now_ns = time.time_ns()
        ts_ns = now_ns if now_ns > self._last_wall_ts_ns else self._last_wall_ts_ns + 1
        self._last_wall_ts_ns = ts_ns
        return ts_ns

    def _open_loggers(self) -> None:
        jsonl_path, mcap_path = build_rollout_log_paths(self.config)
        self._telemetry_log_path = jsonl_path
        self._mcap_log_path = mcap_path

        if jsonl_path is not None:
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self._telemetry_file = jsonl_path.open("a", encoding="utf-8")
            logger.info("[GalbotUnitas] Writing JSONL telemetry to %s", jsonl_path)

        if mcap_path is not None:
            self._mcap_recorder = GalbotUnitasMcapRecorder(
                mcap_path,
                base_frame=self.config.base_frame,
                left_eef_frame=self.config.left_eef_frame,
                right_eef_frame=self.config.right_eef_frame,
                image_mode=self.config.mcap_image_mode,
                jpeg_quality=self.config.mcap_jpeg_quality,
                queue_maxsize=self.config.mcap_queue_maxsize,
                soft_force_limit_n=self.config.soft_force_limit_n,
                sustained_force_limit_n=self.config.sustained_force_limit_n,
            )
            logger.info(
                "[GalbotUnitas] Recording Foxglove MCAP to %s (image_mode=%s, queue=%d)",
                self._mcap_recorder.path,
                self.config.mcap_image_mode,
                self.config.mcap_queue_maxsize,
            )

    def _close_loggers(self) -> None:
        if self._telemetry_file is not None:
            try:
                self._telemetry_file.close()
            except Exception:
                logger.exception("[GalbotUnitas] Failed to close JSONL file")
            self._telemetry_file = None
        if self._mcap_recorder is not None:
            rec = self._mcap_recorder
            self._mcap_recorder = None
            try:
                rec.close()
            except Exception:
                logger.exception("[GalbotUnitas] Failed to close MCAP recorder")

    def _emit_tick_telemetry(
        self,
        *,
        step: int,
        ts_ns: int,
        snap: RobotStateSnapshot,
        planned: PlannedTick | None,
        target_16d: np.ndarray,
        applied_16d: np.ndarray | None,
        result: SafetyFilterResult | None,
        queue_len: int,
        in_flight: bool,
        safety_violation: str = "",
    ) -> None:
        chunk_id = -1 if planned is None else planned.chunk_id
        ik_pos_mm = 0.0 if planned is None else planned.ik_diag.max_pos_err_m * 1000.0
        ik_rot_deg = 0.0 if planned is None else math.degrees(planned.ik_diag.max_rot_err_rad)
        ik_ms = 0.0 if planned is None else planned.ik_diag.total_solve_ms
        target_eef = snap.eef_pose_16d if planned is None else planned.eef_target_16d

        # 1. Console logging (periodic + phase transitions + clamping).
        if result is not None:
            phase_changed = self._prev_phase is not None and self._prev_phase != result.phase
            self._prev_phase = result.phase
            clamped_any = result.hit_soft_limit or result.hit_tracking_lead_clamp or result.hit_soft_force_limit
            should_log = (
                step == 1
                or phase_changed
                or clamped_any
                or (self.config.log_every_n_steps > 0 and step % self.config.log_every_n_steps == 0)
            )
            if should_log:
                left_hold = bool(result.left_gripper_plan and result.left_gripper_plan.stall_hold_active)
                right_hold = bool(result.right_gripper_plan and result.right_gripper_plan.stall_hold_active)

                def _gtag(send: bool, plan: GripperCommandPlan | None) -> str:
                    if plan is not None and plan.stall_hold_active:
                        return "HOLD_Q" if plan.quiet_skipped else "HOLD"
                    if send:
                        return "TX"
                    return "SKIP" if self.config.gripper_control_mode == "joint" else "DB"

                flags = []
                if result.hit_soft_limit:
                    flags.append("SOFT_LIM")
                if result.hit_velocity_limit:
                    flags.append("VEL_LIM")
                if result.hit_tracking_lead_clamp:
                    flags.append(f"LEAD_CLAMP({result.consecutive_lead_clamps})")
                if result.hit_soft_force_limit:
                    flags.append(f"SOFT_FORCE(L={result.left_force_norm_n:.1f}N,R={result.right_force_norm_n:.1f}N)")
                if left_hold or right_hold:
                    flags.append(f"GRIP_HOLD(L={int(left_hold)},R={int(right_hold)})")
                flag_str = f" flags=[{','.join(flags)}]" if flags else ""
                force_str = (
                    f" | |F|=L{result.left_force_norm_n:.1f}/R{result.right_force_norm_n:.1f}N"
                    if snap.wrist_force_norm_lr is not None
                    else ""
                )
                l_err_mm = float(np.linalg.norm(target_eef[0:3] - snap.eef_pose_16d[0:3])) * 1000.0
                r_err_mm = float(np.linalg.norm(target_eef[8:11] - snap.eef_pose_16d[8:11])) * 1000.0
                logger.info(
                    "[GalbotUnitas step=%d chk=%d q=%d/%d phase=%s] gap=%.3frad delta=%.3frad lead=%.3frad | "
                    "eef_d=L%.1f/R%.1fmm ik=%.2fmm/%.2fdeg | grip[%s] L=%.3f->%.3fm(%s) R=%.3f->%.3fm(%s)%s%s",
                    step,
                    chunk_id,
                    queue_len,
                    int(in_flight),
                    result.phase,
                    result.max_target_gap_rad,
                    result.max_cmd_delta_rad,
                    result.max_tracking_lead_rad,
                    l_err_mm,
                    r_err_mm,
                    ik_pos_mm,
                    ik_rot_deg,
                    self.config.gripper_control_mode,
                    float(snap.joint_state_16d[7]),
                    result.left_gripper_m,
                    _gtag(result.send_left_gripper, result.left_gripper_plan),
                    float(snap.joint_state_16d[15]),
                    result.right_gripper_m,
                    _gtag(result.send_right_gripper, result.right_gripper_plan),
                    force_str,
                    flag_str,
                )

        # 2. JSONL telemetry record.
        if self._telemetry_file is not None:
            record: dict[str, Any] = {
                "ts_wall_ns": ts_ns,
                "ts_iso": datetime.fromtimestamp(ts_ns / 1e9).astimezone().isoformat(timespec="milliseconds"),
                "ts_monotonic": time.monotonic(),
                "step": int(step),
                "chunk_id": int(chunk_id),
                "queue_len": int(queue_len),
                "in_flight": bool(in_flight),
                "dry_run": bool(self.config.dry_run),
                "phase": "safety_violation" if result is None else result.phase,
                "measured_16d": _finite_list(snap.joint_state_16d),
                "target_16d": _finite_list(target_16d),
                "applied_16d": None if applied_16d is None else _finite_list(applied_16d),
                "measured_eef_16d": _finite_list(snap.eef_pose_16d),
                "target_eef_16d": _finite_list(target_eef),
                "ik_max_pos_err_mm": round(ik_pos_mm, 3),
                "ik_max_rot_err_deg": round(ik_rot_deg, 3),
                "ik_solve_ms": round(ik_ms, 2),
                "gripper_mode": self.config.gripper_control_mode,
                "send_gripper": (
                    [False, False] if result is None else [result.send_left_gripper, result.send_right_gripper]
                ),
                "gripper_hold": (
                    [False, False]
                    if result is None
                    else [
                        bool(result.left_gripper_plan and result.left_gripper_plan.stall_hold_active),
                        bool(result.right_gripper_plan and result.right_gripper_plan.stall_hold_active),
                    ]
                ),
                "wrist_force_norm_lr_n": (
                    None
                    if snap.wrist_force_norm_lr is None
                    else [float(snap.wrist_force_norm_lr[0]), float(snap.wrist_force_norm_lr[1])]
                ),
                "raw_force_6d": None if snap.raw_force_6d is None else _finite_list(snap.raw_force_6d),
            }
            if result is not None:
                record.update(
                    {
                        "max_target_gap_rad": result.max_target_gap_rad,
                        "max_cmd_delta_rad": result.max_cmd_delta_rad,
                        "max_tracking_lead_rad": result.max_tracking_lead_rad,
                        "hit_soft_limit": result.hit_soft_limit,
                        "hit_velocity_limit": result.hit_velocity_limit,
                        "hit_tracking_lead_clamp": result.hit_tracking_lead_clamp,
                        "hit_soft_force_limit": result.hit_soft_force_limit,
                    }
                )
            if safety_violation:
                record["safety_violation"] = safety_violation
            self._telemetry_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._telemetry_file.flush()

        # 3. Optional Foxglove MCAP enqueue.
        if self._mcap_recorder is not None:
            raw_cams, model_imgs = self.hardware.capture_mcap_cameras(self.config.mcap_image_mode)
            self._mcap_recorder.record(
                McapTickPayload(
                    ts_ns=ts_ns,
                    step=int(step),
                    chunk_id=int(chunk_id),
                    dry_run=bool(self.config.dry_run),
                    gripper_mode=self.config.gripper_control_mode,
                    measured_16d=snap.joint_state_16d.copy(),
                    target_16d=np.asarray(target_16d, dtype=np.float64).reshape(16).copy(),
                    applied_16d=None if applied_16d is None else np.asarray(applied_16d, dtype=np.float64).reshape(16).copy(),
                    measured_eef_16d=snap.eef_pose_16d.copy(),
                    target_eef_16d=target_eef.copy(),
                    chunk_eef_traj_16d=None if planned is None else planned.raw_chunk_eef_16d,
                    ik_max_pos_err_mm=ik_pos_mm,
                    ik_max_rot_err_deg=ik_rot_deg,
                    ik_solve_ms=ik_ms,
                    gripper_efforts_lr=snap.gripper_efforts_lr,
                    raw_force_6d=None if snap.raw_force_6d is None else snap.raw_force_6d.copy(),
                    comp_sensor_force_6d=None if snap.comp_sensor_force_6d is None else snap.comp_sensor_force_6d.copy(),
                    comp_base_force_6d=None if snap.comp_base_force_6d is None else snap.comp_base_force_6d.copy(),
                    asinh_force_6d=None if snap.asinh_force_6d is None else snap.asinh_force_6d.copy(),
                    tare_counts_lr=snap.tare_counts_lr,
                    safety_result=result,
                    safety_violation=safety_violation,
                    raw_camera_bytes=raw_cams,
                    model_images_rgb=model_imgs,
                )
            )

    def _settle_and_freeze_before_sync_fetch(self, snap: RobotStateSnapshot) -> RobotStateSnapshot:
        """Settle or freeze in-flight gripper motion before blocking on a synchronous ``/act`` call.

        In ``--sync`` mode the robot pauses ~0.6-1.0s while waiting for remote GPU inference. If a
        gripper is still traveling mid-stroke when we photograph the scene, it continues moving during
        the HTTP pause, causing the returned chunk (planned from the pre-pause width) to bounce the
        gripper backward on the next chunk seam.
        """
        cfg = self.config
        if cfg.dry_run:
            return snap
        last_l, last_r = self.safety_guard.last_sent_grippers_lr

        def _active_gaps(s: RobotStateSnapshot) -> tuple[float, float]:
            gl = (
                abs(float(s.joint_state_16d[7]) - last_l)
                if (cfg.left_arm_enabled and last_l is not None)
                else 0.0
            )
            gr = (
                abs(float(s.joint_state_16d[15]) - last_r)
                if (cfg.right_arm_enabled and last_r is not None)
                else 0.0
            )
            return gl, gr

        tol = float(cfg.sync_settle_gripper_tol_m)
        gl, gr = _active_gaps(snap)
        if max(gl, gr) <= tol:
            return snap

        # 1. Bounded settle wait while gripper is still actively moving toward its last target.
        if cfg.sync_settle_max_s > 0.0:
            deadline = time.perf_counter() + float(cfg.sync_settle_max_s)
            prev_lr = (float(snap.joint_state_16d[7]), float(snap.joint_state_16d[15]))
            stale_polls = 0
            while time.perf_counter() < deadline:
                if not self.hardware.is_running():
                    break
                sleep_s = min(float(cfg.sync_settle_poll_s), max(0.0, deadline - time.perf_counter()))
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
                snap = self.hardware.read_state_snapshot()
                gl, gr = _active_gaps(snap)
                if max(gl, gr) <= tol:
                    return snap
                cur_lr = (float(snap.joint_state_16d[7]), float(snap.joint_state_16d[15]))
                if max(abs(cur_lr[0] - prev_lr[0]), abs(cur_lr[1] - prev_lr[1])) <= 5e-4:
                    stale_polls += 1
                    if stale_polls >= 3:
                        # Gripper has plateaued (e.g. gripping an object): exit wait early.
                        break
                else:
                    stale_polls = 0
                prev_lr = cur_lr

        # 2. If still mid-stroke / plateaued, freeze gripper at current measured width during HTTP wait.
        gl, gr = _active_gaps(snap)
        if cfg.sync_freeze_gripper_on_fetch and max(gl, gr) > tol:
            eff = float(
                cfg.gripper_hold_effort
                if (cfg.gripper_control_mode == "joint" and cfg.gripper_hold_effort > 0.0)
                else (cfg.gripper_joint_effort if cfg.gripper_control_mode == "joint" else cfg.gripper_effort_n)
            )
            vel = float(
                cfg.gripper_hold_velocity_mps
                if (cfg.gripper_control_mode == "joint" and cfg.gripper_hold_velocity_mps > 0.0)
                else cfg.gripper_velocity_mps
            )
            plan_l: GripperCommandPlan | None = None
            plan_r: GripperCommandPlan | None = None
            new_l: float | None = None
            new_r: float | None = None
            if cfg.left_arm_enabled and last_l is not None and gl > tol:
                meas_l = float(np.clip(snap.joint_state_16d[7], cfg.gripper_min_m, cfg.gripper_max_m))
                hold_l = (
                    max(cfg.gripper_min_m, meas_l - cfg.gripper_hold_margin_m)
                    if last_l < meas_l - tol
                    else meas_l
                )
                plan_l = GripperCommandPlan(hold_l, vel, eff, should_send=True)
                new_l = hold_l
            if cfg.right_arm_enabled and last_r is not None and gr > tol:
                meas_r = float(np.clip(snap.joint_state_16d[15], cfg.gripper_min_m, cfg.gripper_max_m))
                hold_r = (
                    max(cfg.gripper_min_m, meas_r - cfg.gripper_hold_margin_m)
                    if last_r < meas_r - tol
                    else meas_r
                )
                plan_r = GripperCommandPlan(hold_r, vel, eff, should_send=True)
                new_r = hold_r
            if plan_l is not None or plan_r is not None:
                self.hardware.send_grippers(plan_l, plan_r)
                self.safety_guard.sync_sent_grippers(new_l, new_r)
                snap = self.hardware.read_state_snapshot()
        return snap

    def run(self) -> dict[str, Any]:
        """Run full verified UNITAS rollout lifecycle and return summary stats."""
        cfg = self.config

        # Fail fast on optional foxglove dependency BEFORE touching hardware,
        # using find_spec (never dlopen foxglove .so before GalbotRobot.init()).
        if cfg.log_dir and cfg.record_mcap:
            if importlib.util.find_spec("foxglove") is None:
                raise ImportError(
                    "MCAP recording (--mcap / --record-mcap) requires 'foxglove-sdk'. "
                    "Install it with: pip install 'foxglove-sdk>=0.25.1,<0.33.0'"
                )

        # 1. Verify UNITAS HTTP server before touching robot hardware.
        proto = self.client.verify_server(send_depth=cfg.send_depth)
        model_fps = proto.model_fps if proto.model_fps > 0.0 else cfg.model_fps
        logger.info(
            "[GalbotUnitas] Server verified: url=%s domain=%s ckpt=%s depth_mode=%s "
            "execute_steps=%d model_fps=%.1fHz history_horizon=%d",
            self.client.base_url,
            proto.domain,
            proto.checkpoint,
            proto.depth_mode,
            proto.execute_steps,
            model_fps,
            proto.history_horizon,
        )
        logger.info("[GalbotUnitas] Kinematics URDF: %s", self.kinematics.urdf_path)

        controller = UnitasChunkController(
            cfg,
            self.kinematics,
            self.client.act,
            model_fps=model_fps,
            history_horizon=proto.history_horizon,
        )

        stop_requested = {"flag": False}

        def _on_sigterm(signum: int, _frame: Any) -> None:
            stop_requested["flag"] = True
            logger.warning("[GalbotUnitas] Received signal %d; stopping cleanly...", signum)

        # IMPORTANT: Do NOT overwrite signal.SIGINT with signal.signal()!
        # GalbotRobot.init() installs a C++ sigaction(SIGINT) handler used by request_shutdown() /
        # wait_for_shutdown() and flips robot.is_running() to False on Ctrl-C. Overwriting SIGINT
        # in Python clobbers that C++ handler and causes wait_for_shutdown() to hang on exit.
        # Instead we handle SIGTERM here, poll hardware.is_running() each tick for real-robot Ctrl-C,
        # and catch KeyboardInterrupt for mock / pre-init Ctrl-C.
        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)

        tick_work_ms: list[float] = []
        steps_executed = 0
        starvation_ticks = 0
        run_started_s = time.perf_counter()
        loop_ended_s: float | None = None

        try:
            # 2. Connect robot hardware (init SDK, warmup sensors, optional start-pose reset).
            self.hardware.connect()

            # 3. Optional cold-start warmup inference + IK validation BEFORE operator confirmation.
            if cfg.warmup_infer:
                logger.info("[GalbotUnitas] Running warmup /act + IK check...")
                self.client.reset()
                warm_obs = self.hardware.capture_policy_observation()
                warm_actions, warm_timing = self.client.act(warm_obs.policy_obs, cfg.instruction, [])
                q_seed = np.concatenate([warm_obs.joint_state_16d[0:7], warm_obs.joint_state_16d[8:15]])
                _, warm_ik = self.kinematics.solve_chunk_ik(
                    warm_actions,
                    q_seed,
                    left_arm_base_pose=warm_obs.left_arm_base_pose,
                    right_arm_base_pose=warm_obs.right_arm_base_pose,
                    left_enabled=cfg.left_arm_enabled,
                    right_enabled=cfg.right_arm_enabled,
                    max_iters=cfg.ik_max_iters,
                    pos_tol_m=cfg.ik_pos_tol_m,
                    rot_tol_rad=cfg.ik_rot_tol_rad,
                    rot_weight=cfg.ik_rot_weight,
                    damping=cfg.ik_damping,
                    nullspace_gain=cfg.ik_nullspace_gain,
                    max_step_rad=cfg.ik_max_step_rad,
                    max_pos_err_m=cfg.ik_max_pos_err_m,
                    max_rot_err_rad=cfg.ik_max_rot_err_rad,
                    max_joint_jump_rad=cfg.ik_max_joint_jump_rad,
                    gripper_min_m=cfg.gripper_min_m,
                    gripper_max_m=cfg.gripper_max_m,
                )
                logger.info(
                    "[GalbotUnitas] Warmup OK: http=%.1fms ser=%.1fms payload=%.1fKB | "
                    "IK=%.2fms max_pos=%.2fmm max_rot=%.2fdeg max_jump=%.4frad",
                    warm_timing["http_ms"],
                    warm_timing["serialize_ms"],
                    warm_timing["payload_kb"],
                    warm_ik.total_solve_ms,
                    warm_ik.max_pos_err_m * 1000.0,
                    math.degrees(warm_ik.max_rot_err_rad),
                    warm_ik.max_step_jump_rad,
                )
                self.client.reset()

            # 4. Operator confirmation gate (live mode only).
            self.hardware.confirm_live_motion()

            # 5. Open JSONL & optional MCAP loggers (strictly AFTER GalbotRobot.init()).
            self._open_loggers()

            # 6. Clean episode reset on server, safety guard, force filter, and chunk controller.
            self.client.reset()
            self.hardware.reset_episode_filters()
            self.safety_guard.reset()
            controller.reset()

            # 7. Prefetch initial chunk #0 before starting the control timer.
            if cfg.execution_mode == "async":
                controller.maybe_launch_async(0, self.hardware.capture_policy_observation)
                controller.wait_for_initial_chunk(timeout_s=cfg.infer_timeout_s)
            else:
                controller.fetch_sync(0, self.hardware.capture_policy_observation)

            period_s = 1.0 / float(cfg.control_fps)
            run_started_s = time.perf_counter()
            next_tick_s = run_started_s
            step = 0
            logger.info(
                "[GalbotUnitas] Control loop started: mode=%s fps=%.1fHz (model=%.1fHz) "
                "dry_run=%s instruction=%r",
                cfg.execution_mode,
                cfg.control_fps,
                model_fps,
                cfg.dry_run,
                cfg.instruction,
            )

            while not stop_requested["flag"]:
                if not self.hardware.is_running():
                    logger.warning("[GalbotUnitas] GalbotSDK shutdown detected (Ctrl-C); stopping cleanly...")
                    break
                if cfg.max_steps > 0 and step >= cfg.max_steps:
                    logger.info("[GalbotUnitas] Reached max_steps=%d", cfg.max_steps)
                    break
                if cfg.duration_s > 0.0 and (time.perf_counter() - run_started_s) >= cfg.duration_s:
                    logger.info("[GalbotUnitas] Reached duration=%.1fs", cfg.duration_s)
                    break

                t_tick = time.perf_counter()
                snap = self.hardware.read_state_snapshot()

                if cfg.execution_mode == "async":
                    # Record 15 Hz state history BEFORE checking whether to launch the next chunk!
                    controller.record_state_tick(step, snap.state_only_obs)
                    controller.maybe_launch_async(
                        step,
                        lambda _s=snap: self.hardware.capture_policy_observation(snapshot=_s),
                    )
                    controller.check_watchdog()
                else:
                    if controller.queue_len() == 0:
                        snap = self._settle_and_freeze_before_sync_fetch(snap)
                        controller.record_state_tick(step, snap.state_only_obs)
                        controller.fetch_sync(
                            step,
                            lambda _s=snap: self.hardware.capture_policy_observation(snapshot=_s),
                        )
                        # Refresh snapshot AFTER the blocking HTTP pause so safety checks and telemetry
                        # reflect live post-pause robot state, and re-anchor pacing timer.
                        snap = self.hardware.read_state_snapshot()
                        next_tick_s = time.perf_counter()
                    else:
                        controller.record_state_tick(step, snap.state_only_obs)

                planned = controller.pop()
                if planned is None:
                    starvation_ticks += 1
                    hold_arm = self.safety_guard.hold_target(snap.joint_state_16d)
                    target_16d = assemble_16d(
                        hold_arm,
                        float(snap.joint_state_16d[7]),
                        float(snap.joint_state_16d[15]),
                    ).astype(np.float64)
                    is_hold = True
                else:
                    target_16d = planned.joint_target_16d
                    is_hold = False

                step_num = step + 1
                try:
                    result = self.safety_guard.evaluate(
                        target_16d,
                        snap.joint_state_16d,
                        dry_run=cfg.dry_run,
                        hold=is_hold,
                        wrist_force_norm_lr=snap.wrist_force_norm_lr,
                        gripper_efforts_lr=snap.gripper_efforts_lr,
                    )
                except SafetyViolationError as exc:
                    self.hardware.safe_stop_trajectory()
                    ts_ns = self._next_wall_ts_ns()
                    self._emit_tick_telemetry(
                        step=step_num,
                        ts_ns=ts_ns,
                        snap=snap,
                        planned=planned,
                        target_16d=target_16d,
                        applied_16d=None,
                        result=None,
                        queue_len=controller.queue_len(),
                        in_flight=controller.in_flight,
                        safety_violation=str(exc),
                    )
                    raise

                if not cfg.dry_run:
                    self.hardware.send_arm_positions(result.arm_cmd_14)
                    self.hardware.send_grippers(result.left_gripper_plan, result.right_gripper_plan)
                    self.safety_guard.commit(result, snap.joint_state_16d)

                applied_16d = assemble_16d(result.arm_cmd_14, result.left_gripper_m, result.right_gripper_m)
                ts_ns = self._next_wall_ts_ns()
                self._emit_tick_telemetry(
                    step=step_num,
                    ts_ns=ts_ns,
                    snap=snap,
                    planned=planned,
                    target_16d=target_16d,
                    applied_16d=applied_16d,
                    result=result,
                    queue_len=controller.queue_len(),
                    in_flight=controller.in_flight,
                )

                work_ms = (time.perf_counter() - t_tick) * 1000.0
                tick_work_ms.append(work_ms)
                steps_executed = step_num
                step += 1

                next_tick_s += period_s
                sleep_s = next_tick_s - time.perf_counter()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
                elif sleep_s < -period_s:
                    # Resync clock after a heavy overrun instead of bursting back-to-back ticks.
                    next_tick_s = time.perf_counter()
        except KeyboardInterrupt:
            logger.warning("[GalbotUnitas] KeyboardInterrupt received; stopping cleanly...")
        finally:
            loop_ended_s = time.perf_counter()
            signal.signal(signal.SIGTERM, prev_sigterm)
            controller.join_worker(timeout_s=2.0)
            self.hardware.disconnect()
            self._close_loggers()
            self.client.close()

        elapsed_s = max(1e-6, (time.perf_counter() if loop_ended_s is None else loop_ended_s) - run_started_s)
        good_chunks = [c for c in controller.chunk_stats if "queued_ticks" in c]
        http_vals = [float(c["http_ms"]) for c in good_chunks if "http_ms" in c]
        ik_vals = [float(c["ik_ms"]) for c in good_chunks if "ik_ms" in c]
        elapsed_vals = [float(c["elapsed_ticks"]) for c in good_chunks if "elapsed_ticks" in c]

        summary: dict[str, Any] = {
            "mode": cfg.execution_mode,
            "dry_run": cfg.dry_run,
            "mock": cfg.mock,
            "steps": steps_executed,
            "elapsed_s": round(elapsed_s, 2),
            "effective_fps": round(steps_executed / elapsed_s, 2) if steps_executed > 0 else 0.0,
            "tick_work_p50_ms": round(_pct(tick_work_ms, 50), 2),
            "tick_work_p95_ms": round(_pct(tick_work_ms, 95), 2),
            "tick_work_max_ms": round(_pct(tick_work_ms, 100), 2),
            "starvation_ticks": starvation_ticks,
            "requests": controller.requests_launched,
            "chunks_ingested": controller.chunks_ingested,
            "chunks_discarded": controller.chunks_discarded,
            "http_p50_ms": round(_pct(http_vals, 50), 1),
            "http_p95_ms": round(_pct(http_vals, 95), 1),
            "ik_p50_ms": round(_pct(ik_vals, 50), 2),
            "elapsed_ticks_p50": round(_pct(elapsed_vals, 50), 1),
            "jsonl_path": str(self._telemetry_log_path) if self._telemetry_log_path else None,
            "mcap_path": str(self._mcap_log_path) if self._mcap_log_path else None,
        }
        logger.info(
            "[GalbotUnitas] Rollout summary: steps=%d (%.2f Hz over %.1fs) | "
            "tick_work p50/p95/max=%.1f/%.1f/%.1fms | chunks=%d/%d starve=%d | "
            "http p50/p95=%.0f/%.0fms | ik p50=%.2fms | elapsed_ticks p50=%.1f",
            summary["steps"],
            summary["effective_fps"],
            summary["elapsed_s"],
            summary["tick_work_p50_ms"],
            summary["tick_work_p95_ms"],
            summary["tick_work_max_ms"],
            summary["chunks_ingested"],
            summary["requests"],
            summary["starvation_ticks"],
            summary["http_p50_ms"],
            summary["http_p95_ms"],
            summary["ik_p50_ms"],
            summary["elapsed_ticks_p50"],
        )
        return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Galbot G1 (galbot_one_golf) UNITAS remote inference client.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Server options.
    p.add_argument("--host", default="127.0.0.1", help="UNITAS FastAPI server host")
    p.add_argument("--port", type=int, default=8000, help="UNITAS FastAPI server port")
    p.add_argument("--instruction", default="grasp the package", help="Language instruction prompt")
    p.add_argument("--image-size", type=int, default=224, help="Client-side resized RGB resolution")
    p.add_argument("--send-depth", action="store_true", help="Send aligned 16UC1 depth frames (for --use-depth server)")
    p.add_argument("--http-timeout", type=float, default=30.0, help="HTTP request timeout (s)")
    p.add_argument("--no-warmup", action="store_true", help="Skip initial warmup /act + IK check")

    # Execution & hardware mode.
    p.add_argument("--dry-run", action="store_true", help="Read live sensors & run remote inference without moving motors")
    p.add_argument("--mock", action="store_true", help="Use URDF-backed mock robot (no GalbotSDK required)")
    p.add_argument("--duration", type=float, default=0.0, help="Stop after N seconds (0 = run until Ctrl-C)")
    p.add_argument("--max-steps", type=int, default=0, help="Stop after N control ticks (0 = unlimited)")
    p.add_argument("--head-camera", choices=("left", "right"), default="left", help="G1 head camera mapped to head_camera")
    p.add_argument("--active-arms", choices=("both", "left", "right"), default="both", help="Which arm(s) to actuate")
    p.add_argument("--urdf", default=None, help="Explicit Galbot G1 URDF path (auto-detects on-robot calibrated URDF)")

    # Async vs sync chunk execution.
    mode_grp = p.add_mutually_exclusive_group()
    mode_grp.add_argument("--async", dest="execution_mode", action="store_const", const="async", help="30 Hz async streaming mode (default)")
    mode_grp.add_argument("--sync", dest="execution_mode", action="store_const", const="sync", help="Synchronous chunk-by-chunk mode")
    p.set_defaults(execution_mode="async")
    p.add_argument("--fps", type=float, default=30.0, help="Robot control loop frequency (Hz)")
    p.add_argument("--refetch-below-ticks", type=int, default=16, help="Async prefetch queue threshold (ticks)")
    p.add_argument(
        "--min-exec-ticks-before-refetch",
        type=int,
        default=14,
        help="Minimum ticks to execute/settle current chunk before launching next async request (prevents period-2 oscillation)",
    )
    p.add_argument("--blend-ticks", type=int, default=4, help="Cosine handover blend window (ticks)")
    p.add_argument("--sync-execute-steps", type=int, default=15, help="Model steps executed per chunk in --sync mode")
    p.add_argument("--sync-settle-max-s", type=float, default=0.25, help="Max pre-fetch gripper settle wait in --sync mode (s; 0 disables)")
    p.add_argument("--no-sync-freeze-gripper", dest="sync_freeze_gripper_on_fetch", action="store_false", default=True, help="Do not freeze mid-stroke gripper before blocking --sync /act calls")
    p.add_argument("--infer-timeout", type=float, default=15.0, help="Background inference watchdog timeout (s)")

    # Startup pose & operator gate.
    p.add_argument("--reset-start-pose", dest="reset_start_pose", action="store_true", default=True, help="Reset robot to standard start pose before live motion")
    p.add_argument("--no-reset-start-pose", dest="reset_start_pose", action="store_false", help="Keep current pose without start-pose reset")
    p.add_argument("--skip-leg-reset", action="store_true", help="Skip leg joint reset during start-pose reset")
    p.add_argument("--yes", "--no-confirm", dest="confirm_before_motion", action="store_false", default=True, help="Skip interactive ENTER confirmation before live motion")

    # Gripper & safety tuning.
    p.add_argument("--gripper-mode", choices=("joint", "command"), default="joint", help="Gripper SDK control path")
    p.add_argument("--gripper-joint-effort", type=float, default=25.0, help="Gripper effort in streaming 'joint' mode")
    p.add_argument("--no-gripper-stall-hold", dest="gripper_hold_on_stall", action="store_false", default=True, help="Disable gripper stall-hold protection")
    p.add_argument("--max-joint-delta", type=float, default=0.05, help="Max per-tick arm joint change (rad)")
    p.add_argument("--soft-limit-margin", type=float, default=0.01, help="Inward URDF soft joint limit margin (rad)")
    p.add_argument("--no-auto-approach", dest="auto_approach_enabled", action="store_false", default=True, help="Disable slow initial auto-approach phase")
    p.add_argument("--soft-tracking-lead", type=float, default=0.20, help="Soft tracking lead clamp (rad)")
    p.add_argument("--hard-tracking-lead", type=float, default=0.35, help="Hard tracking lead abort (rad)")
    p.add_argument("--max-excursion", type=float, default=3.0, help="Max excursion from initial arm pose (rad; 0 disables)")

    # Optional wrist-force hardware safety guard.
    p.add_argument("--ft-calibration", default=None, help="Path to ft_calibration JSON for gravity-compensated force guard")
    p.add_argument("--no-force-guard", dest="force_guard_enabled", action="store_false", default=True, help="Disable hardware wrist-force overload guard")
    p.add_argument("--soft-force-limit", type=float, default=35.0, help="Soft wrist-force dampening threshold (N)")
    p.add_argument("--sustained-force-limit", type=float, default=55.0, help="Sustained wrist-force stop threshold (N)")
    p.add_argument("--hard-force-limit", type=float, default=80.0, help="Instant hard wrist-force stop threshold (N)")

    # Unified logging (single log_dir; JSONL on by default; MCAP optional).
    p.add_argument("--log-dir", default="logs", help="Unified output directory for JSONL and optional MCAP ('' disables)")
    p.add_argument("--log-name-prefix", default="unitas_galbot", help="Auto-generated log filename prefix")
    p.add_argument("--no-log-timestamp", dest="log_add_timestamp", action="store_false", default=True, help="Omit timestamp on JSONL filename (MCAP always keeps timestamp)")
    p.add_argument("--no-jsonl", dest="record_jsonl", action="store_false", default=True, help="Disable per-tick JSONL telemetry")
    p.add_argument("--mcap", "--record-mcap", dest="record_mcap", action="store_true", default=False, help="Enable Foxglove MCAP recording")
    p.add_argument("--mcap-image-mode", choices=("raw", "model_input", "both"), default="raw", help="Camera streams recorded to MCAP")
    p.add_argument("--log-every", type=int, default=15, help="Console diagnostic logging cadence (ticks)")
    p.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return p


def config_from_args(args: argparse.Namespace) -> GalbotClientConfig:
    return GalbotClientConfig(
        host=args.host,
        port=args.port,
        instruction=args.instruction,
        image_size=args.image_size,
        send_depth=args.send_depth,
        http_timeout_s=args.http_timeout,
        warmup_infer=not args.no_warmup,
        dry_run=args.dry_run,
        mock=args.mock,
        duration_s=args.duration,
        max_steps=args.max_steps,
        head_camera=args.head_camera,
        active_arms=args.active_arms,
        urdf_path=args.urdf,
        execution_mode=args.execution_mode,
        control_fps=args.fps,
        refetch_below_ticks=args.refetch_below_ticks,
        min_exec_ticks_before_refetch=args.min_exec_ticks_before_refetch,
        blend_ticks=args.blend_ticks,
        sync_execute_steps=args.sync_execute_steps,
        sync_settle_max_s=args.sync_settle_max_s,
        sync_freeze_gripper_on_fetch=args.sync_freeze_gripper_on_fetch,
        infer_timeout_s=args.infer_timeout,
        reset_start_pose=args.reset_start_pose,
        skip_leg_reset=args.skip_leg_reset,
        confirm_before_motion=args.confirm_before_motion,
        gripper_control_mode=args.gripper_mode,
        gripper_joint_effort=args.gripper_joint_effort,
        gripper_hold_on_stall=args.gripper_hold_on_stall,
        max_joint_delta_rad=args.max_joint_delta,
        soft_limit_margin_rad=args.soft_limit_margin,
        auto_approach_enabled=args.auto_approach_enabled,
        soft_tracking_lead_rad=args.soft_tracking_lead,
        hard_tracking_lead_rad=args.hard_tracking_lead,
        max_excursion_rad=args.max_excursion,
        force_guard_enabled=args.force_guard_enabled,
        ft_calibration_path=args.ft_calibration,
        soft_force_limit_n=args.soft_force_limit,
        sustained_force_limit_n=args.sustained_force_limit,
        hard_force_limit_n=args.hard_force_limit,
        log_dir=args.log_dir,
        log_name_prefix=args.log_name_prefix,
        log_add_timestamp=args.log_add_timestamp,
        record_jsonl=args.record_jsonl,
        record_mcap=args.record_mcap,
        mcap_image_mode=args.mcap_image_mode,
        log_every_n_steps=args.log_every,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s %(asctime)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    cfg = config_from_args(args)
    runner = GalbotUnitasRunner(cfg)
    runner.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
