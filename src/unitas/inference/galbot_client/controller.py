"""Async/sync receding-horizon chunk controller with 15 Hz history sync, IK, and blending."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import GalbotClientConfig
from .kinematics import (
    ChunkIKDiagnostics,
    GalbotBimanualKinematics,
    upsample_eef_chunk,
    upsample_joint_chunk,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CapturedObservation:
    """Synchronized robot observation snapshot captured at one control tick."""

    policy_obs: dict[str, Any]  # Full observation dict (cameras + poses + grippers) for /act
    state_only_obs: dict[str, Any]  # Lightweight state-only dict (no cameras) for /act history
    joint_state_16d: np.ndarray  # float64[16]: [L_q(7), L_grip_m, R_q(7), R_grip_m]
    eef_pose_16d: np.ndarray  # float64[16]: [L_mount_xyzw(7), L_grip_m, R_mount_xyzw(7), R_grip_m]
    left_arm_base_pose: np.ndarray  # float64[4, 4]
    right_arm_base_pose: np.ndarray  # float64[4, 4]
    capture_ms: float = 0.0


@dataclass(frozen=True)
class PlannedTick:
    """One 30 Hz control tick queued from a solved UNITAS action chunk."""

    joint_target_16d: np.ndarray  # float64[16]
    eef_target_16d: np.ndarray  # float64[16]
    chunk_id: int
    step_in_chunk: int
    ik_diag: ChunkIKDiagnostics
    raw_chunk_eef_16d: np.ndarray | None = None  # [H, 16] attached on chunk_step 0 for 3D viz


class UnitasChunkController:
    """Manages UNITAS chunk inference (async or sync), local 7-DoF IK, and 30 Hz playback.

    Key properties:
    - Maintains exact ``model_fps`` (15 Hz) state-only history frames so server-side
      ``GalbotOnlineBatchBuilder.history`` remains gapless and duplicate-free across replans.
    - Runs HTTP ``/act`` + sequential warm-started 7-DoF URDF IK + 30 Hz upsampling in a
      background thread (at most 1 request in flight at a time) so the 30 Hz control loop
      never stalls on the ~500 ms remote GPU RTT.
    - Applies elapsed-tick time alignment and smooth cosine handover blending on the 14 arm
      joints when switching to a newly arrived chunk (grippers switch immediately for crisp grasps).
    - Also supports ``execution_mode="sync"`` for step-by-step receding-horizon execution.
    """

    def __init__(
        self,
        config: GalbotClientConfig,
        kinematics: GalbotBimanualKinematics,
        infer_fn: Callable[[dict[str, Any], str, list[dict[str, Any]]], tuple[np.ndarray, dict[str, float]]],
        *,
        model_fps: float | None = None,
        history_horizon: int = 20,
    ) -> None:
        self.config = config
        self.kinematics = kinematics
        self._infer_fn = infer_fn
        self.model_fps = float(config.model_fps if model_fps is None else model_fps)
        self.control_fps = float(config.control_fps)
        self.history_horizon = max(1, int(history_horizon))
        self._history_stride = max(1, int(round(self.control_fps / self.model_fps)))

        self._lock = threading.Lock()
        self._queue: list[PlannedTick] = []
        self._in_flight: bool = False
        self._request_started_s: float = 0.0
        self._last_ingested_chunk_id: int = -1
        self._active_chunk_id: int = -1
        self._active_chunk_popped_ticks: int = 0
        self._active_chunk_first_pop_step: int | None = None
        self._error: Exception | None = None
        self._chunk_seq: int = 0
        self._pending_history: list[dict[str, Any]] = []
        self._last_history_bucket: int = 0
        self._has_ever_launched: bool = False

        self.current_step: int = 0
        self.requests_launched: int = 0
        self.chunks_ingested: int = 0
        self.chunks_discarded: int = 0
        self.chunk_stats: list[dict[str, Any]] = []
        self._worker_thread: threading.Thread | None = None

    @property
    def in_flight(self) -> bool:
        with self._lock:
            return self._in_flight

    def queue_len(self) -> int:
        with self._lock:
            return len(self._queue)

    def reset(self) -> None:
        with self._lock:
            self._queue.clear()
            self._in_flight = False
            self._request_started_s = 0.0
            self._last_ingested_chunk_id = -1
            self._active_chunk_id = -1
            self._active_chunk_popped_ticks = 0
            self._active_chunk_first_pop_step = None
            self._error = None
            self._chunk_seq = 0
            self._pending_history.clear()
            self._last_history_bucket = 0
            self._has_ever_launched = False
            self.current_step = 0
            self.requests_launched = 0
            self.chunks_ingested = 0
            self.chunks_discarded = 0
            self.chunk_stats.clear()

    def record_state_tick(self, step: int, state_only_obs: dict[str, Any]) -> bool:
        """Sample state-only observations at exact ``model_fps`` (15 Hz) spacing for server history."""
        self.current_step = int(step)
        if step <= 0:
            self._last_history_bucket = 0
            return False
        bucket = int(math.floor(step * self.model_fps / self.control_fps + 1e-9))
        if bucket > self._last_history_bucket:
            self._last_history_bucket = bucket
            with self._lock:
                self._pending_history.append(state_only_obs)
                max_keep = self.history_horizon + 4
                if len(self._pending_history) > max_keep:
                    del self._pending_history[:-max_keep]
            return True
        return False

    def pop(self) -> PlannedTick | None:
        with self._lock:
            if not self._queue:
                return None
            tick = self._queue.pop(0)
            if tick.chunk_id == self._active_chunk_id:
                if self._active_chunk_first_pop_step is None:
                    self._active_chunk_first_pop_step = self.current_step
                self._active_chunk_popped_ticks += 1
            return tick

    def _is_model_boundary(self, step: int) -> bool:
        if step == 0 or self._history_stride <= 1:
            return True
        return (step % self._history_stride) == 0

    def _solve_and_upsample(
        self,
        actions_eef_16d: np.ndarray,
        captured: CapturedObservation,
        *,
        sync_trim: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, ChunkIKDiagnostics]:
        cfg = self.config
        q_seed_14 = np.concatenate([captured.joint_state_16d[0:7], captured.joint_state_16d[8:15]])
        joint_chunk_16d, ik_diag = self.kinematics.solve_chunk_ik(
            actions_eef_16d,
            q_seed_14,
            left_arm_base_pose=captured.left_arm_base_pose,
            right_arm_base_pose=captured.right_arm_base_pose,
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
        if sync_trim:
            n_exec = min(len(joint_chunk_16d), int(cfg.sync_execute_steps))
            joint_chunk_16d = joint_chunk_16d[:n_exec]
            actions_eef_16d = actions_eef_16d[:n_exec]

        up_joints = upsample_joint_chunk(
            captured.joint_state_16d,
            joint_chunk_16d,
            model_fps=self.model_fps,
            control_fps=self.control_fps,
        )
        up_eef = upsample_eef_chunk(
            captured.eef_pose_16d,
            actions_eef_16d,
            model_fps=self.model_fps,
            control_fps=self.control_fps,
        )
        return up_joints, up_eef, ik_diag

    def _ingest_chunk(
        self,
        *,
        chunk_id: int,
        launch_step: int,
        up_joints: np.ndarray,
        up_eef: np.ndarray,
        raw_chunk_eef_16d: np.ndarray,
        ik_diag: ChunkIKDiagnostics,
        info: dict[str, Any],
        apply_time_align: bool,
    ) -> None:
        with self._lock:
            if chunk_id <= self._last_ingested_chunk_id:
                self.chunks_discarded += 1
                info["discarded"] = "stale_chunk_id"
                self.chunk_stats.append(info)
                return

            self._last_ingested_chunk_id = chunk_id
            self._active_chunk_id = chunk_id
            self._active_chunk_popped_ticks = 0
            self._active_chunk_first_pop_step = None
            elapsed = max(0, self.current_step - launch_step) if apply_time_align else 0
            n_total = len(up_joints)
            if elapsed >= n_total:
                logger.warning(
                    "[UnitasChunkController] Chunk #%d arrived late (elapsed=%d >= chunk_ticks=%d); "
                    "using final waypoint",
                    chunk_id,
                    elapsed,
                    n_total,
                )
                start_idx = n_total - 1
            else:
                start_idx = elapsed

            new_joints = up_joints[start_idx:].copy()
            new_eef = up_eef[start_idx:].copy()

            # Smooth cosine handover blend on the 14 arm joints if an old queue tail remains.
            old_tail = self._queue
            blend_n = min(int(self.config.blend_ticks), len(old_tail), len(new_joints))
            arm_indices = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14)
            seam_jump_rad = 0.0
            if old_tail and len(new_joints) > 0:
                seam_jump_rad = float(
                    np.max(np.abs(new_joints[0, list(arm_indices)] - old_tail[0].joint_target_16d[list(arm_indices)]))
                )
            if blend_n > 0:
                for i in range(blend_n):
                    w_new = 0.5 * (1.0 - math.cos(math.pi * (i + 1) / (blend_n + 1)))
                    old_j = old_tail[i].joint_target_16d
                    for idx in arm_indices:
                        new_joints[i, idx] = (1.0 - w_new) * old_j[idx] + w_new * new_joints[i, idx]

            self._queue = [
                PlannedTick(
                    joint_target_16d=new_joints[i],
                    eef_target_16d=new_eef[i],
                    chunk_id=chunk_id,
                    step_in_chunk=i,
                    ik_diag=ik_diag,
                    raw_chunk_eef_16d=raw_chunk_eef_16d if i == 0 else None,
                )
                for i in range(len(new_joints))
            ]
            self.chunks_ingested += 1
            info.update(
                ingest_step=self.current_step,
                elapsed_ticks=elapsed,
                queued_ticks=len(self._queue),
                blend_ticks=blend_n,
                seam_jump_rad=round(seam_jump_rad, 4),
                ik_ms=round(ik_diag.total_solve_ms, 2),
                ik_max_pos_mm=round(ik_diag.max_pos_err_m * 1000.0, 2),
                ik_max_rot_deg=round(math.degrees(ik_diag.max_rot_err_rad), 2),
                ik_max_jump_rad=round(ik_diag.max_step_jump_rad, 4),
            )
            self.chunk_stats.append(info)

    def fetch_sync(
        self,
        step: int,
        capture_fn: Callable[[], CapturedObservation],
    ) -> dict[str, Any]:
        """Blocking chunk fetch + IK + upsampling for ``execution_mode='sync'``."""
        self.current_step = int(step)
        with self._lock:
            chunk_id = self._chunk_seq
            self._chunk_seq += 1
            self.requests_launched += 1
            history = list(self._pending_history[-self.history_horizon :]) if self._has_ever_launched else []
            self._pending_history.clear()
            self._has_ever_launched = True

        captured = capture_fn()
        actions_eef_16d, timing = self._infer_fn(captured.policy_obs, self.config.instruction, history)
        up_joints, up_eef, ik_diag = self._solve_and_upsample(actions_eef_16d, captured, sync_trim=True)

        info: dict[str, Any] = {
            "chunk_id": chunk_id,
            "launch_step": int(step),
            "history_len": len(history),
            "capture_ms": round(captured.capture_ms, 2),
            **timing,
        }
        self._ingest_chunk(
            chunk_id=chunk_id,
            launch_step=int(step),
            up_joints=up_joints,
            up_eef=up_eef,
            raw_chunk_eef_16d=actions_eef_16d.astype(np.float64),
            ik_diag=ik_diag,
            info=info,
            apply_time_align=False,
        )
        return info

    def maybe_launch_async(
        self,
        step: int,
        capture_fn: Callable[[], CapturedObservation],
    ) -> bool:
        """Launch one non-blocking background inference + IK job when the queue drops below threshold."""
        self.current_step = int(step)
        with self._lock:
            if self._in_flight:
                return False
            qlen = len(self._queue)
            if qlen > self.config.refetch_below_ticks:
                return False
            # Anti-oscillation gate: never capture the next observation until the current chunk has
            # executed (or settled after a short late chunk) for at least min_exec_ticks_before_refetch
            # ticks. Prevents period-2 ping-pong limit cycles when RTT consumes ~half the chunk horizon.
            if self._active_chunk_first_pop_step is None:
                exec_ticks = 0
            else:
                exec_ticks = max(
                    self._active_chunk_popped_ticks,
                    max(0, int(step) - self._active_chunk_first_pop_step),
                )
            min_exec = int(self.config.min_exec_ticks_before_refetch)
            if self._has_ever_launched and min_exec > 0 and exec_ticks < min_exec:
                return False
            # Align launches to exact 15 Hz model boundaries unless queue is critically low.
            if (
                self._has_ever_launched
                and qlen > max(0, self.config.refetch_below_ticks - self._history_stride)
                and not self._is_model_boundary(step)
            ):
                return False
            self._in_flight = True
            self._request_started_s = time.perf_counter()
            chunk_id = self._chunk_seq
            self._chunk_seq += 1
            self.requests_launched += 1
            history = list(self._pending_history[-self.history_horizon :]) if self._has_ever_launched else []
            self._pending_history.clear()
            self._has_ever_launched = True

        try:
            captured = capture_fn()
        except Exception:
            with self._lock:
                self._in_flight = False
            raise

        info: dict[str, Any] = {
            "chunk_id": chunk_id,
            "launch_step": int(step),
            "exec_ticks_at_launch": int(exec_ticks),
            "history_len": len(history),
            "capture_ms": round(captured.capture_ms, 2),
        }

        def _worker() -> None:
            try:
                actions_eef_16d, timing = self._infer_fn(
                    captured.policy_obs,
                    self.config.instruction,
                    history,
                )
                info.update(timing)
                up_joints, up_eef, ik_diag = self._solve_and_upsample(
                    actions_eef_16d,
                    captured,
                    sync_trim=False,
                )
                self._ingest_chunk(
                    chunk_id=chunk_id,
                    launch_step=int(step),
                    up_joints=up_joints,
                    up_eef=up_eef,
                    raw_chunk_eef_16d=actions_eef_16d.astype(np.float64),
                    ik_diag=ik_diag,
                    info=info,
                    apply_time_align=True,
                )
            except Exception as exc:
                info["error"] = repr(exc)
                with self._lock:
                    self._error = exc
                    self.chunk_stats.append(info)
            finally:
                with self._lock:
                    self._in_flight = False

        thread = threading.Thread(target=_worker, name=f"unitas-infer-{chunk_id}", daemon=True)
        self._worker_thread = thread
        thread.start()
        return True

    def wait_for_initial_chunk(self, timeout_s: float | None = None) -> None:
        """Block until the first chunk arrives (or fail fast on error / timeout)."""
        limit = self.config.infer_timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.perf_counter() + limit
        while time.perf_counter() < deadline:
            self.check_watchdog()
            if self.queue_len() > 0:
                return
            time.sleep(0.005)
        raise TimeoutError(f"Initial UNITAS action chunk did not arrive within {limit:.1f}s")

    def raise_if_failed(self) -> None:
        with self._lock:
            err = self._error
        if err is not None:
            raise RuntimeError(f"UNITAS background inference failed: {err}") from err

    def check_watchdog(self) -> None:
        with self._lock:
            if self._in_flight and (time.perf_counter() - self._request_started_s) > self.config.infer_timeout_s:
                raise TimeoutError(
                    f"UNITAS inference did not return within {self.config.infer_timeout_s:.1f}s (watchdog)"
                )
        self.raise_if_failed()

    def join_worker(self, timeout_s: float = 2.0) -> None:
        thread = self._worker_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
