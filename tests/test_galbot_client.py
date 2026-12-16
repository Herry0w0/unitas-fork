"""Comprehensive unit & integration tests for the Galbot G1 UNITAS client."""

from __future__ import annotations

import json
import math
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from unitas.inference.galbot_client import (
    DEFAULT_START_POSE_LEFT_ARM,
    DEFAULT_START_POSE_LEG,
    DEFAULT_START_POSE_RIGHT_ARM,
    CausalWristForceFilter,
    GalbotBimanualKinematics,
    GalbotClientConfig,
    GalbotSafetyGuard,
    GalbotUnitasMcapRecorder,
    GalbotUnitasRunner,
    McapTickPayload,
    MockGalbotG1Hardware,
    SafetyViolationError,
    UnitasChunkController,
    assemble_16d,
    build_arg_parser,
    build_rollout_log_paths,
    config_from_args,
    dumps_json_numpy,
    matrix_to_pose_xyzw,
    pose_xyzw_to_matrix,
    resize_rgb_and_intrinsic,
    slerp_quat_xyzw,
    so3_log,
    upsample_eef_chunk,
    upsample_joint_chunk,
)
from unitas.inference.galbot_client.protocol import ServerProtocolInfo


class TestKinematicsAndIK(unittest.TestCase):
    def setUp(self) -> None:
        self.kin = GalbotBimanualKinematics(soft_limit_margin_rad=0.01)
        self.t_lb, self.t_rb = self.kin.arm_base_poses_from_leg(
            np.asarray(DEFAULT_START_POSE_LEG, dtype=np.float64)
        )

    def test_so3_log_matches_scipy(self) -> None:
        rng = np.random.default_rng(42)
        for _ in range(25):
            rv = rng.uniform(-1.0, 1.0, size=3)
            rv = rv / np.linalg.norm(rv) * rng.uniform(0.0, math.pi - 1e-3)
            rot = Rotation.from_rotvec(rv).as_matrix()
            got = so3_log(rot)
            np.testing.assert_allclose(got, rv, atol=1e-6)
        # Near-zero stability
        np.testing.assert_allclose(so3_log(np.eye(3)), np.zeros(3), atol=1e-12)

    def test_analytical_jacobian_matches_finite_difference(self) -> None:
        q = np.asarray(DEFAULT_START_POSE_LEFT_ARM, dtype=np.float64)
        t0, jac = self.kin.left.fk_and_jacobian(q, arm_base_pose=self.t_lb)
        eps = 1e-6
        jac_fd = np.zeros((6, 7), dtype=np.float64)
        for i in range(7):
            qp = q.copy()
            qm = q.copy()
            qp[i] += eps
            qm[i] -= eps
            tp = self.kin.left.fk(qp, arm_base_pose=self.t_lb)
            tm = self.kin.left.fk(qm, arm_base_pose=self.t_lb)
            jac_fd[0:3, i] = (tp[:3, 3] - tm[:3, 3]) / (2.0 * eps)
            jac_fd[3:6, i] = so3_log(tp[:3, :3] @ tm[:3, :3].T) / (2.0 * eps)
        np.testing.assert_allclose(jac, jac_fd, atol=1e-5)

    def test_ik_roundtrip_and_trajectory_smoothness(self) -> None:
        q_l0 = np.asarray(DEFAULT_START_POSE_LEFT_ARM, dtype=np.float64)
        q_r0 = np.asarray(DEFAULT_START_POSE_RIGHT_ARM, dtype=np.float64)
        q_seed = np.concatenate([q_l0, q_r0])

        # Generate a 20-step smooth target EEF trajectory by moving joints slightly.
        actions = np.zeros((20, 16), dtype=np.float64)
        for k in range(20):
            s = (k + 1) / 20.0
            ql = q_l0 + np.array([0.05, 0.08, -0.06, 0.07, 0.04, 0.03, -0.05]) * s
            qr = q_r0 + np.array([-0.05, -0.08, 0.06, -0.07, -0.04, -0.03, 0.05]) * s
            actions[k, 0:7] = matrix_to_pose_xyzw(self.kin.left.fk(ql, arm_base_pose=self.t_lb))
            actions[k, 7] = 0.10 - 0.05 * s
            actions[k, 8:15] = matrix_to_pose_xyzw(self.kin.right.fk(qr, arm_base_pose=self.t_rb))
            actions[k, 15] = 0.10

        q_chunk, diag = self.kin.solve_chunk_ik(
            actions,
            q_seed,
            left_arm_base_pose=self.t_lb,
            right_arm_base_pose=self.t_rb,
        )
        self.assertEqual(q_chunk.shape, (20, 16))
        self.assertTrue(diag.all_converged)
        self.assertLess(diag.max_pos_err_m, 5e-4)
        self.assertLess(diag.max_rot_err_rad, 2e-3)
        self.assertLess(diag.max_step_jump_rad, 0.05)

        # Verify upsampling 15 Hz -> 30 Hz yields 40 smooth ticks.
        start_16d = assemble_16d(q_seed, 0.10, 0.10).astype(np.float64)
        up_j = upsample_joint_chunk(start_16d, q_chunk, model_fps=15.0, control_fps=30.0)
        self.assertEqual(up_j.shape, (40, 16))
        np.testing.assert_allclose(up_j[1], q_chunk[0], atol=1e-9)
        np.testing.assert_allclose(up_j[-1], q_chunk[-1], atol=1e-9)

        start_eef = np.zeros(16, dtype=np.float64)
        start_eef[0:7] = matrix_to_pose_xyzw(self.kin.left.fk(q_l0, arm_base_pose=self.t_lb))
        start_eef[7] = 0.10
        start_eef[8:15] = matrix_to_pose_xyzw(self.kin.right.fk(q_r0, arm_base_pose=self.t_rb))
        start_eef[15] = 0.10
        up_e = upsample_eef_chunk(start_eef, actions, model_fps=15.0, control_fps=30.0)
        self.assertEqual(up_e.shape, (40, 16))
        np.testing.assert_allclose(up_e[-1, 0:3], actions[-1, 0:3], atol=1e-9)

    def test_ik_rejects_unreachable_pose(self) -> None:
        q_seed = np.concatenate([DEFAULT_START_POSE_LEFT_ARM, DEFAULT_START_POSE_RIGHT_ARM])
        bad_action = np.zeros((1, 16), dtype=np.float64)
        bad_action[0, 0:7] = [3.5, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]  # 3.5 m away!
        bad_action[0, 8:15] = matrix_to_pose_xyzw(
            self.kin.right.fk(np.asarray(DEFAULT_START_POSE_RIGHT_ARM), arm_base_pose=self.t_rb)
        )
        with self.assertRaises(RuntimeError):
            self.kin.solve_chunk_ik(
                bad_action,
                q_seed,
                left_arm_base_pose=self.t_lb,
                right_arm_base_pose=self.t_rb,
                max_pos_err_m=0.03,
            )

    def test_slerp_shortest_arc(self) -> None:
        q0 = np.array([0.0, 0.0, 0.0, 1.0])
        q1 = -q0  # Antipolar identical rotation
        q_mid = slerp_quat_xyzw(q0, q1, 0.5)
        self.assertAlmostEqual(abs(float(np.dot(q_mid, q0))), 1.0, places=6)


class TestProtocolHelpers(unittest.TestCase):
    def test_dumps_json_numpy_wire_format(self) -> None:
        arr = np.arange(6, dtype=np.float32).reshape(2, 3)
        encoded = dumps_json_numpy({"a": arr, "b": np.float32(1.5), "c": np.int64(7)})
        parsed = json.loads(encoded)
        self.assertIn("__numpy__", parsed["a"])
        self.assertEqual(parsed["a"]["dtype"], "float32")
        self.assertEqual(parsed["a"]["shape"], [2, 3])
        self.assertAlmostEqual(parsed["b"], 1.5, places=6)
        self.assertEqual(parsed["c"], 7)

    def test_resize_rgb_and_intrinsic_scaling(self) -> None:
        rgb = np.full((480, 640, 3), 100, dtype=np.uint8)
        k = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        depth = np.full((480, 640), 1200, dtype=np.uint16)
        rgb_r, k_r, depth_r = resize_rgb_and_intrinsic(rgb, k, image_size=224, depth_hw=depth)
        self.assertEqual(rgb_r.shape, (224, 224, 3))
        self.assertEqual(depth_r.shape, (224, 224))
        self.assertAlmostEqual(float(k_r[0, 0]), 400.0 * 224.0 / 640.0, places=4)
        self.assertAlmostEqual(float(k_r[1, 1]), 400.0 * 224.0 / 480.0, places=4)
        self.assertAlmostEqual(float(k_r[0, 2]), 112.0, places=4)
        self.assertAlmostEqual(float(k_r[1, 2]), 112.0, places=4)


class TestControllerAsyncAndHistory(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = GalbotClientConfig(
            mock=True,
            dry_run=False,
            control_fps=30.0,
            model_fps=15.0,
            refetch_below_ticks=24,
            blend_ticks=4,
            log_dir=None,
            warmup_infer=False,
        )
        self.kin = GalbotBimanualKinematics(soft_limit_margin_rad=0.01)
        self.mock_hw = MockGalbotG1Hardware(self.cfg, self.kin)
        self.mock_hw.connect()

    def test_async_time_alignment_blending_and_15hz_history(self) -> None:
        received_calls: list[tuple[dict, list[dict]]] = []
        gate = threading.Event()

        def fake_infer(obs: dict, instruction: str, history: list[dict]):
            del instruction
            received_calls.append((obs, list(history)))
            gate.wait(timeout=5.0)
            # Predict 20 smooth 15 Hz steps slightly advancing +x on left arm.
            lp = np.asarray(obs["left_mount_pose_base_link"], dtype=np.float64)
            rp = np.asarray(obs["right_mount_pose_base_link"], dtype=np.float64)
            chunk = np.zeros((20, 16), dtype=np.float32)
            for k in range(20):
                p_l = lp.copy()
                p_l[0] += 0.002 * (k + 1)
                chunk[k, 0:7] = p_l
                chunk[k, 7] = 0.08
                chunk[k, 8:15] = rp
                chunk[k, 15] = 0.10
            return chunk, {"serialize_ms": 0.5, "http_ms": 5.0, "payload_kb": 100.0}

        ctl = UnitasChunkController(self.cfg, self.kin, fake_infer, model_fps=15.0, history_horizon=20)

        # Chunk 0 at step 0: empty history
        gate.set()
        self.assertTrue(ctl.maybe_launch_async(0, self.mock_hw.capture_policy_observation))
        ctl.wait_for_initial_chunk(timeout_s=5.0)
        self.assertEqual(ctl.queue_len(), 40)
        self.assertEqual(len(received_calls[0][1]), 0)

        # Advance 16 ticks (0..15): 15 Hz boundary ticks are 2, 4, 6, 8, 10, 12, 14, 16.
        for step in range(16):
            snap = self.mock_hw.read_state_snapshot()
            ctl.record_state_tick(step, snap.state_only_obs)
            tick = ctl.pop()
            self.assertIsNotNone(tick)
            self.mock_hw.send_arm_positions(
                np.concatenate([tick.joint_target_16d[0:7], tick.joint_target_16d[8:15]])
            )

        # At step 16, queue has 24 ticks (<= refetch_below_ticks=24) and step=16 is a 15 Hz boundary!
        snap16 = self.mock_hw.read_state_snapshot()
        ctl.record_state_tick(16, snap16.state_only_obs)
        gate.clear()
        self.assertTrue(ctl.maybe_launch_async(16, lambda: self.mock_hw.capture_policy_observation(snapshot=snap16)))
        # While in flight, advance 6 ticks (steps 16..21)
        for s in range(16, 22):
            ctl.current_step = s
            ctl.pop()
        ctl.current_step = 22
        gate.set()
        deadline = time.perf_counter() + 5.0
        while ctl.chunks_ingested < 2 and time.perf_counter() < deadline:
            time.sleep(0.005)
        ctl.raise_if_failed()

        self.assertEqual(ctl.chunks_ingested, 2)
        # History sent on call 2 must have exactly 8 frames (ticks 2,4,6,8,10,12,14,16 -> 15 Hz spacing!)
        self.assertEqual(len(received_calls[1][1]), 8)
        # Elapsed = 22 - 16 = 6 ticks -> remaining queued ticks = 40 - 6 = 34
        self.assertEqual(ctl.chunk_stats[-1]["elapsed_ticks"], 6)
        self.assertEqual(ctl.chunk_stats[-1]["queued_ticks"], 34)
        self.assertEqual(ctl.chunk_stats[-1]["blend_ticks"], 4)

    def test_sync_mode_fetches_exact_steps(self) -> None:
        cfg_sync = GalbotClientConfig(
            mock=True,
            execution_mode="sync",
            control_fps=30.0,
            model_fps=15.0,
            sync_execute_steps=8,
            log_dir=None,
            warmup_infer=False,
        )

        def fake_infer(obs, instruction, history):
            del instruction, history
            lp = np.asarray(obs["left_mount_pose_base_link"], dtype=np.float32)
            rp = np.asarray(obs["right_mount_pose_base_link"], dtype=np.float32)
            chunk = np.tile(np.concatenate([lp, [0.1], rp, [0.1]]), (20, 1)).astype(np.float32)
            return chunk, {"serialize_ms": 0.1, "http_ms": 1.0, "payload_kb": 10.0}

        ctl = UnitasChunkController(cfg_sync, self.kin, fake_infer, model_fps=15.0)
        ctl.fetch_sync(0, self.mock_hw.capture_policy_observation)
        # 8 steps at 15 Hz upsampled to 30 Hz = 16 ticks
        self.assertEqual(ctl.queue_len(), 16)

    def test_async_min_exec_ticks_blocks_period2_oscillation_and_starvation_cascade(self) -> None:
        cfg = GalbotClientConfig(
            mock=True,
            dry_run=False,
            control_fps=30.0,
            model_fps=15.0,
            refetch_below_ticks=20,
            min_exec_ticks_before_refetch=10,
            blend_ticks=4,
            log_dir=None,
            warmup_infer=False,
        )
        gate = threading.Event()
        calls: list[int] = []

        def fake_infer(obs: dict, instruction: str, history: list[dict]):
            del instruction, history
            calls.append(len(calls))
            gate.wait(timeout=5.0)
            lp = np.asarray(obs["left_mount_pose_base_link"], dtype=np.float32)
            rp = np.asarray(obs["right_mount_pose_base_link"], dtype=np.float32)
            chunk = np.tile(np.concatenate([lp, [0.1], rp, [0.1]]), (20, 1)).astype(np.float32)
            return chunk, {"serialize_ms": 0.1, "http_ms": 5.0, "payload_kb": 10.0}

        ctl = UnitasChunkController(cfg, self.kin, fake_infer, model_fps=15.0)

        # Chunk 0 arrives at step 0 with 40 ticks.
        gate.set()
        self.assertTrue(ctl.maybe_launch_async(0, self.mock_hw.capture_policy_observation))
        ctl.wait_for_initial_chunk(timeout_s=5.0)
        self.assertEqual(ctl.queue_len(), 40)

        # Pop 20 ticks (steps 0..19) so qlen=20 <= refetch_below_ticks=20 and exec_ticks=20 >= 10.
        for s in range(20):
            ctl.current_step = s
            ctl.pop()

        # Launch chunk 1 at step 20 and simulate high RTT (24 ticks elapsed -> arrives at step 44 with 16 ticks <= 20!).
        gate.clear()
        self.assertTrue(ctl.maybe_launch_async(20, self.mock_hw.capture_policy_observation))
        for s in range(20, 44):
            ctl.current_step = s
            ctl.pop()
        ctl.current_step = 44
        gate.set()
        deadline = time.perf_counter() + 5.0
        while ctl.chunks_ingested < 2 and time.perf_counter() < deadline:
            time.sleep(0.005)
        ctl.raise_if_failed()
        self.assertEqual(ctl.queue_len(), 16)

        # Even though qlen=16 <= refetch_below_ticks=20, chunk 1 has executed 0 ticks: MUST NOT relaunch immediately!
        for k in range(10):
            step = 44 + k
            self.assertFalse(
                ctl.maybe_launch_async(step, self.mock_hw.capture_policy_observation),
                f"Should block relaunch at exec_ticks={k} < min_exec=10",
            )
            ctl.pop()

        # At step 54 (after 10 ticks executed on chunk 1), relaunch MUST be allowed!
        gate.clear()
        self.assertTrue(ctl.maybe_launch_async(54, self.mock_hw.capture_policy_observation))

        # Now simulate extreme RTT spike (elapsed=42 >= 40 -> chunk 2 arrives with only 1 tick!).
        for s in range(54, 96):
            ctl.current_step = s
            ctl.pop()
        ctl.current_step = 96
        gate.set()
        deadline = time.perf_counter() + 5.0
        while ctl.chunks_ingested < 3 and time.perf_counter() < deadline:
            time.sleep(0.005)
        ctl.raise_if_failed()
        self.assertEqual(ctl.queue_len(), 1)
        self.assertEqual(ctl.chunk_stats[-1]["exec_ticks_at_launch"], 10)

        # Pop the single tick of chunk 2 at step 96, then hold for 9 ticks (97..105): MUST still wait 10 ticks!
        self.assertFalse(ctl.maybe_launch_async(96, self.mock_hw.capture_policy_observation))
        self.assertIsNotNone(ctl.pop())
        self.assertEqual(ctl.queue_len(), 0)
        for k in range(1, 10):
            self.assertFalse(
                ctl.maybe_launch_async(96 + k, self.mock_hw.capture_policy_observation),
                f"Should still settle after 1-tick late chunk at k={k}",
            )
        # At step 106 (10 ticks after first pop of chunk 2), launch is unblocked.
        self.assertTrue(ctl.maybe_launch_async(106, self.mock_hw.capture_policy_observation))
        ctl.join_worker(timeout_s=5.0)
        ctl.raise_if_failed()


class TestSafetyAndLogging(unittest.TestCase):
    def test_safety_guard_tiered_limits_force_and_stall_hold(self) -> None:
        cfg = GalbotClientConfig(
            control_fps=30.0,
            auto_approach_enabled=True,
            auto_approach_speed_rad_s=0.30,
            max_joint_delta_rad=0.05,
            soft_tracking_lead_rad=0.20,
            hard_tracking_lead_rad=0.35,
            soft_force_limit_n=35.0,
            sustained_force_limit_n=55.0,
            max_consecutive_force_violations=3,
            hard_force_limit_n=80.0,
            gripper_control_mode="joint",
            gripper_hold_on_stall=True,
            gripper_hold_window=4,
            gripper_hold_quiet_ticks=2,
        )
        guard = GalbotSafetyGuard(cfg)
        meas = np.zeros(16, dtype=np.float64)
        meas[7] = 0.04
        meas[15] = 0.10

        # Auto-approach caps step to 0.30 / 30 = 0.01 rad
        tgt = meas.copy()
        tgt[0] = 0.5
        res = guard.evaluate(tgt, meas, wrist_force_norm_lr=(5.0, 5.0))
        self.assertEqual(res.phase, "auto_approach")
        self.assertAlmostEqual(float(res.arm_cmd_14[0]), 0.01, places=5)
        guard.commit(res, meas)

        # Soft force dampens left arm velocity by force_soft_step_scale (0.25)
        res2 = guard.evaluate(tgt, meas, wrist_force_norm_lr=(40.0, 5.0))
        self.assertTrue(res2.hit_soft_force_limit)
        self.assertAlmostEqual(float(res2.arm_cmd_14[0] - res.arm_cmd_14[0]), 0.0025, places=5)
        guard.commit(res2, meas)

        # Hard wrist force triggers SafetyViolationError immediately
        with self.assertRaises(SafetyViolationError):
            guard.evaluate(tgt, meas, wrist_force_norm_lr=(85.0, 5.0))

        # Gripper stall-hold triggers after window=4 ticks of plateau + deep close
        guard.reset()
        tgt_close = meas.copy()
        tgt_close[7] = 0.0  # 40mm below measured 40mm
        for i in range(6):
            r = guard.evaluate(tgt_close, meas, wrist_force_norm_lr=(0.0, 0.0))
            guard.commit(r, meas)
            if i >= 3:
                self.assertTrue(r.left_gripper_plan.stall_hold_active)
            if i == 5:
                self.assertTrue(r.left_gripper_plan.quiet_skipped)
                self.assertFalse(r.send_left_gripper)

        # Release intent immediately exits stall-hold
        tgt_open = meas.copy()
        tgt_open[7] = 0.09
        r_open = guard.evaluate(tgt_open, meas, wrist_force_norm_lr=(0.0, 0.0))
        self.assertFalse(r_open.left_gripper_plan.stall_hold_active)
        self.assertTrue(r_open.send_left_gripper)

    def test_soft_force_dampens_small_press_yields_sustained_and_relieves_hold(self) -> None:
        cfg = GalbotClientConfig(
            control_fps=30.0,
            auto_approach_enabled=False,
            max_joint_delta_rad=0.05,
            soft_force_limit_n=35.0,
            force_soft_step_scale=0.25,
            sustained_force_limit_n=55.0,
            max_consecutive_force_violations=3,
            hard_force_limit_n=80.0,
        )
        guard = GalbotSafetyGuard(cfg)
        meas = np.zeros(16, dtype=np.float64)
        meas[7] = 0.10
        meas[15] = 0.10

        # 1. Establish initial penetrating command on right arm joint 0 (index 8 in 16D, index 7 in 14D).
        tgt_init = meas.copy()
        tgt_init[8] = 0.020
        r0 = guard.evaluate(tgt_init, meas, wrist_force_norm_lr=(0.0, 10.0))
        guard.commit(r0, meas)
        self.assertAlmostEqual(float(r0.arm_cmd_14[7]), 0.020, places=5)

        # 2. Slow press (delta = +0.004 rad/tick << 0.05 * 0.25 = 0.0125) under 40 N soft force:
        #    MUST be attenuated 4x to +0.001 rad/tick instead of passing through unattenuated!
        tgt_press = meas.copy()
        tgt_press[8] = 0.024
        r1 = guard.evaluate(tgt_press, meas, wrist_force_norm_lr=(0.0, 40.0))
        self.assertTrue(r1.hit_soft_force_limit)
        self.assertAlmostEqual(float(r1.arm_cmd_14[7] - r0.arm_cmd_14[7]), 0.001, places=5)
        guard.commit(r1, meas)

        # 3. Sustained warning tier (60 N > 55 N, tick 1 of 3 before trip):
        #    Overloaded right arm actively yields back toward meas_arm (0.0) instead of pushing deeper!
        r2 = guard.evaluate(tgt_press, meas, wrist_force_norm_lr=(0.0, 60.0))
        self.assertEqual(r2.consecutive_force_violations, 1)
        self.assertAlmostEqual(float(r2.arm_cmd_14[7]), 0.0, places=5)
        guard.commit(r2, meas)

        # 4. Hold phase under normal force keeps last_cmd_arm; under soft-force overload (>35 N)
        #    relieves back toward meas_arm instead of pressing with stale last_cmd_arm.
        guard.reset()
        r_push = guard.evaluate(tgt_init, meas, wrist_force_norm_lr=(0.0, 10.0))
        guard.commit(r_push, meas)
        r_hold_ok = guard.evaluate(meas, meas, hold=True, wrist_force_norm_lr=(0.0, 10.0))
        self.assertAlmostEqual(float(r_hold_ok.arm_cmd_14[7]), 0.020, places=5)
        r_hold_overload = guard.evaluate(meas, meas, hold=True, wrist_force_norm_lr=(0.0, 45.0))
        self.assertTrue(r_hold_overload.hit_soft_force_limit)
        self.assertAlmostEqual(float(r_hold_overload.arm_cmd_14[7]), 0.0, places=5)
        self.assertAlmostEqual(r_hold_overload.max_cmd_delta_rad, 0.020, places=5)

        # 5. Sustained overload still trips SafetyViolationError on the 3rd consecutive tick.
        guard.commit(r_hold_overload, meas)  # 45 N -> 0 consecutive sustained
        for _ in range(2):
            r_warn = guard.evaluate(tgt_press, meas, wrist_force_norm_lr=(0.0, 60.0))
            guard.commit(r_warn, meas)
        with self.assertRaises(SafetyViolationError):
            guard.evaluate(tgt_press, meas, wrist_force_norm_lr=(0.0, 60.0))

    def test_sync_settle_freeze_and_post_pause_fresh_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = GalbotClientConfig(
                mock=True,
                dry_run=False,
                execution_mode="sync",
                control_fps=60.0,
                model_fps=15.0,
                sync_execute_steps=2,  # 8 ticks per chunk at 60 Hz / 15 Hz
                sync_settle_max_s=0.05,
                sync_settle_gripper_tol_m=0.003,
                sync_settle_poll_s=0.01,
                sync_freeze_gripper_on_fetch=True,
                max_steps=10,
                warmup_infer=False,
                log_dir=tmp,
                record_jsonl=True,
                record_mcap=False,
            )
            kin = GalbotBimanualKinematics(soft_limit_margin_rad=0.01)

            class _LaggyGripperMockHW(MockGalbotG1Hardware):
                def __init__(self) -> None:
                    super().__init__(cfg, kin)
                    self.sent_right_plans: list[tuple[float, float, float]] = []

                def send_grippers(self, left_plan, right_plan) -> None:
                    if left_plan is not None and left_plan.should_send:
                        self._state_16d[7] = left_plan.width_m
                    if right_plan is not None and right_plan.should_send:
                        self.sent_right_plans.append(
                            (right_plan.width_m, right_plan.velocity_mps, right_plan.effort)
                        )
                        if right_plan.width_m < 0.07:
                            # Mid-stroke lag: only budged 5mm from 0.100 -> 0.095 while commanded 0.050.
                            self._state_16d[15] = 0.095

            hw = _LaggyGripperMockHW()
            obs_gR_sent_to_server: list[float] = []

            class _FakeSyncClient:
                base_url = "http://fake:8000"

                def verify_server(self, *, send_depth: bool = False) -> ServerProtocolInfo:
                    del send_depth
                    return ServerProtocolInfo(
                        domain="galbot",
                        checkpoint="test.pt",
                        checkpoint_sha256="abc",
                        execute_steps=20,
                        prediction_horizon=20,
                        history_horizon=20,
                        model_fps=15.0,
                        depth_mode="depth_free",
                        action_format="test",
                        raw_health={},
                    )

                def reset(self) -> None:
                    pass

                def act(self, obs, instruction, history):
                    del instruction, history
                    obs_gR_sent_to_server.append(float(obs["right_gripper_width_m"]))
                    lp = np.asarray(obs["left_mount_pose_base_link"], dtype=np.float32)
                    rp = np.asarray(obs["right_mount_pose_base_link"], dtype=np.float32)
                    # On call 0 command right gripper to 0.050m; on call 1 simulate post-pause drift to 0.088m
                    # right before returning to prove runner re-reads fresh snap AFTER fetch_sync().
                    if len(obs_gR_sent_to_server) == 1:
                        target_gr = 0.050
                    else:
                        hw._state_16d[15] = 0.088
                        target_gr = float(obs["right_gripper_width_m"])
                    chunk = np.tile(np.concatenate([lp, [0.1], rp, [target_gr]]), (20, 1)).astype(np.float32)
                    return chunk, {"serialize_ms": 0.1, "http_ms": 1.0, "payload_kb": 10.0}

                def close(self) -> None:
                    pass

            runner = GalbotUnitasRunner(cfg, server_client=_FakeSyncClient(), hardware=hw, kinematics=kin)  # type: ignore[arg-type]
            summary = runner.run()
            self.assertEqual(summary["steps"], 10)
            # Chunk 1 fetch at step 8 (9th tick, index 8) must have sent a pre-fetch freeze hold plan
            # (hold velocity + hold effort) at 0.094m (0.095 - 0.001 hold margin since closing) BEFORE /act!
            freeze_plans = [
                p for p in hw.sent_right_plans if math.isclose(p[2], cfg.gripper_hold_effort, abs_tol=1e-6)
            ]
            self.assertEqual(len(freeze_plans), 1)
            self.assertAlmostEqual(freeze_plans[0][0], 0.094, places=3)
            self.assertAlmostEqual(freeze_plans[0][1], cfg.gripper_hold_velocity_mps, places=5)
            # Normal closing commands used the updated default gripper_joint_effort (25.0).
            self.assertAlmostEqual(hw.sent_right_plans[0][2], 25.0, places=5)
            # And tick 9 (index 8, first tick of chunk 1 after blocking fetch_sync) must log the FRESH
            # post-pause measured gripper width (0.088m), NOT the stale pre-pause 0.095m!
            rows = [json.loads(line) for line in Path(summary["jsonl_path"]).read_text(encoding="utf-8").splitlines()]
            self.assertAlmostEqual(rows[8]["measured_16d"][15], 0.088, places=4)

    def test_updated_cli_defaults(self) -> None:
        args = build_arg_parser().parse_args([])
        cfg = config_from_args(args)
        self.assertEqual(cfg.refetch_below_ticks, 16)
        self.assertEqual(cfg.min_exec_ticks_before_refetch, 14)
        self.assertEqual(cfg.sync_execute_steps, 15)
        self.assertAlmostEqual(cfg.sync_settle_max_s, 0.25)
        self.assertTrue(cfg.sync_freeze_gripper_on_fetch)
        self.assertAlmostEqual(cfg.gripper_joint_effort, 25.0)

    def test_causal_wrist_force_filter_gravity_and_tare(self) -> None:
        calib = {
            "left_arm": {"bias_xyz": [10.0, -5.0, 20.0], "mg_n": 7.0, "R_sensor_eef": np.eye(3).tolist(), "mode": "so3_gravity_and_bias"},
            "right_arm": {"bias_xyz": [5.0, 2.0, 15.0], "mg_n": 7.0, "R_sensor_eef": np.eye(3).tolist(), "mode": "so3_gravity_and_bias"},
        }
        flt = CausalWristForceFilter(calib, asinh_scale_n=5.0, causal_tare_frames=5)
        s16 = np.zeros(16, dtype=np.float64)
        s16[7] = 0.10
        s16[15] = 0.10
        # At R=I, g_eef = [0, 0, -1], so g_sensor = [0, 0, -7]. Unloaded reading = bias + g_sensor.
        raw_unloaded = np.array([10.0, -5.0, 13.0, 5.0, 2.0, 8.0], dtype=np.float64)
        for _ in range(5):
            cs, cb, fa, norms = flt.step(s16, raw_unloaded, np.eye(3), np.eye(3))
            self.assertLess(norms[0], 1e-6)
            self.assertLess(norms[1], 1e-6)
        self.assertEqual(flt.left.tare_count, 5)
        # Apply 25 N external force on left +Y
        _, _, _, norms2 = flt.step(s16, raw_unloaded + np.array([0.0, 25.0, 0.0, 0.0, 0.0, 0.0]), np.eye(3), np.eye(3))
        self.assertAlmostEqual(norms2[0], 25.0, places=5)

    def test_unified_log_naming_and_mcap_recording(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            now = datetime(2026, 12, 15, 12, 30, 45, tzinfo=timezone.utc)
            cfg = GalbotClientConfig(
                log_dir=tmp,
                log_name_prefix="unitas_galbot_async_30hz",
                dry_run=True,
                record_jsonl=True,
                record_mcap=True,
                log_add_timestamp=True,
            )
            j1, m1 = build_rollout_log_paths(cfg, now=now)
            assert j1 is not None and m1 is not None
            self.assertEqual(j1.stem, m1.stem)
            self.assertEqual(j1.name, "unitas_galbot_async_30hz_dryrun_20261215_123045.jsonl")
            j1.touch()
            j2, m2 = build_rollout_log_paths(cfg, now=now)
            assert j2 is not None and m2 is not None
            self.assertEqual(j2.name, "unitas_galbot_async_30hz_dryrun_20261215_123045_01.jsonl")
            self.assertEqual(m2.name, "unitas_galbot_async_30hz_dryrun_20261215_123045_01.mcap")

            # Test MCAP recorder writes valid Foxglove file
            rec = GalbotUnitasMcapRecorder(m2, image_mode="model_input")
            img = np.full((224, 224, 3), 80, dtype=np.uint8)
            meas_eef = np.array([0.45, 0.30, 0.95, 0, 0, 0, 1, 0.1, 0.45, -0.30, 0.95, 0, 0, 0, 1, 0.1])
            for step in range(1, 4):
                rec.record(
                    McapTickPayload(
                        ts_ns=time.time_ns() + step * 33_000_000,
                        step=step,
                        chunk_id=0,
                        dry_run=True,
                        gripper_mode="joint",
                        measured_16d=np.zeros(16),
                        target_16d=np.zeros(16),
                        applied_16d=np.zeros(16),
                        measured_eef_16d=meas_eef,
                        target_eef_16d=meas_eef,
                        chunk_eef_traj_16d=meas_eef[None] if step == 1 else None,
                        ik_max_pos_err_mm=0.1,
                        ik_max_rot_err_deg=0.05,
                        ik_solve_ms=2.0,
                        gripper_efforts_lr=(100.0, 100.0),
                        raw_force_6d=np.zeros(6),
                        comp_sensor_force_6d=np.zeros(6),
                        comp_base_force_6d=np.array([0.0, 10.0, 0.0, 0.0, 0.0, 0.0]),
                        asinh_force_6d=np.zeros(6),
                        tare_counts_lr=(1, 1),
                        safety_result=None,
                        safety_violation="test_violation" if step == 3 else "",
                        model_images_rgb={"head_camera": img, "left_camera": img, "right_camera": img},
                    )
                )
            rec.close()
            self.assertEqual(rec.written_frames, 3)
            self.assertEqual(rec.dropped_frames, 0)
            self.assertTrue(m2.is_file() and m2.stat().st_size > 1024)

    def test_cli_parse_and_full_mock_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            parser = build_arg_parser()
            args = parser.parse_args(
                [
                    "--mock",
                    "--max-steps=12",
                    "--fps=60",
                    "--no-warmup",
                    "--log-dir",
                    tmp,
                    "--mcap",
                    "--mcap-image-mode=model_input",
                ]
            )
            cfg = config_from_args(args)
            self.assertTrue(cfg.mock and cfg.record_mcap and cfg.record_jsonl)

            class _FakeClient:
                base_url = "http://fake:8000"

                def verify_server(self, *, send_depth: bool = False) -> ServerProtocolInfo:
                    del send_depth
                    return ServerProtocolInfo(
                        domain="galbot",
                        checkpoint="test.pt",
                        checkpoint_sha256="abc",
                        execute_steps=20,
                        prediction_horizon=20,
                        history_horizon=20,
                        model_fps=15.0,
                        depth_mode="depth_free",
                        action_format="test",
                        raw_health={},
                    )

                def reset(self) -> None:
                    pass

                def act(self, obs, instruction, history):
                    del instruction, history
                    lp = np.asarray(obs["left_mount_pose_base_link"], dtype=np.float32)
                    rp = np.asarray(obs["right_mount_pose_base_link"], dtype=np.float32)
                    chunk = np.tile(np.concatenate([lp, [0.1], rp, [0.1]]), (20, 1)).astype(np.float32)
                    return chunk, {"serialize_ms": 0.1, "http_ms": 1.0, "payload_kb": 10.0}

                def close(self) -> None:
                    pass

            runner = GalbotUnitasRunner(cfg, server_client=_FakeClient())  # type: ignore[arg-type]
            summary = runner.run()
            self.assertEqual(summary["steps"], 12)
            self.assertIsNotNone(summary["jsonl_path"])
            self.assertIsNotNone(summary["mcap_path"])
            lines = Path(summary["jsonl_path"]).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 12)
            self.assertTrue(Path(summary["mcap_path"]).is_file())

    def test_client_payload_parity_with_server_galbot_batch_builder(self) -> None:
        from unitas.inference.adapters.galbot import GalbotOnlineBatchBuilder

        cfg = GalbotClientConfig(mock=True, image_size=224, log_dir=None)
        kin = GalbotBimanualKinematics(soft_limit_margin_rad=0.01)
        hw = MockGalbotG1Hardware(cfg, kin)
        hw.connect()
        builder = GalbotOnlineBatchBuilder(drop_depth=True)

        # Simulate Call 0 (empty history) + 5 steps at 15 Hz + Call 1 (5 history frames).
        cap0 = hw.capture_policy_observation()
        batch0 = builder.build_batch(cap0.policy_obs, "grasp the package")
        self.assertEqual(int(batch0["history_valid_mask"].sum().item()), 1)
        self.assertEqual(tuple(batch0["cam0_initial_rgb"].shape), (1, 224, 224, 3))
        self.assertEqual(float(batch0["cam0_initial_depth"].max().item()), 0.0)

        history = []
        for k in range(5):
            # Advance left joint 1 slightly each 15 Hz step
            q = np.concatenate([hw._state_16d[0:7], hw._state_16d[8:15]])
            q[0] += 0.01
            hw.send_arm_positions(q)
            snap = hw.read_state_snapshot()
            history.append(snap.state_only_obs)
        cap1 = hw.capture_policy_observation()
        for frame in history:
            builder.update_history(frame)
        batch1 = builder.build_batch(cap1.policy_obs, "grasp the package")
        # 1 initial frame + 5 new 15 Hz steps = 6 valid history frames (no duplicates!)
        self.assertEqual(int(batch1["history_valid_mask"].sum().item()), 6)
        self.assertEqual(tuple(batch1["history_robot_flows"].shape), (1, 21, 40, 3))


if __name__ == "__main__":
    unittest.main()
