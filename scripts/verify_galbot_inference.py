#!/usr/bin/env python3
"""Offline parity & end-to-end inference smoke verifier for Galbot G1."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import json_numpy
import numpy as np
from scipy.spatial.transform import Rotation

from unitas.inference.adapters.galbot import (
    GalbotActionConverter,
    GalbotOnlineBatchBuilder,
)
from unitas.inference.robots.galbot import (
    GALBOT_CAMERA_LAYOUT,
    as_mount_pose_matrix,
    canonical_tcp_model_to_mount_pose_base,
    mount_pose_base_to_canonical_tcp_model,
)
from unitas.training.data.hdf5_utils import decode_video_frames


def _build_obs_from_h5(handle: h5py.File, frame_idx: int, *, include_depth: bool = True) -> dict:
    frames = handle["frames"]
    obs = {
        "base_link_from_model": np.asarray(frames["base_link_from_model"][:], dtype=np.float32),
        "left_mount_pose_base_link": np.asarray(
            frames["left_mount_pose_base_link"][frame_idx], dtype=np.float32
        ),
        "right_mount_pose_base_link": np.asarray(
            frames["right_mount_pose_base_link"][frame_idx], dtype=np.float32
        ),
        "left_gripper_width_m": float(frames["left_gripper_width_m"][frame_idx]),
        "right_gripper_width_m": float(frames["right_gripper_width_m"][frame_idx]),
        "left_arm_exists": bool(frames["eef_exists"][frame_idx, 0]),
        "right_arm_exists": bool(frames["eef_exists"][frame_idx, 1]),
        "cameras": {},
    }
    for _, cam_name in GALBOT_CAMERA_LAYOUT:
        if f"cameras/{cam_name}" not in handle:
            continue
        cg = handle[f"cameras/{cam_name}"]
        rgb_frames = decode_video_frames(cg["rgb_mp4_bytes"][:], "rgb24")
        cam_entry = {
            "rgb": np.asarray(rgb_frames[frame_idx], dtype=np.uint8),
            "intrinsic": np.asarray(cg["intrinsic_trajectory"][frame_idx], dtype=np.float32),
            "camera_to_robot_base": np.asarray(
                cg["camera_to_robot_base"][frame_idx], dtype=np.float32
            ),
        }
        if include_depth:
            depth_frames = decode_video_frames(cg["depth_avi_bytes"][:], "gray16le")
            cam_entry["depth"] = np.asarray(depth_frames[frame_idx], dtype=np.uint16)
        obs["cameras"][cam_name] = cam_entry
    return obs


def verify_geometry_parity(episode_path: Path, frame_idx: int = 50) -> None:
    with h5py.File(episode_path, "r") as handle:
        obs = _build_obs_from_h5(handle, frame_idx, include_depth=True)
        frames = handle["frames"]
        gt_l_flow = np.asarray(frames["left_robot_flows"][frame_idx], dtype=np.float32)
        gt_r_flow = np.asarray(frames["right_robot_flows"][frame_idx], dtype=np.float32)
        gt_flows = np.concatenate([gt_l_flow, gt_r_flow], axis=0)
        gt_l_tcp = np.asarray(frames["left_eef_pose_xyzw"][frame_idx], dtype=np.float32)
        gt_r_tcp = np.asarray(frames["right_eef_pose_xyzw"][frame_idx], dtype=np.float32)
        gt_tcp = np.stack([gt_l_tcp, gt_r_tcp], axis=0)
        gt_open = np.asarray(
            [[frames["left_gripper_open"][frame_idx]], [frames["right_gripper_open"][frame_idx]]],
            dtype=np.float32,
        )
        instruction = str(handle.attrs.get("language_instruction", "grasp the package"))

    # 1. Depth-free builder check (default)
    builder_df = GalbotOnlineBatchBuilder(drop_depth=True)
    batch_df = builder_df.build_batch(obs, instruction)
    got_flows = batch_df["history_robot_flows"][0, -1].numpy()
    got_tcp = batch_df["history_eef_poses"][0, -1].numpy()
    got_open = batch_df["history_eef_open"][0, -1].numpy()

    flow_err = float(np.max(np.abs(got_flows - gt_flows)))
    pos_err = float(np.max(np.abs(got_tcp[:, :3] - gt_tcp[:, :3])))
    rot_errs = []
    for side in range(2):
        r1 = Rotation.from_quat(got_tcp[side, 3:7]).as_matrix()
        r2 = Rotation.from_quat(gt_tcp[side, 3:7]).as_matrix()
        ang = np.rad2deg(np.arccos(np.clip((np.trace(r1.T @ r2) - 1.0) * 0.5, -1.0, 1.0)))
        rot_errs.append(float(ang))
    open_err = float(np.max(np.abs(got_open - gt_open)))
    depth_max_df = max(float(batch_df[f"cam{i}_initial_depth"].max()) for i in range(3))

    assert flow_err < 1e-4, f"Gripper surface point mismatch: {flow_err}"
    assert pos_err < 1e-5, f"TCP position mismatch: {pos_err}"
    assert max(rot_errs) < 0.01, f"TCP rotation mismatch: {rot_errs}"
    assert open_err < 1e-5, f"Gripper opening mismatch: {open_err}"
    assert depth_max_df == 0.0, f"Depth-free mode should zero all depths, got max={depth_max_df}"

    # 2. Optional metric-depth mode check (no truncation)
    builder_d = GalbotOnlineBatchBuilder(drop_depth=False)
    batch_d = builder_d.build_batch(obs, instruction)
    depth_max_d = max(float(batch_d[f"cam{i}_initial_depth"].max()) for i in range(3))
    assert depth_max_d > 0.5, f"Metric depth mode expected positive depth, got {depth_max_d}"

    # 3. Action converter round-trip check: GT canonical TCP -> mount_link base_link
    converter = GalbotActionConverter()
    actions = converter.trajectory_to_actions(
        gt_tcp[None], gt_open[None], base_link_from_model=obs["base_link_from_model"]
    )
    assert actions.shape == (1, 16)
    for side_idx, side in enumerate(("left", "right")):
        gt_mount = as_mount_pose_matrix(obs[f"{side}_mount_pose_base_link"])
        pred_pose = actions[0, side_idx * 8 : side_idx * 8 + 7]
        pred_width = actions[0, side_idx * 8 + 7]
        pred_mat = as_mount_pose_matrix(pred_pose)
        t_err = float(np.linalg.norm(pred_mat[:3, 3] - gt_mount[:3, 3]))
        r_err = float(
            np.rad2deg(
                np.arccos(
                    np.clip((np.trace(pred_mat[:3, :3].T @ gt_mount[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
                )
            )
        )
        w_err = abs(float(pred_width) - float(obs[f"{side}_gripper_width_m"]))
        assert t_err < 1e-5 and r_err < 0.01 and w_err < 1e-5, (
            f"{side} round-trip failed: t={t_err}, r={r_err}, w={w_err}"
        )

    print(
        f"[PASS] Geometry parity on {episode_path.name}@{frame_idx}: "
        f"flow_err={flow_err:.2e}m, tcp_pos_err={pos_err:.2e}m, "
        f"tcp_rot_err={max(rot_errs):.4f}deg, depth_free_max={depth_max_df:.1f}, "
        f"metric_depth_max={depth_max_d:.2f}m"
    )


def verify_server_e2e(
    episode_path: Path, checkpoint: Path, florence_dir: Path, device: str, frame_idx: int = 50
) -> None:
    from fastapi.testclient import TestClient

    from unitas.inference.policy import Policy
    from unitas.inference.runtime import load_model
    from unitas.inference.server import create_app

    with h5py.File(episode_path, "r") as handle:
        obs = _build_obs_from_h5(handle, frame_idx, include_depth=False)
        instruction = str(handle.attrs.get("language_instruction", "grasp the package"))

    model, saved_args, dev = load_model(
        checkpoint, florence_dir, device, inference_kind="galbot", seed=160484
    )
    policy = Policy(
        model, saved_args, dev, domain="galbot", steps=10, execute_steps=0, seed=160484, drop_depth=True
    )
    app = create_app(policy, "galbot")
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200 and r_health.json()["domain"] == "galbot"
    r_reset = client.post("/reset")
    assert r_reset.status_code == 200 and r_reset.json()["ok"] is True

    t0 = time.monotonic()
    r_act = client.post(
        "/act",
        json={
            "domain": "galbot",
            "language_instruction": instruction,
            "observation": json_numpy.dumps(obs),
            "history": "[]",
        },
    )
    dt_ms = (time.monotonic() - t0) * 1000.0
    assert r_act.status_code == 200, f"/act failed: {r_act.status_code} {r_act.text}"
    actions = np.asarray(r_act.json()["action"], dtype=np.float32)
    assert actions.shape == (policy.execute_steps, 16), f"Unexpected shape: {actions.shape}"
    assert np.isfinite(actions).all(), "Non-finite actions returned"
    assert (actions[:, 7] >= 0.0).all() and (actions[:, 7] <= 0.1 + 1e-6).all()
    assert (actions[:, 15] >= 0.0).all() and (actions[:, 15] <= 0.1 + 1e-6).all()
    print(
        f"[PASS] FastAPI /act depth-free E2E ({dt_ms:.1f} ms): shape={actions.shape}, "
        f"right_xyz[0]={actions[0, 8:11].round(4)}, right_xyz[-1]={actions[-1, 8:11].round(4)}, "
        f"right_grip_m=[{actions[:, 15].min():.4f}..{actions[:, 15].max():.4f}]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episode",
        type=Path,
        default=Path("/mnt/data3/jiangxirui/datasets/processed/grasp_unitas/episodes/episode_000000.hdf5"),
    )
    parser.add_argument("--frame", type=int, default=50)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--florence-dir",
        type=Path,
        default=Path("/mnt/data3/jiangxirui/models/pretrained/Florence-2-large"),
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    verify_geometry_parity(args.episode, args.frame)
    if args.checkpoint is not None:
        verify_server_e2e(args.episode, args.checkpoint, args.florence_dir, args.device, args.frame)


if __name__ == "__main__":
    main()
