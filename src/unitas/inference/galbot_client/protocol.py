"""Lightweight UNITAS HTTP protocol client and image/intrinsic preprocessing."""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import requests

try:
    import json_numpy as _json_numpy
except ImportError:
    _json_numpy = None


def dumps_json_numpy(obj: Any) -> str:
    """Serialize nested dicts/lists containing NumPy arrays in ``json_numpy`` 2.x wire format.

    Uses ``json_numpy.dumps`` when installed, and falls back to an exact pure-Python
    encoder compatible with ``unitas.inference.observations.decode_arrays`` so the robot
    host does not require installing ``json_numpy``.
    """
    if _json_numpy is not None:
        return str(_json_numpy.dumps(obj))

    def _default(val: Any) -> Any:
        if isinstance(val, np.ndarray):
            arr = np.ascontiguousarray(val)
            if arr.dtype.hasobject:
                raise TypeError("Object numpy arrays are not supported by UNITAS server")
            return {
                "__numpy__": base64.b64encode(arr.tobytes()).decode("ascii"),
                "dtype": str(arr.dtype),
                "shape": list(arr.shape),
            }
        if isinstance(val, np.floating):
            return float(val)
        if isinstance(val, np.integer):
            return int(val)
        if isinstance(val, np.bool_):
            return bool(val)
        raise TypeError(f"Object of type {type(val).__name__} is not JSON serializable")

    return json.dumps(obj, default=_default)


def resize_rgb_and_intrinsic(
    rgb_hwc: np.ndarray,
    intrinsic_3x3: np.ndarray,
    image_size: int = 224,
    depth_hw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Resize RGB (and optional depth) to ``image_size x image_size`` and scale intrinsics.

    Matches ``unitas.inference.preprocessing.resize_rgb_depth_intrinsic`` so the client
    transmits compact 224x224 payloads (~6x smaller than 640x480 over SSH tunnels) while
    hitting the server's exact zero-resize fast path.
    """
    rgb = np.asarray(rgb_hwc, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HWC uint8 RGB image, got shape={rgb.shape}")
    k = np.asarray(intrinsic_3x3, dtype=np.float32).reshape(3, 3).copy()
    h, w = int(rgb.shape[0]), int(rgb.shape[1])

    if h == image_size and w == image_size:
        depth_out = None if depth_hw is None else np.asarray(depth_hw)
        return np.ascontiguousarray(rgb), k, depth_out

    rgb_out = cv2.resize(rgb, (int(image_size), int(image_size)), interpolation=cv2.INTER_LINEAR)
    scale_x = float(image_size) / float(w)
    scale_y = float(image_size) / float(h)
    k[0, 0] *= scale_x
    k[1, 1] *= scale_y
    k[0, 2] *= scale_x
    k[1, 2] *= scale_y

    depth_out: np.ndarray | None = None
    if depth_hw is not None:
        depth_arr = np.asarray(depth_hw)
        if depth_arr.ndim != 2:
            raise ValueError(f"Expected 2D depth map, got shape={depth_arr.shape}")
        depth_out = cv2.resize(
            depth_arr,
            (int(image_size), int(image_size)),
            interpolation=cv2.INTER_NEAREST,
        )
    return np.ascontiguousarray(rgb_out, dtype=np.uint8), k, depth_out


@dataclass(frozen=True)
class ServerProtocolInfo:
    """Validated metadata returned by ``GET /health`` on the UNITAS policy server."""

    domain: str
    checkpoint: str
    checkpoint_sha256: str
    execute_steps: int
    prediction_horizon: int
    history_horizon: int
    model_fps: float
    depth_mode: str
    action_format: str
    raw_health: dict[str, Any]


class UnitasHttpClient:
    """HTTP client for ``unitas.inference.server`` (``/health``, ``/reset``, ``/act``)."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        *,
        domain: str = "galbot",
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = f"http://{host}:{int(port)}"
        self.domain = str(domain)
        self.timeout_s = float(timeout_s)
        self.session = requests.Session()
        self.session.trust_env = False

    def health(self) -> dict[str, Any]:
        resp = self.session.get(f"{self.base_url}/health", timeout=self.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError(f"Unexpected /health payload: {data!r}")
        return data

    def verify_server(self, *, send_depth: bool = False) -> ServerProtocolInfo:
        """Query ``/health`` and verify domain & depth-mode compatibility before motion."""
        health = self.health()
        if health.get("status") != "ok":
            raise RuntimeError(f"UNITAS server unhealthy: {health}")
        srv_domain = str(health.get("domain", ""))
        if srv_domain != self.domain:
            raise RuntimeError(
                f"UNITAS server domain mismatch: expected {self.domain!r}, got {srv_domain!r}"
            )
        proto = health.get("protocol") or {}
        temporal = proto.get("temporal_spec") or {}
        depth_mode = str(proto.get("depth_mode", "depth_free"))
        if depth_mode == "metric_depth" and not send_depth:
            raise RuntimeError(
                "UNITAS server is running in 'metric_depth' mode (--use-depth), "
                "but the client has send_depth=False. Pass --send-depth or restart the server in depth-free mode."
            )
        return ServerProtocolInfo(
            domain=srv_domain,
            checkpoint=str(proto.get("checkpoint", "unknown")),
            checkpoint_sha256=str(proto.get("checkpoint_sha256", "")),
            execute_steps=int(proto.get("execute_steps", temporal.get("prediction_horizon", 20))),
            prediction_horizon=int(temporal.get("prediction_horizon", 20)),
            history_horizon=int(temporal.get("history_horizon", 20)),
            model_fps=float(temporal.get("gripper_flow_fps", 15.0)),
            depth_mode=depth_mode,
            action_format=str(proto.get("action_format", "")),
            raw_health=health,
        )

    def reset(self) -> None:
        resp = self.session.post(f"{self.base_url}/reset", timeout=self.timeout_s)
        resp.raise_for_status()
        payload = resp.json()
        if not payload.get("ok"):
            raise RuntimeError(f"UNITAS /reset returned unexpected response: {payload}")

    def act(
        self,
        observation: dict[str, Any],
        instruction: str,
        history: list[dict[str, Any]],
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Invoke ``POST /act`` and return ``(actions[H, 16] float32, timing_ms)``."""
        t0 = time.perf_counter()
        obs_str = dumps_json_numpy(observation)
        hist_str = dumps_json_numpy(history)
        t_ser = time.perf_counter()

        resp = self.session.post(
            f"{self.base_url}/act",
            json={
                "domain": self.domain,
                "language_instruction": str(instruction),
                "observation": obs_str,
                "history": hist_str,
            },
            timeout=self.timeout_s,
        )
        t_http = time.perf_counter()

        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            raise requests.HTTPError(
                f"UNITAS server returned HTTP {resp.status_code}: {detail}",
                response=resp,
            )

        actions = np.asarray(resp.json()["action"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != 16 or not np.isfinite(actions).all():
            raise ValueError(f"Invalid UNITAS Galbot action chunk: shape={actions.shape}")

        timing = {
            "serialize_ms": round((t_ser - t0) * 1000.0, 2),
            "http_ms": round((t_http - t_ser) * 1000.0, 2),
            "payload_kb": round((len(obs_str) + len(hist_str)) / 1024.0, 1),
        }
        return actions, timing

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> UnitasHttpClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
