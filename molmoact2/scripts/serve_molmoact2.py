"""Serve MolmoAct2-DROID as a RoboArena policy server.

Example:
    uv run molmoact2/scripts/serve_molmoact2.py \\
        --repo-id allenai/MolmoAct2-DROID \\
        --dtype bf16 \\
        --port 8000

Then query it from another shell with `scripts/test_policy_server.py`.

This script wraps the upstream `WebsocketPolicyServer` in a small local
subclass (`_RoboArenaCompatServer`) so we can:

  1. accept observations that omit the `endpoint` field (openpi_client /
     sim-evals / RoboArena evaluators don't send it),
  2. keep the server alive when the policy raises (the upstream handler
     re-raises and the asyncio task dies; we log + close the connection
     and continue serving), and
  3. emit compact per-request logs (prompt + state range + latency).

All of this lives here -- the upstream `roboarena/policy_server.py` is
left untouched so the diff against RoboArena stays minimal.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import time
import traceback

import numpy as np
from molmoact2.policy.molmoact2_policy import MolmoAct2Policy
from roboarena import policy_server
from roboarena.utils import msgpack_numpy
import websockets.asyncio.server
import websockets.frames

logger = logging.getLogger(__name__)


def _summarize_obs(obs: dict) -> str:
    """One-line log summary of an inference request. Does not log image bytes."""
    parts: list[str] = []
    prompt = obs.get("prompt")
    if isinstance(prompt, str):
        parts.append(f'prompt="{prompt[:80]}"')
    for key in ("observation/joint_position", "observation/gripper_position"):
        v = obs.get(key)
        if isinstance(v, np.ndarray):
            try:
                parts.append(f"{key.split('/')[-1]}=[{float(v.min()):.3f},{float(v.max()):.3f}]")
            except (ValueError, TypeError):
                pass
    img_keys = [k for k in obs if k.startswith("observation/") and "image" in k]
    if img_keys:
        first = obs[img_keys[0]]
        if isinstance(first, np.ndarray):
            parts.append(f"imgs={len(img_keys)}@{first.shape}")
    return " ".join(parts)


class _RoboArenaCompatServer(policy_server.WebsocketPolicyServer):
    """Local subclass that overrides `_handler` only.

    See module docstring for the three behavioural deltas vs. upstream.
    """

    async def _handler(self, websocket: websockets.asyncio.server.ServerConnection):
        peer = websocket.remote_address
        logger.info("Connection from %s opened", peer)
        packer = msgpack_numpy.Packer()

        # Send server config so the client knows what to send.
        await websocket.send(packer.pack(dataclasses.asdict(self._server_config)))

        n = 0
        while True:
            try:
                obs = msgpack_numpy.unpackb(await websocket.recv())

                # Default to "infer" when the routing tag is absent (openpi
                # clients / RoboArena evaluators don't send it).
                endpoint = obs.pop("endpoint", "infer")
                t0 = time.perf_counter()
                if endpoint == "reset":
                    self._policy.reset(obs)
                    payload = "reset successful"
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    logger.info("[%s] req#%d reset (%.1fms)", peer, n, dt_ms)
                else:
                    action = self._policy.infer(obs)
                    payload = packer.pack(action)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    shape = getattr(action.get("actions") if isinstance(action, dict) else None, "shape", None)
                    logger.info(
                        "[%s] req#%d infer (%.1fms) %s -> action%s",
                        peer, n, dt_ms, _summarize_obs(obs), shape,
                    )
                n += 1
                await websocket.send(payload)
            except websockets.ConnectionClosed:
                logger.info("Connection from %s closed after %d requests", peer, n)
                return
            except Exception:
                # Log the traceback, ship it back to the client (string frame)
                # for debugging, close *this* connection, and return so the
                # server stays up to handle the next one.
                tb = traceback.format_exc()
                logger.error("Inference error for %s after %d requests:\n%s", peer, n, tb)
                try:
                    await websocket.send(tb)
                    await websocket.close(
                        code=websockets.frames.CloseCode.INTERNAL_ERROR,
                        reason="Internal server error. Traceback included in previous frame.",
                    )
                except websockets.ConnectionClosed:
                    pass
                return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="allenai/MolmoAct2-DROID")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype",
        default="bf16",
        choices=["fp32", "float32", "bf16", "bfloat16", "fp16", "float16"],
        help="Inference dtype. bf16 is recommended for <=16GB GPUs.",
    )
    parser.add_argument("--norm-tag", default="franka_droid")
    parser.add_argument("--action-mode", default="continuous", choices=["continuous", "discrete"])
    parser.add_argument("--num-steps", type=int, default=15, help="Flow-matching solver steps.")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA graph capture.")
    parser.add_argument("--no-normalize-language", action="store_true")
    parser.add_argument("--num-warmup-calls", type=int, default=2)

    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)

    parser.add_argument("--image-resolution", type=int, nargs=2, default=(224, 224), metavar=("H", "W"))
    parser.add_argument("--n-external-cameras", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument("--no-wrist-camera", action="store_true")
    parser.add_argument(
        "--action-space",
        default="joint_position",
        choices=["joint_position", "joint_velocity", "cartesian_position", "cartesian_velocity"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")

    policy = MolmoAct2Policy(
        repo_id=args.repo_id,
        device=args.device,
        dtype=args.dtype,
        norm_tag=args.norm_tag,
        action_mode=args.action_mode,
        num_steps=args.num_steps,
        enable_cuda_graph=not args.no_cuda_graph,
        normalize_language=not args.no_normalize_language,
        enable_depth_reasoning=False,  # DROID checkpoint disables depth reasoning.
        num_warmup_calls=args.num_warmup_calls,
    )

    config = policy_server.PolicyServerConfig(
        image_resolution=tuple(args.image_resolution),
        needs_wrist_camera=not args.no_wrist_camera,
        n_external_cameras=args.n_external_cameras,
        needs_stereo_camera=False,
        action_space=args.action_space,
    )

    server = _RoboArenaCompatServer(policy, config, host=args.host, port=args.port)
    logging.info("Serving MolmoAct2 on ws://%s:%d", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
