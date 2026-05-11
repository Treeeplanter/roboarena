"""MolmoAct2 policy wrapper for RoboArena.

Wraps the `allenai/MolmoAct2-DROID` checkpoint (or any compatible fine-tune)
behind the `BasePolicy` interface so it can be served via
`roboarena.policy_server.WebsocketPolicyServer`.

Reference: https://huggingface.co/allenai/MolmoAct2-DROID
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

from huggingface_hub import snapshot_download
import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText
from transformers import AutoProcessor
from typing_extensions import override

from roboarena.policy import BasePolicy

logger = logging.getLogger(__name__)


def _resolve_model_dir(repo_id_or_path: str) -> str:
    """Return a local directory containing the full MolmoAct2 repo.

    `transformers.from_pretrained` only auto-downloads the files it recognises
    (weights / config / processor / *.py), but MolmoAct2 also needs
    `norm_stats.json` and similar side files at inference time. We snapshot
    the entire repo (cached by `huggingface_hub`) so everything is on disk.

    If `repo_id_or_path` already points at an existing local directory we use
    it as-is.
    """
    p = Path(repo_id_or_path)
    if p.exists() and p.is_dir():
        return str(p)
    return snapshot_download(repo_id=repo_id_or_path)


_DTYPE_MAP = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
}


def _to_pil(image: np.ndarray | Image.Image) -> Image.Image:
    """Convert a (H, W, 3) uint8 array to a PIL RGB image (idempotent)."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Unsupported image type: {type(image)}")
    arr = image
    if arr.dtype != np.uint8:
        # Assume float images in [0, 1] otherwise clip in [0, 255].
        if arr.dtype.kind == "f" and arr.max() <= 1.0 + 1e-6:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected (H, W, 3) image, got shape {arr.shape}")
    return Image.fromarray(arr, mode="RGB")


class MolmoAct2Policy(BasePolicy):
    """BasePolicy wrapper around the MolmoAct2 VLA.

    The MolmoAct2-DROID checkpoint expects:
        images = [exterior_1_rgb, wrist_rgb]
        state  = np.float32 of shape (8,)  # 7 joint positions + 1 gripper
        task   = natural-language instruction string
        norm_tag = "franka_droid"

    It returns an action chunk of shape (action_horizon, 8) in robot scale
    (absolute joint pose for the 7 arm joints + 1 gripper position).
    """

    def __init__(
        self,
        repo_id: str = "allenai/MolmoAct2-DROID",
        device: str = "cuda",
        dtype: str = "bf16",
        norm_tag: str = "franka_droid",
        action_mode: str = "continuous",
        num_steps: int = 15,
        enable_cuda_graph: bool = True,
        normalize_language: bool = True,
        enable_depth_reasoning: bool = False,
        num_warmup_calls: int = 2,
    ) -> None:
        if action_mode not in ("continuous", "discrete"):
            raise ValueError(f"action_mode must be 'continuous' or 'discrete', got {action_mode}")
        if dtype not in _DTYPE_MAP:
            raise ValueError(f"dtype must be one of {list(_DTYPE_MAP)}, got {dtype}")

        self._repo_id = repo_id
        self._device = device
        self._torch_dtype = _DTYPE_MAP[dtype]
        self._dtype_str = dtype
        self._norm_tag = norm_tag
        self._action_mode = action_mode
        self._num_steps = num_steps
        self._enable_cuda_graph = enable_cuda_graph
        self._normalize_language = normalize_language
        self._enable_depth_reasoning = enable_depth_reasoning

        logger.info("Resolving MolmoAct2 snapshot for %s", repo_id)
        model_dir = _resolve_model_dir(repo_id)
        self._model_dir = model_dir
        logger.info("Using MolmoAct2 files at %s", model_dir)

        logger.info("Loading MolmoAct2 processor")
        self._processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)

        logger.info("Loading MolmoAct2 model (dtype=%s, device=%s)", dtype, device)
        self._model = (
            AutoModelForImageTextToText.from_pretrained(
                model_dir,
                trust_remote_code=True,
                dtype=self._torch_dtype,
            )
            .to(device)
            .eval()
        )

        self._action_tokenizer = None
        if self._action_mode == "discrete":
            logger.info("Loading FAST action tokenizer for discrete action decoding")
            self._action_tokenizer = AutoProcessor.from_pretrained(
                "allenai/MolmoAct2-FAST-Tokenizer", trust_remote_code=True
            )

        if num_warmup_calls > 0:
            self._warmup(num_warmup_calls)

    def _warmup(self, n: int) -> None:
        """Run a few dummy forward passes so CUDA graphs / kernels get cached."""
        logger.info("Running %d warmup call(s) for MolmoAct2", n)
        dummy_image = np.zeros((224, 224, 3), dtype=np.uint8)
        dummy_state = np.zeros(8, dtype=np.float32)
        for i in range(n):
            try:
                self._predict([dummy_image, dummy_image], "warmup", dummy_state)
            except Exception as e:  # noqa: BLE001 - warmup is best-effort
                logger.warning("Warmup call %d failed: %s", i, e)

    def _predict(
        self,
        images: List[np.ndarray | Image.Image],
        task: str,
        state: np.ndarray,
    ) -> np.ndarray:
        pil_images = [_to_pil(img) for img in images]

        kwargs: Dict[str, Any] = {
            "processor": self._processor,
            "images": pil_images,
            "task": task,
            "state": state.astype(np.float32),
            "norm_tag": self._norm_tag,
            "action_mode": self._action_mode,
            "enable_depth_reasoning": self._enable_depth_reasoning,
            "normalize_language": self._normalize_language,
        }
        if self._action_mode == "continuous":
            kwargs["num_steps"] = self._num_steps
            kwargs["enable_cuda_graph"] = self._enable_cuda_graph
        else:
            kwargs["action_tokenizer"] = self._action_tokenizer

        if self._torch_dtype == torch.float32:
            out = self._model.predict_action(**kwargs)
        else:
            with torch.inference_mode(), torch.autocast(
                device_type="cuda" if "cuda" in self._device else "cpu",
                dtype=self._torch_dtype,
            ):
                out = self._model.predict_action(**kwargs)

        actions = out.actions
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().to("cpu").float().numpy()
        actions = np.asarray(actions, dtype=np.float32)

        # MolmoAct2 returns a batched action chunk of shape (B, H, action_dim).
        # RoboArena / sim-evals consume a 2D (N, action_dim) chunk, where each
        # row is a single timestep that gets indexed as `chunk[i]` and then
        # `chunk[i][-1]` for the gripper scalar. Squeeze the batch dim out and
        # promote 1D outputs to 2D for consistency.
        if actions.ndim == 3:
            if actions.shape[0] != 1:
                raise RuntimeError(
                    f"Expected batch size 1 from MolmoAct2.predict_action, got shape {actions.shape}"
                )
            actions = actions[0]
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.ndim != 2:
            raise RuntimeError(f"Unexpected action chunk shape after squeeze: {actions.shape}")
        return actions

    @override
    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        ext_key = "observation/exterior_image_1_left"
        wrist_key = "observation/wrist_image_left"
        if ext_key not in obs:
            raise KeyError(f"Missing required observation '{ext_key}'")
        if wrist_key not in obs:
            raise KeyError(f"Missing required observation '{wrist_key}'")

        # Camera order must match training: [exterior_1, wrist].
        images = [obs[ext_key], obs[wrist_key]]

        joint_pos = np.asarray(obs["observation/joint_position"], dtype=np.float32).reshape(-1)
        gripper_pos = np.asarray(obs["observation/gripper_position"], dtype=np.float32).reshape(-1)
        if joint_pos.shape[0] != 7:
            raise ValueError(f"Expected joint_position of length 7, got {joint_pos.shape[0]}")
        if gripper_pos.shape[0] != 1:
            raise ValueError(f"Expected gripper_position of length 1, got {gripper_pos.shape[0]}")
        state = np.concatenate([joint_pos, gripper_pos], axis=0).astype(np.float32)

        task = obs.get("prompt", "")
        if not isinstance(task, str):
            task = str(task)

        actions = self._predict(images, task, state)
        if actions.shape[-1] != 8:
            raise RuntimeError(
                f"MolmoAct2 returned actions with last dim {actions.shape[-1]}, expected 8 "
                "(7 joint positions + 1 gripper) for the joint_position action space."
            )
        return {"actions": actions}

    @override
    def reset(self, reset_info: Dict) -> None:  # noqa: UP006
        # MolmoAct2 inference is stateless across episodes, so nothing to do.
        return None
