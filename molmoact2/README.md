# MolmoAct2-DROID on RoboArena

Serve [`allenai/MolmoAct2-DROID`](https://huggingface.co/allenai/MolmoAct2-DROID) as a
[RoboArena](https://robo-arena.github.io/) policy server, exposed to the public
internet via [ngrok](https://ngrok.com/) so the RoboArena evaluators can query it.

All MolmoAct2-specific code lives here:

```
molmoact2/
├── policy/
│   └── molmoact2_policy.py     # BasePolicy implementation wrapping MolmoAct2
└── scripts/
    ├── serve_molmoact2.py      # the actual policy server entrypoint
    ├── serve_with_tunnel.sh    # one-shot: server + ngrok + sanity check
    └── systemd/
        ├── molmoact2-server.service
        ├── molmoact2-tunnel.service
        ├── molmoact2.env.example
        └── install.sh          # installs the two units as user services
```

---

## 1. Prerequisites

| Requirement                  | Notes                                                                            |
| ---------------------------- | -------------------------------------------------------------------------------- |
| Linux + NVIDIA GPU           | tested on Ubuntu 22.04 / 24.04                                                   |
| NVIDIA driver `>= 550.x`     | needed for the CUDA 12.4 runtime that `torch+cu124` wheels expect. `nvidia-smi` should print `CUDA Version: 12.4` or newer in the top-right. |
| GPU memory `>= 16 GB`        | MolmoAct2-DROID is a ~5B param VLA. `bf16` fits in ~12 GB at inference time. fp16/fp32 will need more. |
| Python `>= 3.11`             | enforced by `pyproject.toml`                                                     |
| [`uv`](https://docs.astral.sh/uv/) | project venv + dependency resolver                                          |
| [`ngrok`](https://ngrok.com/download) | to expose the server publicly                                         |
| HuggingFace cache space      | DROID snapshot is ~12 GB on disk                                                 |

### 1.1 Install `uv`

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 1.2 Install `ngrok` and register an auth token (one-time)

```bash
# Debian / Ubuntu
curl -s https://ngrok-agent.s3.amazonaws.com/ngrok.asc \
    | sudo tee /etc/apt/trusted.gpg.d/ngrok.asc >/dev/null
echo "deb https://ngrok-agent.s3.amazonaws.com buster main" \
    | sudo tee /etc/apt/sources.list.d/ngrok.list
sudo apt update && sudo apt install -y ngrok

# Get a free token from https://dashboard.ngrok.com/get-started/your-authtoken
ngrok config add-authtoken <YOUR_TOKEN>
```

> Free ngrok accounts get **one stable reserved domain** of the form
> `*.ngrok-free.dev`. Find it under
> [dashboard.ngrok.com/endpoints](https://dashboard.ngrok.com/endpoints).
> Reusing the same URL across restarts means **you only have to submit once**
> to RoboArena -- see §3.2.

---

## 2. Install the Python environment

From the repo root:

```bash
uv pip install -e ".[molmoact2]"
```

This pulls in `torch+cu124`, `torchvision+cu124`, `transformers`, `huggingface_hub`,
`einops`, `pillow`, `requests` -- and installs both `roboarena` and `molmoact2`
as editable packages.

### ⚠ The one gotcha: never `uv sync` alone

`uv sync` ignores `[project.optional-dependencies]`. If you (or your IDE) run a
bare `uv sync`, **all of `torch`, `transformers`, etc. get uninstalled** and the
server will crash with `ModuleNotFoundError: No module named 'torch'` (or
similar) the next time you launch it.

Use one of these instead:

```bash
uv sync --extra molmoact2          # uv-native sync, includes the extra
# or
uv pip install -e ".[molmoact2]"   # editable reinstall, also fine
```

`serve_with_tunnel.sh` runs a preflight import check that detects this case
and prints the exact fix command.

### ⚠ If your NVIDIA driver only supports CUDA `< 12.4`

The default index pins `torch` to `+cu124` wheels. Older drivers
(`nvidia-smi` showing CUDA `12.1` or `12.2`) need a matching index. Edit
`pyproject.toml`:

```toml
[[tool.uv.index]]
name = "pytorch-cu121"             # or cu122, cu118, ...
url = "https://download.pytorch.org/whl/cu121"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cu121" }
torchvision = { index = "pytorch-cu121" }
```

then rerun `uv pip install -e ".[molmoact2]"`.

---

## 3. Run the server

You have two options. Pick **3.1** for ad-hoc local testing; pick **3.2** for
the actual RoboArena submission (survives logout, auto-restart on crash).

### 3.1 One-shot foreground (good for testing)

```bash
bash molmoact2/scripts/serve_with_tunnel.sh
```

What it does:

1. **Preflight**: import-checks `torch`/`einops`/`requests`/`transformers`/`PIL`.
2. **Spawns the policy server** on `0.0.0.0:8000`. Logs to
   `~/.cache/roboarena-tunnel/server.log`.
3. **Waits up to 600s** for the port to bind (model + warmup take a few minutes
   the first time the snapshot is downloaded).
4. **Sanity-check**: an inline `WebsocketClientPolicy` round-trip against
   `localhost:8000` -- asserts the `actions` chunk has shape `(H, action_dim)`.
5. **Spawns `ngrok http 8000`** and polls `http://127.0.0.1:4040/api/tunnels`
   for the public URL.
6. **Prints**:
   ```
   >> Submit to RoboArena:  wss://<random>.ngrok-free.app
   ```

`Ctrl+C` cleans up both subprocesses.

**Useful env overrides:**

```bash
PORT=8001 DTYPE=fp16 \
NGROK_URL=unachievable-tawana-subtransparent.ngrok-free.dev \
bash molmoact2/scripts/serve_with_tunnel.sh
```

| Variable          | Default                          | What it does                                    |
| ----------------- | -------------------------------- | ----------------------------------------------- |
| `PORT`            | `8000`                           | local port for the policy server                |
| `HOST`            | `0.0.0.0`                        | local bind interface                            |
| `DTYPE`           | `bf16`                           | `bf16` / `fp16` / `fp32`                        |
| `STARTUP_TIMEOUT` | `600`                            | seconds to wait for model load + socket bind    |
| `LOG_DIR`         | `~/.cache/roboarena-tunnel`      | server.log + tunnel.log                         |
| `NGROK_URL`       | _(unset → ephemeral)_            | pin to your reserved `*.ngrok-free.dev` domain  |

### 3.2 Persistent deploy via systemd user units (recommended for submission)

```bash
bash molmoact2/scripts/systemd/install.sh
```

First run writes the env template to `~/.config/molmoact2/molmoact2.env` and
exits. Open and edit it:

```bash
$EDITOR ~/.config/molmoact2/molmoact2.env
```

```ini
PORT=8000
HOST=0.0.0.0
DTYPE=bf16
REPO_ID=allenai/MolmoAct2-DROID
# HF_HOME=/data/hf-cache    # uncomment to pin the HF cache to a bigger disk
```

Rerun the installer to actually install the units (and enable
`loginctl enable-linger` so they stay alive after logout):

```bash
bash molmoact2/scripts/systemd/install.sh
```

Then enable and start:

```bash
systemctl --user enable --now molmoact2-server.service
systemctl --user enable --now molmoact2-tunnel.service
```

Both units are configured with:

- `Restart=on-failure`, `RestartSec={5,10}s`
- `StartLimitBurst=5` over 5 min (won't crash-loop forever)
- `TimeoutStartSec=600` (model load can be slow)
- `KillSignal=SIGINT` for graceful shutdown
- Server output streamed to the systemd journal

#### Logs

```bash
journalctl --user -fu molmoact2-server.service
journalctl --user -fu molmoact2-tunnel.service
```

#### Get the public URL

Easiest:

```bash
xdg-open http://127.0.0.1:4040          # ngrok local web UI
```

Or from CLI:

```bash
curl -s http://127.0.0.1:4040/api/tunnels \
  | python3 -c 'import json,sys; print([t["public_url"] for t in json.load(sys.stdin)["tunnels"] if t["proto"]=="https"][0])'
```

Or grep the tunnel journal:

```bash
journalctl --user -u molmoact2-tunnel.service \
  | grep -oE 'url=https://[^ ]+' | tail -1
```

#### Pin a stable URL

To always come up on the same ngrok domain, edit
`~/.config/systemd/user/molmoact2-tunnel.service` and change `ExecStart` to:

```ini
ExecStart=/usr/bin/ngrok http ${PORT} \
    --url=unachievable-tawana-subtransparent.ngrok-free.dev \
    --log=stdout --log-format=logfmt
```

then:

```bash
systemctl --user daemon-reload
systemctl --user restart molmoact2-tunnel.service
```

#### Stop / disable

```bash
systemctl --user disable --now molmoact2-tunnel.service molmoact2-server.service
```

---

## 4. Submit to RoboArena

The RoboArena client (`roboarena.policy_client.WebsocketClientPolicy`) takes a
plain **host string + port int** -- not a URL. It first tries `ws://host:port`
and automatically falls back to `wss://host:port` when the TLS handshake is
required, so you do not pass any scheme or `use_tls=` flag yourself.

`serve_with_tunnel.sh` (and the ngrok local UI at `http://127.0.0.1:4040`)
will show you a line like:

```
Public HTTPS:  https://unachievable-tawana-subtransparent.ngrok-free.dev
```

The corresponding submission values are:

| Field    | Value                                                 |
| -------- | ----------------------------------------------------- |
| **host** | `unachievable-tawana-subtransparent.ngrok-free.dev`   |
| **port** | `443`                                                 |

That's it. **Do not** prefix the host with `https://`, `wss://`, etc., do
**not** submit `8000` (that's the local port behind the tunnel), and do
**not** submit `127.0.0.1:4040` (that's ngrok's local admin UI).

1. Sanity-check the public path first (this is what RoboArena evaluators will do):

   ```bash
   uv run python - <<'EOF'
   from roboarena import policy_server
   from roboarena.policy_client import WebsocketClientPolicy

   c = WebsocketClientPolicy(
       host="unachievable-tawana-subtransparent.ngrok-free.dev",  # <-- your domain
       port=443,
   )
   cfg = policy_server.PolicyServerConfig(**c.get_server_metadata())
   print("OK, server cfg =", cfg)
   EOF
   ```

   You should see one `Connection to server with ws:// failed. Trying wss:// ...`
   line followed by the parsed `PolicyServerConfig`. If that works, the
   submission will work.

2. Submit the same host + port at <https://robo-arena.github.io/submit>.

3. While the eval runs, follow:

   ```bash
   journalctl --user -fu molmoact2-server.service
   ```

   Each request logs a compact summary:

   ```
   2026-05-11 16:42:01,103 INFO __main__ | infer prompt="pick up the red block" joint_position=[-0.412,1.587] gripper_position=[0.000,0.041] imgs=2@(224, 224, 3) -> actions=(8, 8) (412.7ms)
   ```

---

## 5. Configuration reference

### 5.1 `serve_molmoact2.py` CLI

```
--repo-id              HF model id (default allenai/MolmoAct2-DROID)
--device               cuda / cpu (default cuda)
--dtype                bf16 / fp16 / fp32 (default bf16)
--norm-tag             dataset norm stats key (default franka_droid)
--action-mode          continuous / discrete (default continuous)
--num-steps            flow-matching solver steps (default 15)
--no-cuda-graph        disable CUDA graph capture (slower, more compatible)
--no-normalize-language
--num-warmup-calls     warmup inferences before serving (default 2)

--host                 default 0.0.0.0
--port                 default 8000

--image-resolution H W default 224 224
--n-external-cameras   0 / 1 / 2 (default 1)
--no-wrist-camera
--action-space         joint_position | joint_velocity |
                       cartesian_position | cartesian_velocity
                       (default joint_position)
```

### 5.2 What gets logged

`serve_molmoact2.py` overrides the upstream `_handler` with a subclass that:

- accepts requests without an `endpoint` field (defaults to `"infer"`),
- emits per-request summaries (prompt snippet, joint/gripper ranges, image
  shapes, output action shape, latency),
- catches exceptions inside `_policy.infer`, sends the traceback back to that
  one client, closes **only** that connection and keeps the server alive for
  the next request.

This subclass lives entirely in `molmoact2/scripts/serve_molmoact2.py`, so
`roboarena/policy_server.py` itself stays untouched -- the diff against
upstream RoboArena is small and easy to rebase.

---

## 6. Troubleshooting

### `ModuleNotFoundError: No module named 'torch'` (or `requests`, `einops`, ...)

You almost certainly ran `uv sync`. Optional extras get dropped. Fix:

```bash
uv pip install -e ".[molmoact2]"
```

### `RuntimeError: The NVIDIA driver on your system is too old`

Your driver doesn't support the CUDA runtime that the installed torch wheel
expects. Check:

```bash
nvidia-smi | head -5             # what your driver supports
uv run python -c "import torch; print(torch.version.cuda)"   # what torch was built for
```

Fix: pick an older CUDA index in `pyproject.toml` -- see §2.

### `error: Multiple top-level packages discovered in a flat-layout`

Means `setuptools` saw both `roboarena/` and `molmoact2/` as top-level
packages and refused to guess. The fix is already in `pyproject.toml`
(`[tool.setuptools.packages.find]`). If you see this anyway, make sure
`molmoact2/__init__.py` exists.

### `KeyError: 'endpoint'`

You're hitting the upstream `_handler` directly -- `serve_molmoact2.py`'s
subclass handles missing `endpoint` automatically. Check you launched **the
right script**: `molmoact2/scripts/serve_molmoact2.py`, not
`roboarena/policy_server.py`.

### `ValueError: can only convert an array of size 1 to a Python scalar` (from `sim-evals` / openpi client)

Your policy returned a 3-D action chunk `(1, H, action_dim)` and the client
expected 2-D. `molmoact2_policy.py` squeezes the batch dim
(`actions = actions[0]`); if you customised the policy and removed this,
add it back.

### `ngrok died early ... ERR_NGROK_334: endpoint already online`

Another ngrok agent on your account is still holding the reserved URL. Two
fixes:

1. Open <https://dashboard.ngrok.com/tunnels/agents> and **Stop** the stale
   agent. Cloud-side cleanup after a local `Ctrl+C` can lag 1-2 minutes.
2. If you intentionally want to reuse the URL, set `NGROK_URL=<that-host>`
   in `~/.config/molmoact2/molmoact2.env` (or the env vars for the one-shot
   script) so the new launch binds to it explicitly.

### Server prints `infer ... (12000.0ms)` consistently

You're CPU-bound: either `--device cpu`, or the CUDA graph compilation
failed silently. Re-run with `--no-cuda-graph` to confirm and inspect
`server.log`.

### `Failed to spawn: molmoact2/scripts/serve_molmoact2.py: No such file or directory`

You're running the shell script from outside the repo root and `REPO_ROOT`
inside the script doesn't resolve correctly. `serve_with_tunnel.sh` and
`systemd/install.sh` both `cd "$REPO_ROOT"` early; check that
`$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)` (or `/../../..` for
the systemd installer) points at the actual repo root on your machine.

---

## 7. Removing everything

```bash
systemctl --user disable --now molmoact2-tunnel.service molmoact2-server.service
rm -f  ~/.config/systemd/user/molmoact2-{server,tunnel}.service
rm -rf ~/.config/molmoact2/
rm -rf ~/.cache/roboarena-tunnel/
# Optional: free up ~12 GB of MolmoAct2 weights
rm -rf ~/.cache/huggingface/hub/models--allenai--MolmoAct2-DROID
```

That's it -- nothing under `roboarena/` was touched.
