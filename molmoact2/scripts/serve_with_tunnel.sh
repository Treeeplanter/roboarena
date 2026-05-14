#!/usr/bin/env bash
# Start the MolmoAct2 policy server + an ngrok tunnel that exposes it on the
# public internet, so RoboArena evaluators (https://robo-arena.github.io/) can
# query it.
#
# Steps:
#   1. start serve_molmoact2.py on localhost:$PORT
#   2. wait for the model to load and the socket to bind
#   3. run scripts/test_policy_server.py against it (sanity check)
#   4. start `ngrok http $PORT`
#   5. poll ngrok's local API to grab the public URL, then print the wss://
#      address to submit to RoboArena
#
# Usage:
#   bash scripts/serve_with_tunnel.sh
#
# Environment overrides:
#   PORT             default 8000
#   HOST             default 0.0.0.0
#   DTYPE            default fp32  (passed to serve_molmoact2.py)
#   LOG_DIR          default $HOME/.cache/roboarena-tunnel
#   STARTUP_TIMEOUT  seconds to wait for model load + socket bind (default 600)
#   NGROK_PROTO      default http. Set to "tcp" to use a raw TCP tunnel (needed
#                    for WebSocket clients that don't support wss://).
#   NGROK_TCP_ADDR   (TCP mode only) reserved TCP address to pin across restarts,
#                    e.g. "2.tcp.us-cal-1.ngrok.io:16014". Requires a paid ngrok
#                    plan. Create one at https://dashboard.ngrok.com/tcp-addresses
#                    then export NGROK_TCP_ADDR=<host:port> to always get the
#                    same ws:// URL -- ideal for submitting to RoboArena once.
#   NGROK_URL        (HTTP mode only) optional reserved domain (e.g. xxx.ngrok-free.dev).
#                    If set, ngrok is invoked as `ngrok http --url=$NGROK_URL $PORT`,
#                    pinning the public URL across restarts.
#
# Prerequisites:
#   - `ngrok` in PATH (https://ngrok.com/download)
#   - `ngrok config add-authtoken <YOUR_TOKEN>` already run once
#     (paid or free account at https://dashboard.ngrok.com/get-started/your-authtoken)

set -euo pipefail

PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
DTYPE="${DTYPE:-fp32}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-600}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/roboarena-tunnel}"
NGROK_URL="${NGROK_URL:-}"
NGROK_PROTO="${NGROK_PROTO:-tcp}"
NGROK_TCP_ADDR="${NGROK_TCP_ADDR:-1.tcp.us-cal-1.ngrok.io:24979}"
SERVER_LOG="$LOG_DIR/server.log"
TUNNEL_LOG="$LOG_DIR/tunnel.log"
NGROK_API="http://127.0.0.1:4040/api/tunnels"

mkdir -p "$LOG_DIR"
: > "$SERVER_LOG"
: > "$TUNNEL_LOG"

if ! command -v ngrok >/dev/null 2>&1; then
  cat <<'EOF' >&2
[error] 'ngrok' is not installed.
  Linux:  curl -s https://ngrok-agent.s3.amazonaws.com/ngrok.asc | \
            sudo tee /etc/apt/trusted.gpg.d/ngrok.asc >/dev/null && \
          echo "deb https://ngrok-agent.s3.amazonaws.com buster main" | \
            sudo tee /etc/apt/sources.list.d/ngrok.list && \
          sudo apt update && sudo apt install -y ngrok
  Then:   ngrok config add-authtoken <YOUR_TOKEN>
          (from https://dashboard.ngrok.com/get-started/your-authtoken)
EOF
  exit 1
fi

SERVER_PID=""
TUNNEL_PID=""
cleanup() {
  echo
  echo "[cleanup] stopping subprocesses..."
  [[ -n "$TUNNEL_PID" ]] && kill "$TUNNEL_PID" 2>/dev/null || true
  [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# Sanity-check that the molmoact2 extras are installed in the project venv.
# `uv sync` alone does NOT install [project.optional-dependencies]; if the
# user reset the venv, point them at the right command instead of letting
# the server crash with a confusing ModuleNotFoundError.
echo "[preflight] checking molmoact2 extras are installed..."
if ! uv run python -c "import torch, einops, requests, transformers, PIL  # noqa" 2>/dev/null; then
  cat <<'EOF' >&2
[error] one or more molmoact2 dependencies are missing from the project venv.
        This usually happens after `uv sync` (which ignores optional extras).
        Reinstall with:

            uv pip install -e ".[molmoact2]"
        # or, equivalently, sync including the extra:
            uv sync --extra molmoact2

EOF
  exit 1
fi
echo "[preflight] OK"

echo "[server] starting on $HOST:$PORT (dtype=$DTYPE). Logs -> $SERVER_LOG"
uv run molmoact2/scripts/serve_molmoact2.py \
  --host "$HOST" --port "$PORT" --dtype "$DTYPE" \
  >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

echo "[server] waiting up to ${STARTUP_TIMEOUT}s for $HOST:$PORT to bind..."
for ((i=1; i<=STARTUP_TIMEOUT; i++)); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[server] process died early. tail of $SERVER_LOG:"
    tail -n 60 "$SERVER_LOG" >&2 || true
    exit 1
  fi
  if ss -tnl 2>/dev/null | awk '{print $4}' | grep -qE "(^|:)$PORT\$"; then
    echo "[server] up after ${i}s (pid=$SERVER_PID)"
    break
  fi
  sleep 1
  if (( i == STARTUP_TIMEOUT )); then
    echo "[server] timed out waiting for port $PORT. tail of $SERVER_LOG:"
    tail -n 60 "$SERVER_LOG" >&2 || true
    exit 1
  fi
done

echo "[sanity] running inline RoboArena client check against localhost:$PORT..."
if uv run python - <<PYEOF
import numpy as np
from roboarena import policy_server
from roboarena.policy_client import WebsocketClientPolicy

client = WebsocketClientPolicy(host="localhost", port=$PORT)
cfg = policy_server.PolicyServerConfig(**client.get_server_metadata())
h, w = cfg.image_resolution or (288, 512)
obs: dict = {}
if cfg.needs_wrist_camera:
    obs["observation/wrist_image_left"] = np.zeros((h, w, 3), dtype=np.uint8)
for i in range(cfg.n_external_cameras):
    obs[f"observation/exterior_image_{i+1}_left"] = np.zeros((h, w, 3), dtype=np.uint8)
obs["observation/joint_position"]    = np.zeros(7, dtype=np.float32)
obs["observation/cartesian_position"] = np.zeros(6, dtype=np.float32)
obs["observation/gripper_position"]  = np.zeros(1, dtype=np.float32)
obs["prompt"] = "sanity"
out = client.infer(obs)
assert "actions" in out, out
a = out["actions"]
assert a.ndim == 2, a.shape
print(f"[sanity] ok: action shape={a.shape} dtype={a.dtype}")
PYEOF
then
  echo "[sanity] PASSED"
else
  echo "[sanity] FAILED. tail of $SERVER_LOG:"
  tail -n 60 "$SERVER_LOG" >&2 || true
  exit 1
fi

NGROK_ARGS=("$NGROK_PROTO")
if [[ "$NGROK_PROTO" == "tcp" ]]; then
  if [[ -n "$NGROK_TCP_ADDR" ]]; then
    NGROK_ARGS+=("--remote-addr=$NGROK_TCP_ADDR")
    echo "[tunnel] starting ngrok tcp --remote-addr=$NGROK_TCP_ADDR $PORT (reserved). Logs -> $TUNNEL_LOG"
  else
    echo "[tunnel] starting ngrok tcp $PORT (ephemeral — set NGROK_TCP_ADDR to pin). Logs -> $TUNNEL_LOG"
  fi
elif [[ -n "$NGROK_URL" ]]; then
  NGROK_ARGS+=("--url=$NGROK_URL")
  echo "[tunnel] starting ngrok $NGROK_PROTO --url=$NGROK_URL $PORT. Logs -> $TUNNEL_LOG"
else
  echo "[tunnel] starting ngrok $NGROK_PROTO $PORT (ephemeral URL). Logs -> $TUNNEL_LOG"
fi
NGROK_ARGS+=("$PORT" "--log=stdout" "--log-format=logfmt")
ngrok "${NGROK_ARGS[@]}" >"$TUNNEL_LOG" 2>&1 &
TUNNEL_PID=$!

ngrok_dead_diagnostics() {
  tail -n 40 "$TUNNEL_LOG" >&2 || true
  if grep -q 'ERR_NGROK_334' "$TUNNEL_LOG" 2>/dev/null; then
    cat <<'EOF' >&2

  [hint] ERR_NGROK_334: another ngrok agent on your account is still holding
         this endpoint. Free accounts only allow 1 agent per reserved URL.
         Resolve by either:
           1. Open https://dashboard.ngrok.com/tunnels/agents and Stop the
              stale agent (your previous Ctrl+C may not have cleaned up the
              cloud-side session immediately -- can take ~1-2 min).
           2. If you intentionally want this URL to be reusable across
              restarts, export NGROK_URL=<the .ngrok-free.dev host> before
              running this script (so we explicitly bind to it).
EOF
  fi
}

echo "[tunnel] waiting for public URL via $NGROK_API..."
PUBLIC_URL=""
for ((i=1; i<=60; i++)); do
  if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
    echo "[tunnel] ngrok died early. tail of $TUNNEL_LOG:"
    ngrok_dead_diagnostics
    exit 1
  fi
    PUBLIC_URL="$(curl -fsS "$NGROK_API" 2>/dev/null | NGROK_PROTO="$NGROK_PROTO" python3 -c 'import json,sys,os; want=os.environ.get("NGROK_PROTO","http"); want_proto=("https" if want=="http" else want); raw=sys.stdin.read(); data=json.loads(raw) if raw else {}; print(next((t.get("public_url") for t in data.get("tunnels",[]) if t.get("proto")==want_proto), ""))' || true)"
  [[ -n "$PUBLIC_URL" ]] && break
  sleep 1
done

if [[ -z "$PUBLIC_URL" ]]; then
  echo "[tunnel] failed to obtain public URL after 60s. tail of $TUNNEL_LOG:"
  ngrok_dead_diagnostics
  exit 1
fi

if [[ "$NGROK_PROTO" == "tcp" ]]; then
  WSS_URL="${PUBLIC_URL/tcp:/ws:}"
else
  WSS_URL="${PUBLIC_URL/https:/wss:}"
fi

cat <<EOF

==============================================================================
  RoboArena MolmoAct2 policy server is LIVE
==============================================================================
  Local URL:     ws://localhost:$PORT
  Public URL:    $PUBLIC_URL
  Public WS URL: $WSS_URL

  >> Submit to RoboArena:     $WSS_URL

  Logs:
    server : $SERVER_LOG
    tunnel : $TUNNEL_LOG  (or open http://127.0.0.1:4040 for the ngrok UI)
  Press Ctrl+C to stop (server + tunnel will be killed cleanly).
EOF

if [[ "$NGROK_PROTO" == "tcp" && -n "$NGROK_TCP_ADDR" ]]; then
  cat <<EOF
  Reserved TCP pinning: ON  (NGROK_TCP_ADDR=$NGROK_TCP_ADDR).
  This URL is stable across restarts -- safe to submit to RoboArena ONCE.
EOF
elif [[ "$NGROK_PROTO" == "tcp" ]]; then
  cat <<EOF
  Reserved TCP pinning: OFF.  Each restart allocates a new ephemeral TCP address.
  Tip: create a reserved TCP address at https://dashboard.ngrok.com/tcp-addresses
  (requires paid plan) then re-run with NGROK_TCP_ADDR=<host:port> to pin it.
EOF
elif [[ -n "$NGROK_URL" ]]; then
  cat <<EOF
  Reserved URL pinning: ON  (NGROK_URL=$NGROK_URL).
  This URL is stable across restarts -- safe to submit to RoboArena ONCE.
EOF
else
  cat <<EOF
  Reserved URL pinning: OFF.  Each restart allocates a new ephemeral URL.
  Tip: ngrok free accounts get one stable *.ngrok-free.dev URL --
  find it at https://dashboard.ngrok.com/endpoints and re-run with
  NGROK_URL=<that-host> to pin it.
EOF
fi
cat <<EOF
==============================================================================

EOF

wait "$SERVER_PID" "$TUNNEL_PID"
