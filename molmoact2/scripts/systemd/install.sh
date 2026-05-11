#!/usr/bin/env bash
# Install the MolmoAct2 server + ngrok tunnel as user-level systemd services.
#
# After running this, the units survive logout (linger enabled) and
# auto-restart on crash.
#
# Usage:
#   bash scripts/systemd/install.sh
#
# Then:
#   systemctl --user enable --now molmoact2-server.service
#   systemctl --user enable --now molmoact2-tunnel.service
#   journalctl --user -fu molmoact2-server.service        # follow server logs
#   journalctl --user -u molmoact2-tunnel.service | grep -oE 'url=https://[^ ]+' \
#       | tail -1
#   # ...or open the ngrok local UI: http://127.0.0.1:4040
#
# Prerequisites:
#   - `ngrok` installed and `ngrok config add-authtoken <TOKEN>` already run
#   - `uv` installed for the project venv

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
UNIT_DIR="$HOME/.config/systemd/user"
ENV_DIR="$HOME/.config/molmoact2"
ENV_FILE="$ENV_DIR/molmoact2.env"

mkdir -p "$UNIT_DIR" "$ENV_DIR"

if [[ ! -f "$ENV_FILE" ]]; then
  cp "$SCRIPT_DIR/molmoact2.env.example" "$ENV_FILE"
  chmod 600 "$ENV_FILE"
  echo "[install] wrote $ENV_FILE  (edit values if needed, then re-run)"
  exit 0
fi

if ! command -v ngrok >/dev/null 2>&1; then
  echo "[warn] 'ngrok' not in PATH. Install + 'ngrok config add-authtoken <T>' before starting molmoact2-tunnel."
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "[warn] 'uv' not in PATH. The server unit will fail until uv is installed."
fi

# Patch WorkingDirectory in the server unit to point at this checkout.
sed -e "s|^WorkingDirectory=.*|WorkingDirectory=$REPO_ROOT|" \
    "$SCRIPT_DIR/molmoact2-server.service" \
    > "$UNIT_DIR/molmoact2-server.service"
cp "$SCRIPT_DIR/molmoact2-tunnel.service" "$UNIT_DIR/molmoact2-tunnel.service"
echo "[install] copied units to $UNIT_DIR/"

systemctl --user daemon-reload
echo "[install] systemctl --user daemon-reload OK"

# Keep user services running across logout.
if command -v loginctl >/dev/null 2>&1; then
  if ! loginctl show-user "$USER" 2>/dev/null | grep -q '^Linger=yes$'; then
    echo "[install] enabling linger so services keep running after logout..."
    sudo loginctl enable-linger "$USER" || \
      echo "[warn] failed to enable linger (need sudo). Services will stop on logout."
  fi
fi

cat <<EOF

Next:
  1. systemctl --user enable --now molmoact2-server.service
  2. systemctl --user enable --now molmoact2-tunnel.service
  3. journalctl --user -fu molmoact2-server.service
  4. Public URL:  open http://127.0.0.1:4040  (ngrok local UI)
     or:         journalctl --user -u molmoact2-tunnel.service \\
                 | grep -oE 'url=https://[^ ]+' | tail -1

EOF
