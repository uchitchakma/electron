#!/usr/bin/env bash
# Autonomous L4 VM runner for Electron-300M overtrain-v5 (+1B focused code/web/devops tokens).
# Features:
#   - Resumable corpus build (skips if train.bin + stats.json exist)
#   - Resumable training from overtrain-v4/best.pt (true resume if latest.pt already >0 steps)
#   - Hourly Kaggle checkpoint backups (chakmauchit/electron-ckpt-300m-overtrain-v5)
#   - Final Kaggle backup + automatic VM shutdown on completion to prevent idle billing
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
REPO_DIR="${REPO_DIR:-$HOME/electron}"
cd "$REPO_DIR"

# Activate venv if present
if [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
elif [ -f "$HOME/venv/bin/activate" ]; then
  source "$HOME/venv/bin/activate"
fi

BASE_CKPT="runs/electron-300m-overtrain-v4/best.pt"
TOK_SRC="data_overtrain_300m_v4/tokenizer.json"
DATA_DIR="data_overtrain_300m_v5"
RUN_DIR="runs/electron-300m-overtrain-v5"
CFG="configs/electron-300m-overtrain-v5.json"
KAGGLE_SLUG="chakmauchit/electron-ckpt-300m-overtrain-v5"

echo "=== [overtrain-v5] Starting at $(date -u) ==="

# 1. Verify base checkpoint & tokenizer exist
if [ ! -f "$BASE_CKPT" ]; then
  echo "[v5] Base checkpoint missing at $BASE_CKPT — downloading from Kaggle..."
  mkdir -p runs/electron-300m-overtrain-v4
  kaggle datasets download -d chakmauchit/electron-ckpt-300m-overtrain-v4 -p runs/electron-300m-overtrain-v4 --unzip
fi
if [ ! -f "$TOK_SRC" ]; then
  TOK_SRC=$(find runs data* "$HOME" -maxdepth 3 -name "tokenizer.json" 2>/dev/null | head -n 1)
fi
echo "[v5] Base ckpt: $BASE_CKPT ($(du -h "$BASE_CKPT" | awk '{print $1}'))"
echo "[v5] Tokenizer: $TOK_SRC"

# 2. Build 1B focused corpus (skip if already complete)
if [ ! -f "$DATA_DIR/stats.json" ] || [ ! -f "$DATA_DIR/train.bin" ]; then
  echo "[v5] Building 1.00B-token focused corpus -> $DATA_DIR"
  python3 scripts/build_overtrain_v5.py \
    --out "$DATA_DIR" \
    --tokenizer "$TOK_SRC" \
    --target-tokens 1000000000 \
    --val-tokens 20000000
else
  echo "[v5] Reusing existing corpus at $DATA_DIR"
fi

# 3. Prepare run dir (fresh seed from overtrain-v4/best.pt if not started yet)
mkdir -p "$RUN_DIR"
RESET_FLAG=""
if [ ! -f "$RUN_DIR/latest.pt" ]; then
  echo "[v5] Seeding $RUN_DIR/latest.pt from $BASE_CKPT (fresh step counter)"
  cp "$BASE_CKPT" "$RUN_DIR/latest.pt"
  RESET_FLAG="--reset-step"
else
  echo "[v5] Resuming existing $RUN_DIR/latest.pt"
fi

# 4. Kaggle backup helper (uses kagglehub + KGAT access token; never prints secrets)
upload_kaggle_backup() {
  local label="$1"
  python3 scripts/kaggle_upload_v5.py \
    --handle "$KAGGLE_SLUG" \
    --run-dir "$RUN_DIR" \
    --data-dir "$DATA_DIR" \
    --notes "overtrain-v5 $label $(date -u +%Y%m%d_%H%M)" || true
}

# Start hourly background backup loop
(
  while true; do
    sleep 3600
    if [ -f "$RUN_DIR/best.pt" ] || [ -f "$RUN_DIR/latest.pt" ]; then
      echo "[v5-backup] Hourly Kaggle upload at $(date -u)"
      upload_kaggle_backup "hourly"
    fi
  done
) &
BACKUP_PID=$!
trap 'kill "$BACKUP_PID" 2>/dev/null || true' EXIT

# 5. Run training
echo "[v5] Launching python3 -m electron.train ($CFG)"
python3 -m electron.train \
  --config "$CFG" \
  --out "$RUN_DIR" \
  --resume $RESET_FLAG

echo "=== [overtrain-v5] Training finished at $(date -u) ==="
kill "$BACKUP_PID" 2>/dev/null || true

# 6. Final Kaggle backup
echo "[v5] Uploading final checkpoint to Kaggle ($KAGGLE_SLUG)..."
upload_kaggle_backup "final"
date -u > "$RUN_DIR/COMPLETED_AT.txt"
echo "=== [overtrain-v5] ALL DONE — shutting down VM in 60s to save GPU credits ==="
sleep 60
sudo poweroff || true
