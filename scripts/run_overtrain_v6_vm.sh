#!/usr/bin/env bash
# Autonomous L4 VM runner for Electron-300M overtrain-v6 (+1.50B fresh tokens: 5.36B -> 6.86B).
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
REPO_DIR="${REPO_DIR:-$HOME/electron}"
cd "$REPO_DIR"

BASE_CKPT="runs/electron-300m-overtrain-v5/final.pt"
TOK_SRC="data_overtrain_300m_v5/tokenizer.json"
DATA_DIR="data_overtrain_300m_v6"
RUN_DIR="runs/electron-300m-overtrain-v6"
CFG="configs/electron-300m-overtrain-v6.json"
KAGGLE_SLUG="chakmauchit/electron-ckpt-300m-overtrain-v6"

echo "=== [overtrain-v6] Starting at $(date -u) ==="

if [ ! -f "$TOK_SRC" ]; then
  TOK_SRC=$(find runs data* "$HOME" -maxdepth 3 -name "tokenizer.json" 2>/dev/null | head -n 1)
fi

if [ ! -f "$DATA_DIR/stats.json" ] || [ ! -f "$DATA_DIR/train.bin" ]; then
  echo "[v6] Building 1.50B-token fresh corpus -> $DATA_DIR"
  python3 -u scripts/build_overtrain_v6.py \
    --out "$DATA_DIR" \
    --tokenizer "$TOK_SRC" \
    --target-tokens 1500000000 \
    --val-tokens 20000000
else
  echo "[v6] Reusing existing corpus at $DATA_DIR"
fi

mkdir -p "$RUN_DIR"
RESET_FLAG=""
if [ ! -f "$RUN_DIR/latest.pt" ]; then
  echo "[v6] Seeding $RUN_DIR/latest.pt from $BASE_CKPT (fresh step counter)"
  cp "$BASE_CKPT" "$RUN_DIR/latest.pt"
  RESET_FLAG="--reset-step"
else
  echo "[v6] Resuming existing $RUN_DIR/latest.pt"
fi

upload_kaggle_backup() {
  local label="$1"
  python3 -u scripts/kaggle_upload_v5.py \
    --handle "$KAGGLE_SLUG" \
    --run-dir "$RUN_DIR" \
    --data-dir "$DATA_DIR" \
    --notes "overtrain-v6 $label $(date -u +%Y%m%d_%H%M)" || true
}

(
  while true; do
    sleep 3600
    if [ -f "$RUN_DIR/best.pt" ] || [ -f "$RUN_DIR/latest.pt" ]; then
      echo "[v6-backup] Hourly Kaggle upload at $(date -u)"
      upload_kaggle_backup "hourly"
    fi
  done
) &
BACKUP_PID=$!
trap 'kill "$BACKUP_PID" 2>/dev/null || true' EXIT

echo "[v6] Launching python3 -u -m electron.train ($CFG)"
python3 -u -m electron.train \
  --config "$CFG" \
  --out "$RUN_DIR" \
  --resume $RESET_FLAG

echo "=== [overtrain-v6] Training finished at $(date -u) ==="
kill "$BACKUP_PID" 2>/dev/null || true

echo "[v6] Uploading final checkpoint to Kaggle ($KAGGLE_SLUG)..."
upload_kaggle_backup "final"
date -u > "$RUN_DIR/COMPLETED_AT.txt"
echo "=== [overtrain-v6] ALL DONE — shutting down VM in 60s to save GPU credits ==="
sleep 60
sudo poweroff || true
