#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/electron"
export PYTHONUNBUFFERED=1
export PYTHONPATH=.

echo "=== [sft-v24] Building OOD-hardened Agentic SFT v24 dataset at $(date -u) ==="
python3 -u scripts/build_sft_agent_v24.py \
  --out data_sft_300m_v24 \
  --tokenizer data_overtrain_300m_v6/tokenizer.json

echo "=== [sft-v24] Seeding fresh from overtrain-v6/final.pt (6.86B base) ==="
mkdir -p runs/electron-300m-sft-v24
cp runs/electron-300m-overtrain-v6/final.pt runs/electron-300m-sft-v24/latest.pt

echo "=== [sft-v24] Starting SFT v24 training (600 steps, seq 2048) ==="
python3 -u -m electron.train \
  --config configs/electron-300m-sft-v24.json \
  --out runs/electron-300m-sft-v24 \
  --resume --reset-step

echo "=== [sft-v24] Exporting fp16 weights ==="
python3 -u -c '
import torch
ckpt = torch.load("runs/electron-300m-sft-v24/best.pt", map_location="cpu", weights_only=False)
sd = ckpt["model"] if "model" in ckpt else ckpt
fp16 = {k: (v.half() if torch.is_floating_point(v) else v) for k, v in sd.items()}
torch.save({"model": fp16, "config": ckpt.get("config")}, "runs/electron-300m-sft-v24/weights_fp16.pt")
print("Saved weights_fp16.pt")
'

echo "=== [sft-v24] Exporting Q8_0 GGUF ==="
rm -rf /tmp/hf_sft_v24
python3 scripts/export_hf_llama.py \
  --ckpt runs/electron-300m-sft-v24/best.pt \
  --tokenizer data_sft_300m_v24/tokenizer.json \
  --out /tmp/hf_sft_v24 || true
if [ ! -f /tmp/llama.cpp/convert_hf_to_gguf.py ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
fi
sed -i 's|raise NotImplementedError("BPE pre-tokenizer was not recognized - update get_vocab_base_pre()")|return "gpt-2"|' /tmp/llama.cpp/conversion/base.py
python3 /tmp/llama.cpp/convert_hf_to_gguf.py /tmp/hf_sft_v24 \
  --outfile runs/electron-300m-sft-v24/electron-300m-sft-v24-Q8_0.gguf \
  --outtype q8_0
rm -rf /tmp/hf_sft_v24

echo "=== [sft-v24] Uploading to Kaggle chakmauchit/electron-sft-300m-v24 ==="
python3 -u scripts/kaggle_upload_v5.py \
  --handle chakmauchit/electron-sft-300m-v24 \
  --run-dir runs/electron-300m-sft-v24 \
  --data-dir data_sft_300m_v24 \
  --notes "OOD-hardened Agentic SFT v24 on overtrain-v6 (6.86B base)" || true

date -u > runs/electron-300m-sft-v24/COMPLETED_AT.txt
echo "=== [sft-v24] COMPLETE at $(date -u) ==="
