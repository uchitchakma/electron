# Distributed training across free machines (EH-DiLoCo)

Electron uses **EH-DiLoCo** (Elastic Heterogeneous DiLoCo) to pool several slow,
different machines instead of needing one fast cluster. Each worker trains on its
own copy for H steps; only the **weight difference** (delta) is exchanged per round.

```
 round r:  G_r  (global checkpoint)
              │
   ┌──────────┼───────────┐
   ▼          ▼           ▼
 worker A   worker B   worker C      train H_A / H_B / H_C steps independently
 (T4)       (TPU)      (Colab)
   │          │           │
   └──── deltas + step counts ────┐
                                  ▼
                    coordinator: weighted average
                    m = β·m + g ;  G_{r+1} = G_r − lr·(g + β·m)
                    (optional: int8 deltas, validation gate)
```

Why it tolerates slow links: one model-sized transfer per round instead of one
gradient transfer per step. Why it tolerates different hardware: workers never
share a runtime, only files.

## Round directory

```
round_000/
  global.pt        # regular Electron checkpoint: {"model", "config"}
  meta.json        # round, step, tokens_seen, workers
  delta_w0.pt      # worker submissions (float32, CPU tensors)
  worker_w0.json   # {"worker", "round", "steps", "tokens", "loss_first", "loss_last", ...}
  momentum.pt      # outer optimizer state (written by coord)
```

## Commands

```bash
# 1) start round 0 from an existing checkpoint
python -m electron.diloco init --ckpt runs/electron-100m/latest.pt --out rounds/000

# 2) each worker (any machine, any accelerator) trains and submits
python -m electron.diloco worker --global rounds/000 --data data100m/train.bin \
    --out rounds/000 --worker-id kaggle-t4 --steps 500 --batch-size 8 --seq-len 1024

# 3) coordinator aggregates into the next round
python -m electron.diloco coord --round rounds/000 --out rounds/001 \
    --outer-lr 0.7 --beta 0.9 --stale-decay 0.8 --compress \
    --val-data data100m/val.bin --val-batches 10
```

Workers only need the round directory. Sync it with any shared mailbox: a
private Hugging Face dataset repo (`huggingface-cli upload`), a GitHub release,
an object bucket, or a shared drive. Nothing in the protocol assumes a fast link.

## Hardening options (`coord`)

| Flag | Effect |
|---|---|
| `--stale-decay 0.8` | late workers still contribute, down-weighted by rounds of staleness |
| `--compress` | int8 deltas with per-worker error feedback (~4× smaller transfers) |
| `--val-data ... --val-batches 10` | accept the round only if held-out loss improves; retry once at half outer LR, else reject |
| `--outer-lr`, `--beta` | outer Nesterov optimizer (DiLoCo defaults: 0.7, 0.9) |

## Heterogeneous workers

Each worker reports `steps` and `tokens`; the coordinator weights deltas by
steps. Fast workers simply do more steps per round. A worker that misses a
round can submit late and is weighted by `--stale-decay`.

## Device support

`electron/backends.py` abstracts CUDA, TPU (XLA), MPS and CPU: device selection,
autocast (bf16 on TPU, fp16 on T4), `xm.optimizer_step`, and `xm.mark_step`.
The protocol files are plain CPU float32, so a TPU worker and a CUDA worker can
submit deltas to the same round.

## Local experiment (results)

`scripts/diloco_experiment.py` on the TinyStories tokens with a 1.31M-param Electron,
2 simulated workers, 5 rounds:

| Config (inner steps, outer LR, β) | Held-out loss over rounds |
|---|---|
| 100, 0.7, 0.9 | 8.36 → 5.43 → 4.84 → 4.41 → 4.11 → **3.99** (all rounds accepted) |
| 100, 1.0, 0.0 | 8.36 → 5.63 → 4.84 → 4.48 → 4.26 → 4.11 |
| 25, 0.7, 0.9 | 8.36 → 7.05 → 5.93 → 5.46 → 5.11 → 4.89 |

Default recommendation: **100 inner steps per worker per round, outer LR 0.7, β 0.9**.
The validation gate also caught a real sign bug during development (the outer step was
subtracting worker updates instead of adding them), rejecting every bad round.

**Quality vs. a single worker at equal tokens** (same tiny model, 512k tokens total):

| Mode | Tokens | Held-out loss |
|---|---|---|
| Single worker, 1,000 continuous steps | 512,000 | **3.6757** |
| Distributed, 5 rounds × 2 workers × 100 steps | 512,000 | **3.9883** |

Distributed is ~8.5% worse per token but ~2× faster in wall-clock with 2 workers (each
round costs one worker's 100 steps, not two). More workers widen the speed advantage
while the quality gap stays modest.

**Tuning sweep** (all at 512k total tokens, 2 workers, final held-out loss):

| Variant | Loss |
|---|---|
| Single worker (baseline) | **3.6757** |
| H=100, outer 0.7, β 0.9 | 3.9883 |
| **H=50, outer 0.7, β 0.9** | **3.9278** (best distributed) |
| H=25, outer 0.7, β 0.9 | 3.9396 |
| H=100, inner LR 1e-4 | 4.4782 |
| H=50, batch 8 | 4.1780 |
| H=50 + EMA 0.6 | 3.9609 |
| H=50 + EMA 0.8 | 4.1157 |

Shorter sync intervals help a little; lower inner LR, larger worker batches and weight
EMA all hurt. Distributed needs roughly 1.4× more tokens to match single-worker quality,
which still leaves it ~1.4× faster in wall-clock.

## Caveats

- Sharing accounts across people can violate Kaggle's terms; friends running
  their own sessions under their own accounts is the safer arrangement.
- Quality can degrade if workers drift too far apart (sync interval too long) or
  if data order differs wildly; the validation gate is the safety net.
- More workers reduce wall-clock, not the total compute needed.
