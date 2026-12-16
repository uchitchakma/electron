"""LoRA supervised fine-tuning for Electron-Coder (Qwen3/Llama-style bases).

Implements the SFT stage of the pipeline:
  JSONL conversations -> ChatML rendering -> assistant-only loss masking ->
  LoRA adapters (q/k/v/o/gate/up/down) -> fp16 + GradScaler training on a
  single 16 GB GPU -> validation loss + sample generations -> merged fp16 model.

Everything is explicit so the process is readable; no TRL/SFTTrainer magic.

Example (on Kaggle T4):
  python -m electron.sft --model Qwen/Qwen3-1.7B \
      --train sft/train.jsonl --val sft/val.jsonl --out runs/coder-sft \
      --epochs 2 --batch-size 4 --grad-accum 4 --max-seq-len 1024 \
      --lr 1e-4 --lora-r 16 --lora-alpha 32 --max-hours 8
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

SAMPLE_PROMPTS = [
    [{"role": "user", "content": "Write a Python function `is_prime(n)` that returns True if n is prime. Explain briefly how it works."}],
    [
        {"role": "system", "content": (
            "You are a helpful coding assistant with access to tools. Available tools:\n"
            "[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
            "\"description\": \"Get the current weather for a city\", \"parameters\": "
            "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, "
            "\"required\": [\"city\"]}}}]\n"
            "When you call a tool, respond with a JSON object like {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}."
        )},
        {"role": "user", "content": "What's the weather in Paris right now?"},
    ],
    [{"role": "user", "content": "This Python function returns the wrong answer. Fix it and explain the bug:\n\ndef average(nums):\n    return sum(nums) / len(nums) if nums else 0\n\nprint(average([1, 2, 3]))  # expected 2.0"}],
]


# --------------------------------------------------------------------------- data
def render_conversation(messages: list[dict]) -> str:
    """Our ChatML-style format (same special tokens Qwen3 was trained on)."""
    return "".join(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n" for m in messages)


def encode_example(messages: list[dict], tokenizer, max_len: int):
    im_end_id = tokenizer.convert_tokens_to_ids(IM_END)
    ids: list[int] = []
    labels: list[int] = []
    for m in messages:
        header = tokenizer.encode(f"{IM_START}{m['role']}\n", add_special_tokens=False)
        body = tokenizer.encode(m["content"], add_special_tokens=False)
        end = [im_end_id] + tokenizer.encode("\n", add_special_tokens=False)
        ids += header + body + end
        if m["role"] == "assistant":
            labels += [-100] * len(header) + body + end
        else:
            labels += [-100] * (len(header) + len(body) + len(end))
    if len(ids) > max_len:
        # Head+tail truncation: keep the prompt (start) and the final answer (end),
        # dropping the middle of long reasoning traces instead of the solution.
        head = int(max_len * 0.55)
        tail_len = max_len - head
        ids = ids[:head] + ids[-tail_len:]
        labels = labels[:head] + labels[-tail_len:]
    if all(l == -100 for l in labels):
        return None
    return ids, labels


def load_examples(jsonl_path: str | Path, tokenizer, max_len: int, cache: str | Path | None = None):
    if cache is not None and Path(cache).exists():
        data = torch.load(cache)
        if data.get("max_len") == max_len:
            print(f"[sft] loaded {len(data['examples']):,} examples from cache {cache}")
            return data["examples"]

    examples = []
    t0 = time.time()
    with open(jsonl_path) as f:
        for line in f:
            row = json.loads(line)
            enc = encode_example(row["messages"], tokenizer, max_len)
            if enc is not None:
                examples.append(enc)
    print(f"[sft] encoded {len(examples):,} examples from {jsonl_path} in {time.time()-t0:.1f}s")
    if cache is not None:
        torch.save({"max_len": max_len, "examples": examples}, cache)
    return examples


def collate(batch, pad_id: int, device):
    maxlen = max(len(x) for x, _ in batch)
    input_ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
    attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids)
        labels[i, :n] = torch.tensor(lab)
        attn[i, :n] = 1
    return input_ids.to(device), attn.to(device), labels.to(device)


def batches(examples, batch_size, rng):
    order = list(range(len(examples)))
    rng.shuffle(order)
    for i in range(0, len(order) - batch_size + 1, batch_size):
        yield [examples[j] for j in order[i:i + batch_size]]


def amp_ctx(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def evaluate(model, val_examples, tokenizer, device, batch_size: int, max_batches: int = 60):
    model.eval()
    losses = []
    for bi, batch in enumerate(batches(val_examples, batch_size, random.Random(123))):
        if bi >= max_batches:
            break
        ids, attn, labels = collate(batch, tokenizer.pad_token_id, device)
        with amp_ctx(device):
            out = model(input_ids=ids, attention_mask=attn, labels=labels)
        losses.append(out.loss.item())
    model.train()
    return sum(losses) / max(len(losses), 1)


@torch.no_grad()
def generate_sample(model, tokenizer, messages, device, max_new_tokens: int = 200,
                    temperature: float = 0.7, top_p: float = 0.9) -> str:
    model.eval()
    was_cache = model.config.use_cache
    model.config.use_cache = True
    prompt = render_conversation(messages) + f"{IM_START}assistant\n"
    ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], dtype=torch.long, device=device)
    out = model.generate(
        ids, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=top_p,
        eos_token_id=[tokenizer.convert_tokens_to_ids(IM_END), tokenizer.eos_token_id],
        pad_token_id=tokenizer.pad_token_id,
    )
    text = tokenizer.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=False)
    model.config.use_cache = was_cache
    model.train()
    return text.split(IM_END)[0].strip()


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--train", default="sft/train.jsonl")
    ap.add_argument("--val", default="sft/val.jsonl")
    ap.add_argument("--out", default="runs/coder-sft")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--log-interval", type=int, default=10)
    ap.add_argument("--eval-interval", type=int, default=100)
    ap.add_argument("--ckpt-interval", type=int, default=200)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    print(f"[sft] device={device} gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"[sft] tokenizer={tokenizer.__class__.__name__} vocab={len(tokenizer)} "
          f"im_end_id={tokenizer.convert_tokens_to_ids(IM_END)}")

    train_examples = load_examples(args.train, tokenizer, args.max_seq_len, out / "train_cache.pt")
    val_examples = load_examples(args.val, tokenizer, args.max_seq_len, out / "val_cache.pt")
    if not train_examples:
        raise SystemExit("no training examples")
    tokens_per_step = args.batch_size * args.grad_accum * args.max_seq_len
    steps_per_epoch = len(train_examples) // (args.batch_size * args.grad_accum)
    total_steps = args.max_steps or int(steps_per_epoch * args.epochs)
    print(f"[sft] train={len(train_examples):,} val={len(val_examples):,} "
          f"steps/epoch={steps_per_epoch} total_steps={total_steps} "
          f"~{total_steps * tokens_per_step / 1e6:.1f}M tokens budget")

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, trust_remote_code=True, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    base_params = sum(p.numel() for p in model.parameters())
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[sft] base params={base_params/1e6:.2f}M  LoRA trainable={trainable/1e6:.2f}M "
          f"({100*trainable/base_params:.2f}%)")
    model.to(device)

    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW([
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    def save_adapter(name: str) -> None:
        model.save_pretrained(out / name)
        print(f"[sft] saved adapter -> {out / name}")

    def get_lr(step: int) -> float:
        warmup = max(1, int(total_steps * args.warmup_ratio))
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))

    def run_generation(tag: str) -> None:
        print(f"[sft] generating samples ({tag})...")
        lines = []
        for msgs in SAMPLE_PROMPTS:
            txt = generate_sample(model, tokenizer, msgs, device)
            lines.append(f"PROMPT: {msgs[-1]['content'][:200]}\n{txt}\n---")
        with open(out / "samples.txt", "a") as f:
            f.write(f"\n===== {tag} =====\n" + "\n".join(lines) + "\n")
        print("\n".join(lines[:1]))

    metrics_path = out / "metrics.csv"
    if not metrics_path.exists():
        metrics_path.write_text("step,loss,val_loss,lr,tok_per_s\n")

    step = 0
    tokens_seen = 0
    best_val = float("inf")
    t_start = time.time()
    rng = random.Random(args.seed)
    model.train()
    running_loss = 0.0
    opt_start_step = 0
    tokens_since_log = 0
    t_log = time.time()

    while step < total_steps:
        for micro_i, batch in enumerate(batches(train_examples, args.batch_size, rng)):
            if step >= total_steps:
                break
            lr = get_lr(step)
            for g in optimizer.param_groups:
                g["lr"] = lr
            ids, attn, labels = collate(batch, tokenizer.pad_token_id, device)
            with amp_ctx(device):
                loss = model(input_ids=ids, attention_mask=attn, labels=labels).loss / args.grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running_loss += loss.item()
            tokens_since_log += ids.numel()

            if (micro_i + 1) % args.grad_accum == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                tokens_seen += args.batch_size * args.grad_accum * args.max_seq_len

                if step % args.log_interval == 0:
                    now = time.time()
                    tok_s = tokens_since_log / max(now - t_log, 1e-9)
                    elapsed = now - t_start
                    eta = (total_steps - step) * (elapsed / max(step - opt_start_step, 1))
                    print(f"step {step:>5}/{total_steps}  loss {running_loss/args.log_interval:.4f}  "
                          f"lr {lr:.2e}  {tok_s/1000:.1f}k tok/s  elapsed {elapsed/60:.1f}m  eta {eta/60:.0f}m")
                    running_loss = 0.0
                    tokens_since_log = 0
                    t_log = now

                if step % args.eval_interval == 0:
                    val_loss = evaluate(model, val_examples, tokenizer, device, args.batch_size)
                    print(f"  [eval] step {step} val_loss {val_loss:.4f} ppl {math.exp(min(val_loss, 20)):.2f}")
                    with open(metrics_path, "a") as f:
                        f.write(f"{step},{running_loss:.4f},{val_loss:.4f},{lr:.6e},{tokens_since_log/max(time.time()-t_log,1e-9):.0f}\n")
                    if val_loss < best_val:
                        best_val = val_loss
                        save_adapter("adapter_best")
                    if step % args.ckpt_interval == 0:
                        save_adapter("adapter_latest")
                        run_generation(f"step {step} / val_loss {val_loss:.4f}")

                if args.max_hours and (time.time() - t_start) / 3600 >= args.max_hours:
                    print(f"[sft] time limit reached at step {step}; saving and stopping")
                    break
            if args.max_hours and (time.time() - t_start) / 3600 >= args.max_hours:
                print(f"[sft] time limit reached at micro-step (rounding up to optimizer step)")
                break
        else:
            continue
        break

    if device.type == "cuda":
        torch.cuda.empty_cache()
    save_adapter("adapter_final")
    run_generation(f"final step {step}")

    if not args.no_merge:
        print("[sft] merging LoRA into base weights (fp16)...")
        merged = model.merge_and_unload()
        merged_dir = out / "merged"
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        print(f"[sft] merged model saved -> {merged_dir}")

    summary = {
        "model": args.model, "steps": step, "epochs": args.epochs,
        "best_val": best_val, "train_examples": len(train_examples), "val_examples": len(val_examples),
        "lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "lora_trainable_params": trainable,
        "base_params": base_params, "minutes": round((time.time() - t_start) / 60, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("[sft] done")


if __name__ == "__main__":
    main()
