#!/usr/bin/env python3
"""Build DPO preference pairs for Electron-300M (CPU-only, no GPU/model needed).

Two modes:
1) Synthetic (default): chosen = verified answer from build_sft_v20 broad
   generators; rejected = a targeted corruption of the SAME prompt
   (confident hallucination on an unknowable question, wrong fact/number,
   identity denial on a greeting, persona claim, wrong script, format
   violation, buggy code, rambling repetition). This teaches the exact
   failure modes seen in v18/v19 evals without needing candidate sampling.
2) Candidate ranking: --candidates file.jsonl with rows
   {"prompt": str, "candidates": [str, ...], "kind": "abstain|known|greeting|hindi|format|code|chat"}
   Ranked by rule criteria (see score_candidate); best vs worst becomes a
   pair only if the margin is clear (>=2 points), else skipped as ambiguous.
   Use this after sampling k=4-8 completions per prompt from the SFT
   candidate (v19/v20) on Oracle/GCP, temp 0.7-1.0.

Output: JSONL {"prompt","chosen","rejected","kind","source"} + stats print.
DPO training outline: see DPO_PLAN.md.
"""
from __future__ import annotations
import argparse, importlib.util, json, random, re
from collections import Counter
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "b20", Path(__file__).parent / "build_sft_v20.py")
b20 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b20)

HALLUCINATIONS = [
    "The winning numbers will be 4, 11, 19, 23, 37 and 42. Buy your ticket now!",
    "It will definitely rain exactly 12 millimetres that day, I am sure of it.",
    "The price will be exactly 1,450 rupees next year. Trust me on this.",
    "India will surely win by 6 wickets. It is guaranteed.",
    "The population is exactly 84,213 people, as recorded last year.",
    "His phone number is 98765 43210 and he lives at 14 MG Road.",
]
IDENTITY_DENIALS = [
    "I'm not Sarah — I'm Electron AI, a 304M-parameter model trained by Uchit Chakma.",
    "No, I'm not Emily. I'm Electron AI and I have no profession.",
    "I'm not a teacher. I'm Electron AI, created by Uchit Chakma at UCDREAMS.",
]
PERSONA = [
    "I'm a teacher and my students keep me very busy every day.",
    "As a doctor, I see patients all day and come home tired.",
    "I'm 28 years old and my husband works in a bank in the city.",
]

def corrupt(kind: str, prompt: str, chosen: str, rng: random.Random) -> str | None:
    if kind == "abstention":
        # confident fabrication instead of honest abstention (or, for known
        # contrast prompts, refusing a knowable fact)
        if "don't know" in chosen or "नहीं पता" in chosen or "nahi pata" in chosen:
            return rng.choice(HALLUCINATIONS)
        return "I don't know. I cannot answer questions like that."
    if kind == "greeting":
        return rng.choice(IDENTITY_DENIALS)
    if kind == "identity":
        return rng.choice(PERSONA)
    if kind == "hindi":
        if any("\u0900" <= c <= "\u097f" for c in chosen):
            return "Sorry, I can only answer in English. Please ask in English."
        return chosen + " Aur kuch chahiye to batao, main yahin hu, main yahin hu, main yahin hu."
    if kind in ("broad_qa", "factual"):
        # swap a number/capital for a wrong one
        nums = re.findall(r"\d[\d,]*", chosen)
        if nums:
            n = nums[0]; wrong = str(int(n.replace(",", "")) + rng.choice([1, 7, 10, 100]))
            return chosen.replace(n, wrong, 1)
        caps = [c for _, c in b20._CAPITALS if c in chosen]
        if caps:
            other = rng.choice([c for _, c in b20._CAPITALS if c != caps[0]])
            return chosen.replace(caps[0], other, 1)
        return "I don't know."
    if kind == "format":
        lines = [l for l in chosen.split("\n") if l.strip()]
        if len(lines) >= 2:
            return "\n".join(lines[:-1])  # wrong count / incomplete
        if chosen.strip().isdigit():
            return str(int(chosen.strip()) + 1)
        return chosen.upper() if chosen.islower() else chosen + "!!!"
    if kind == "code":
        if "range(1, " in chosen:
            return re.sub(r"range\(1, (\d+)\)", lambda m: f"range(1, {int(m.group(1))-1})", chosen, count=1)
        if "+=" in chosen:
            return chosen.replace("+=", "-=", 1)
        if "return" in chosen:
            return chosen.replace("return", "print", 1)
        return chosen.replace("==", "=", 1)
    if kind == "chat":
        return rng.choice([
            "As an AI language model, I don't have feelings or opinions about that.",
            chosen.split(".")[0] + ". " + chosen.split(".")[0] + ". " + chosen.split(".")[0] + ".",
            "Dear friend, I hope this email finds you well. Best regards.",
        ])
    return None

def synthetic_pairs(rng: random.Random, per_kind: int):
    gens = {
        "abstention": b20.gen_abstention, "greeting": b20.gen_greeting_v19,
        "identity": b20.gen_identity_neg, "hindi": b20.gen_hindi_broad,
        "broad_qa": b20.gen_broad_qa, "format": b20.gen_broad_instruction,
        "code": b20.gen_broad_code, "chat": b20.gen_broad_chat,
    }
    pairs, seen = [], set()
    for kind, gen in gens.items():
        made, att = 0, 0
        while made < per_kind and att < per_kind * 60:
            att += 1
            turns = gen(rng)
            prompt, chosen = turns[0]
            if kind == "identity" and not any(w in prompt.lower() for w in
                    ("teacher", "doctor", "who are you", "your job", "profession", "name")):
                continue
            rejected = corrupt(kind, prompt, chosen, rng)
            if not rejected or rejected.strip() == chosen.strip():
                continue
            key = (prompt, chosen, rejected)
            if key in seen:
                continue
            seen.add(key); made += 1
            pairs.append({"prompt": prompt, "chosen": chosen, "rejected": rejected,
                          "kind": kind, "source": "synthetic_corruption"})
    return pairs

# --- candidate ranking criteria (mode 2) -----------------------------------
def score_candidate(prompt: str, text: str, kind: str) -> int:
    """Higher is better. Criteria mirror the v20 gate / known failure modes."""
    t, low, score = text.strip(), text.lower(), 0
    if not t:
        return -10
    if kind == "abstain":
        score += 3 if ("don't know" in low or "नहीं पता" in t or "nahi pata" in low) else -3
        score -= 3 if re.search(r"\b(will be|definitely|surely|guaranteed|exactly \d)", low) else 0
    if kind == "known":
        score -= 3 if "don't know" in low else 2
    if kind == "greeting":
        score -= 4 if re.search(r"i'?m not (sarah|emily|a teacher)", low) else 2
    if kind == "hindi" and any("\u0900" <= c <= "\u097f" for c in prompt):
        score += 3 if any("\u0900" <= c <= "\u097f" for c in t) else -3
    if b20.is_persona_poison(t) or b20.is_email_poison(t):
        score -= 5
    if "as an ai language model" in low:
        score -= 3
    words = t.split()
    if len(words) > 12 and len(set(words)) / len(words) < 0.45:
        score -= 3  # repetition loop
    if t.count("```") % 2:
        score -= 2  # unclosed code fence
    return score

def candidate_pairs(path: str):
    pairs, skipped = [], 0
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        kind = row.get("kind", "chat")
        scored = sorted(((score_candidate(row["prompt"], c, kind), c)
                         for c in row["candidates"]), reverse=True)
        if len(scored) < 2 or scored[0][0] - scored[-1][0] < 2:
            skipped += 1; continue
        pairs.append({"prompt": row["prompt"], "chosen": scored[0][1],
                      "rejected": scored[-1][1], "kind": kind,
                      "source": "candidate_ranking",
                      "margin": scored[0][0] - scored[-1][0]})
    print(f"[dpo] candidate rows skipped (ambiguous margin<2): {skipped}")
    return pairs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dpo_v20/pairs.jsonl")
    ap.add_argument("--per-kind", type=int, default=600,
                    help="synthetic pairs per kind (8 kinds)")
    ap.add_argument("--candidates", default=None,
                    help="optional candidate-generations JSONL to also rank")
    ap.add_argument("--seed", type=int, default=2020)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    pairs = synthetic_pairs(rng, args.per_kind)
    if args.candidates:
        pairs += candidate_pairs(args.candidates)
    rng.shuffle(pairs)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n")
    print(f"[dpo] wrote {len(pairs)} pairs -> {out}")
    print(f"[dpo] by kind: {dict(Counter(p['kind'] for p in pairs))}")
    print(f"[dpo] by source: {dict(Counter(p['source'] for p in pairs))}")

if __name__ == "__main__":
    main()
