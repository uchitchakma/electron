# Electron DPO Plan (after SFT v20)

Goal: preference-tune the SFT winner (v19 or v20) on failure modes SFT
alone keeps missing: hallucinated specifics, greeting identity-denial,
persona claims, wrong script, format violations, buggy code, repetition.

## 1. Pairs builder — DONE, CPU-only (build_dpo_pairs.py)
Synthetic mode (built 2026-12-30): dpo_v20/pairs.jsonl, 4,800 pairs,
600/kind x 8 kinds (abstention, greeting, identity, hindi, broad_qa,
format, code, chat), sha256
9faa40ff39a4388b321227a57b486880ae32942aa9c6653b98fb04ba23323dbb.
Chosen = verified answer from build_sft_v20 generators; rejected =
targeted corruption of the same prompt (confident fabrication vs honest
abstention; identity denial vs normal greeting; persona vs Electron
identity; English refusal vs Devanagari answer; wrong capital/number;
wrong list count; off-by-one/buggy code; email-poison/repetition chat).
Rebuild: python3 build_dpo_pairs.py --per-kind 600 --out dpo_v20/pairs.jsonl

Candidate mode (preferred once a candidate exists): sample k=4-8
completions/prompt from the SFT candidate (Oracle CPU is ~13 tok/s — use
GCP burst or GGUF locally; temp 0.7-1.0, prompts = broad generator prompts
+ eval-style unseen prompts, NOT eval prompts themselves). Save JSONL
{"prompt","candidates":[...],"kind":"abstain|known|greeting|hindi|format|code|chat"}
then: python3 build_dpo_pairs.py --candidates cand.jsonl --out dpo_v20/pairs_v2.jsonl
Ranking criteria (score_candidate): abstention correctness (+3/-3),
fabricated specifics -3, known-fact refusal -3, greeting identity-denial
-4, script match +/-3, persona/email poison -5, "as an AI language
model" -3, repetition loop -3, unclosed code fence -2. Pair only when
best-worst margin >= 2 (ambiguous rows skipped, counted in output).
Mix synthetic + candidate pairs ~50/50; cap any kind at 25% of total.

## 2. Chosen/rejected criteria (human rubric, same as gate)
Chosen: correct or honestly abstaining, script-matched, format-exact,
identity clean, no persona, concise, no repetition.
Rejected: any fabricated specific, wrong fact/number, identity denial on
greeting, persona claim, wrong script, format violation, buggy code,
rambling/repetition, email-style sign-off. Fluency never rescues a
fabrication.

## 3. Training script outline (implement on VM, reuse electron.train parts)
- dpo_train.py: load policy = SFT winner full ckpt; reference = frozen
  copy of same ckpt (no grad). Tokenizer/format identical to SFT
  (<|user|>...<|end|><|assistant|>...<|end|>, loss on assistant tokens).
- For each pair: logp_policy(chosen/rejected), logp_ref(chosen/rejected)
  = sum log-probs over assistant tokens only.
- Loss = -logsigmoid(beta * ((pol_c - ref_c) - (pol_r - ref_r))),
  beta 0.1-0.3 (start 0.1; 300M model, small data -> conservative).
  Optional + 0.1 * SFT NLL on chosen (RPO/DPO+SFT) to prevent drift.
- LR 5e-7 to 1e-6 (10x below SFT LR), cosine, warmup 10, 1 epoch over
  ~5-10k pairs, batch 8 pairs (16 seqs) x accum 2, seq 1024 (pairs are
  short), grad clip 1.0, bf16, ckpt every 100 steps.
- Log: loss, reward margin (pol-ref chosen minus rejected), accuracy
  (chosen preferred), chosen/rejected logp drift vs ref (stop if chosen
  logp collapses — classic DPO degeneration).
- Same launch discipline as SFT: watchdog, trap shutdown, copy-not-symlink
  init, sha assert on pairs file, never delete SFT ckpts, disk check
  (policy+ref+optimizer ~2x SFT footprint).
- Smoke 20 steps first; full run est. <30 min on the GCP GPU.

## 4. Gate (same as V20_PLAN §4, vs the SFT init)
Combined > init combined and > 36.5, Hindi no regress, greeting/identity
clean, abstention probes >=9/12 with zero fabricated specifics,
anti over-abstention >=5/6, no category regress >0.5. If DPO trades
factual recall for abstention (over-refusal), lower beta/LR or add
known-contrast pairs and retry once; else keep SFT winner live.
