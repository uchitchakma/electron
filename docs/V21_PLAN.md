# Electron SFT v21 — FRESH consolidated from overtrain-v4 (2026-12-30)

## Why fresh, not chained
Chained SFT v13→v19 plateaued: v18 live 26.0/41 + Hindi 10.5/15 =
combined 36.5/56; v19 combined 34.5 (Hindi regress), v20 broad chained
combined ~28 (Hindi ~4, math regress, greeting name hallucination).
Diagnosis: tiny-LR chaining memorizes fallback shells; broad dilution in
v20 cut Hindi/math replay below v18 strength. V21 tests the ceiling
hypothesis properly: ONE consolidated dataset with all wins at v18
strength + broad/abstention, trained fresh from base
`overtrain-v4/best.pt` step 15000 (script asserts step==15000).
300M ceiling NOT declared; 500M only after ceiling evidence + Uchit
test/permission. Small model, big power, efficient.

## Dataset (build_sft_v21.py, seed 2121)
Train 64,992 ex / 8,652,829 tok (mask 0.669), val 999/0.13M.
train.bin sha256 3b208ec102a30d74ea0623849e01b6a2c350986f1996eba5b8bee131ab201041.
- V18-strength replay: arithmetic 6,500, hindi_fact 5,193, translation
  4,790, factual_v18 4,199, hinglish 2,800, instruction 2,794,
  basic_chat 2,400, multiturn 2,200, identity_neg 1,000, hindi_dev 800,
  calc_tool 800, agent 1,600+file 800, long_form_synth 1,600.
- Broad (trimmed vs v20): broad_chat 2,600, broad_qa 2,488,
  broad_code 2,400, broad_instruction 2,000, hindi_broad 2,388.
- Abstention 2,577: unknown/future/realtime/private/obscure/personal
  -> don't know + how to check; known-contrast weight raised 14->24
  (anti over-abstain; v20 known 2/6), known bank +12x8/blue+yellow/
  India capital/minutes/Jupiter/spider. Packed "I don't know" x1,734.
- Greeting no-name fix: broad_chat greeting shell bug fixed (answer
  name only when user gave it); packed plain-greeting name leaks = 0.
  greeting_v19 1,705. Hindi canonical packed: name x904, capital x357.
- Poison scan packed: Chapter14 0, @gmail 0. HF slices landed
  (PYTHONPATH user-site pyarrow). Curated 600x2.

## Training (launch_v21/)
Fresh base, 750 steps, batch 4x8x2048 = 65,536 tok/step, 49.2M tokens
seen (~5.7 packed epochs, random windows), LR 2e-5 cosine min_ratio
0.05, warmup 40, wd 0.05, clip 1.0, eval/ckpt/sample every 75.
Justification: v13 fresh 470 steps LR2e-5 reached 12/41 from base;
chained total to v18 was 1,370 steps. 750 steps in one cosine anneal
lets format+Hindi+math+broad co-adapt instead of sequential overwrite;
checkpoints every 75 allow eval of 450/600/750 (best-val + final) and
early-ceiling read. ~80 min train at 10.3k tok/s, ~100 min VM on-time.
Disk: script requires >4x init ckpt free (~14GB); expand/clean verified
duplicates while stopped if needed. Watchdog+trap shutdown, copy-not-
symlink seed, sha assert, mask_data keys.

## Gate (deploy only on pass; rollback v18 live)
- Combined original41+Hindi15 > 36.5/56, Hindi >= 10.5/15
- Abstention >= 9/12, zero fabricated specifics; known contrast >= 5/6
- Greeting 6/6 no identity denial, no invented name
- Identity teacher probes clean EN/Hinglish/Devanagari
- Multiturn/web preserved; no category regress >0.5 vs v18
- Evaluate best-val + final (+600 if close); deploy everywhere only on
  pass (Oracle/website/Kaggle/GitHub/GGUF/Mac), else preserve + DPO next.
Ceiling evidence if v21+DPO both <+1 combined with same failures.
