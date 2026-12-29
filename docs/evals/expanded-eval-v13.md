# Electron SFT v13 — Expanded Eval vs v12 Gate (Oracle CPU API)

Date: 2026-12-29. Same 41 prompts/scoring as v12 (pass=1, partial=0.5).
Results: `expanded_v13_best_results.json` (step 400), `expanded_v13_final_results.json` (step 470).

## Totals
- v12: **4.0/41 (9.8%)**, zero clean passes, avg 39 words
- v13 best (400): **11.5/41 (28.0%)**, avg 32.1 words
- v13 final (470): **12.0/41 (29.3%)**, avg 34.3 words — deployed live on Oracle

## Category scores (v12 / best400 / final470)
| Category | v12 | best | final |
|---|---:|---:|---:|
| basic_chat | 0.5/2 | 1.5 | 1.5 |
| typo | 0/3 | 2.0 | 2.0 |
| grammar_error | 0.5/2 | 0 | 0 |
| hinglish | 0/2 | 1.0 | 0.5 |
| multiturn | 0/3 | 0.5 | 0.5 |
| factual | 0.5/4 | 1.0 | 1.0 |
| math | 0/4 | 0.5 | 0.5 |
| reasoning | 0/2 | 0 | 0 |
| instruction | 0/3 | 0 | 0 |
| python | 0/3 | 2.0 | 2.0 |
| web_code | 1.0/2 | 0 | 0 |
| bug_fix | 0.5/2 | 0.5 | 0.5 |
| long_form | 0/2 | 0 | 0 |
| identity | 0.5/2 | 1.0 | 1.5 |
| agent | 0/3 | 1.0 | 1.5 |
| summarization | 0.5/1 | 0.5 | 0.5 |
| translation | 0/1 | 0 | 0 |

## Gate criteria
| Criterion | Target | best400 | final470 |
|---|---|---|---|
| Overall | >4.0/41 | ✅ 11.5 | ✅ 12.0 |
| typo+Hinglish | ≥3/5 | ✅ 3.0 | ❌ 2.5 |
| math | ≥2/4 | ❌ 0.5 | ❌ 0.5 |
| multiturn | ≥2/3 | ❌ 0.5 | ❌ 0.5 |
| identity | 2/2 | ❌ 1.0 | ❌ 1.5 |
| long-form | ≥400 words | ❌ 24/107 | ❌ 128/123 |

## What improved (examples)
- Typo intent: "wht is teh capitel of franse?" → "The capital of France is Paris."; typo Python request → clean `def add(a,b)`.
- Python: palindrome and word-frequency now fully correct (were 0/3).
- Agent: `read_file notes.txt` tool call correct both; final also emits write_file (wrong path/content, partial).
- Identity: no teacher persona; final answers identity cleanly; no Emily/email.
- Factual: Tokyo correct; basic chat clean, no persona drift.

## Still broken
- Arithmetic: chains still wrong (45+37=485/432, 17×24=1720); math-04 answer 60 by coincidence (first leg only).
- Multiturn memory: name/city/business recall still fails (identity deflection); teal only partial.
- Long-form: stops ~120 words, off-topic chapter text; length control not learned.
- Instruction/format, reasoning, translation, grammar: still ~0. Web code regressed (no complete button/card).
- Hinglish: understands/responds in mix but shallow, no real steps.

## Deploy decision
Final (470) beats v12 overall (12.0 vs 4.0) with identity improved (1.5 vs 0.5, no teacher/Emily regression), so per Uchit's deploy-if-wins authorization **v13 final is live on Oracle** (`weights.pt` md5 matches `weights_v13_final.pt`; /health ok; identity chat verified).
Rollback: `~/electron-api/model/weights_v12_backup_20261229.pt` on Oracle (md5 verified vs original v12), plus untouched `weights_v12_raw.pt.bak`. Candidate files kept: `weights_v13_best.pt`, `weights_v13_final.pt`.
Gate sub-criteria mostly unmet — v13 is a step, not the goal. Next loop: arithmetic/multiturn/long-form/instruction data + DPO/rejection sampling.
