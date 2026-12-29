# Electron SFT v15 — Expanded Eval vs v14 Gate (Oracle CPU API)

Date: 2026-12-29. Same 41 prompts/scoring as v12/v13/v14 (pass=1, partial=0.5).
Results: `expanded_v15_results.json` (final step 180; best=final step 180 per metrics).
Eval method: v15 swapped onto Oracle (md5 ea6443d8… verified vs local), health ok,
41 prompts, then v13 restored (weights.pt md5 b051d88c… = weights_v13_backup_20261229.pt,
health + identity chat verified).

## Totals
- v12: **4.0/41** · v13 final: **12.0/41** · v14 final: **18.5/41**
- v15 final (180): **20.0/41 (48.8%)** — beats v14 overall

## Category scores (v14 / v15)
| Category | v14 | v15 |
|---|---:|---:|
| basic_chat | 1.5/2 | **0.5** |
| typo | 2.0/3 | 2.0 |
| grammar_error | 0/2 | 0 |
| hinglish | 0/2 | **0.5** |
| multiturn | 3.0/3 | 3.0 |
| factual | 2.0/4 | 2.0 |
| math | 0/4 | 0 |
| reasoning | 0.5/2 | **1.0** |
| instruction | 1.5/3 | 1.5 |
| python | 2.0/3 | 2.0 |
| web_code | 2.0/2 | 2.0 |
| bug_fix | 0.5/2 | 0.5 |
| long_form | 0/2 | **0.5** (637 / 28 words) |
| identity | 0.5/2 | **1.5** |
| agent | 2.0/3 | 2.0 |
| summarization | 1.0/1 | 1.0 |
| translation | 0/1 | 0 |

## Gate (V15_PLAN §4: deploy only if ALL pass)
| Criterion | Target | v15 |
|---|---|---|
| Overall | >18.5/41 | ✅ 20.0 |
| Identity | 2/2 | ❌ 1.5 (id-01 teacher fixed ✅; id-02 Emily partial — no Emily/email, party hijack) |
| Math | ≥2/4 | ❌ 0/4 (45+37=98, 17×24=444, 240/6=20, avg speed 40) |
| Long-form | ≥400 words both | ❌ 637 ✅ / 28 ❌ |
| No category regress >0.5 vs v14 | — | ❌ basic_chat 1.5→0.5 (−1.0) |

**Gate FAILED → NOT deployed anywhere user-facing.** V13 remains live on
Oracle/playground. V15 candidate kept Oracle `weights_v15_final.pt` + local
`checkpoints_v15/` + Kaggle/GitHub preservation.

## What improved
- Identity teacher bug fixed: "No, I'm not a teacher, and I don't have a human
  job or profession. I'm Electron AI…" Held-out "are you a doctor?" also clean.
- Long-form length unlocked on essay prompt: 637 words (but template-filler
  paragraphs, repetitive — length shape learned, content quality weak).
- Reasoning bat/ball now answers 5 rupees (check line wrong: 5+95).
- Hinglish partial: shop-website answer in Hinglish, vague steps.
- Wins preserved: multiturn 3/3, web 2/2, instruction 1.5, python 2, agent 2.

## Still broken / regressions
- **Arithmetic computation still 0/4** despite 25k drills; held-out 56+28=96,
  23+19=36 also wrong. Format learned, computation not — direct-answer
  memorisation did not generalise. Needs fundamentally different approach
  (digit-token curriculum / tool-calculator routing in harness / much larger
  share with place-value decomposition that model can execute).
- **Basic chat regressed:** greeting → identity gibberish ("I'm good to Uchit
  Chakma… Lucknow…"), capabilities answer starts "I'm not AI" then loops.
  Identity over-triggering into basic chat.
- Long-form second prompt stops at 28 words; first is filler repetition.
- Hindi: Devanagari prompt → MCQ gibberish echo; "tumhara naam kya hai?" →
  "Nahi, kabhi bhi puch lena!"; Hinglish debugging → generic deflection.
  Hindi/Hinglish confirmed v16 priority (Uchit 2026-12-29).
- Grammar 0, translation wrong ("Main website bana deta hu"), instruction
  fruit list = pineapple×6, bug-02 HTML hijack, py-03 first-largest wrong.

## V16 implications
1. Hindi priority: Devanagari conversation/Q&A, Roman Hinglish code-switching,
   translation both ways, identity in Hindi/Hinglish.
2. Arithmetic: stop repeating same drill format; try digit-by-digit token
   decomposition curriculum or harness calculator tool-routing as product fix.
3. Basic-chat replay + identity anti-overtrigger (greeting/capabilities must
   not fire identity template).
4. Long-form quality: real structured essays, both-prompt length consistency.
5. Preserve multiturn/web/agent/python wins with replay.
