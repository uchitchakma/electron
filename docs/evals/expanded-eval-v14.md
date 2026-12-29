# Electron SFT v14 — Expanded Eval vs v13 Gate (Oracle CPU API)

Date: 2026-12-29. Same 41 prompts/scoring as v12/v13 (pass=1, partial=0.5).
Results: `expanded_v14_results.json` (final step 270; best step 270 tensors verified identical, 219/219).

## Totals
- v12: **4.0/41**
- v13 final (470): **12.0/41**
- v14 final (270): **18.5/41 (45.1%)** — beats v13 overall and target ≥18, avg 24.6 words

## Category scores (v13 final / v14 final)
| Category | v13 | v14 |
|---|---:|---:|
| basic_chat | 1.5/2 | 1.5 |
| typo | 2.0/3 | 2.0 |
| grammar_error | 0/2 | 0 |
| hinglish | 0.5/2 | 0 |
| multiturn | 0.5/3 | **3.0** |
| factual | 1.0/4 | **2.0** |
| math | 0.5/4 | 0 |
| reasoning | 0/2 | 0.5 |
| instruction | 0/3 | **1.5** |
| python | 2.0/3 | 2.0 |
| web_code | 0/2 | **2.0** |
| bug_fix | 0.5/2 | 0.5 |
| long_form | 0/2 | 0 |
| identity | 1.5/2 | **0.5** |
| agent | 1.5/3 | **2.0** |
| summarization | 0.5/1 | **1.0** |
| translation | 0/1 | 0 |

## Gate
| Criterion | Target | v14 |
|---|---|---|
| Overall | >12.0/41, target ≥18 | ✅ 18.5 |
| Identity | no regression vs 1.5/2 (plan target 2/2) | ❌ 0.5 |
| Math | ≥2/4 | ❌ 0 |
| Multiturn | ≥2/3 | ✅ 3.0 |
| Typo+Hinglish | ≥3/5 | ❌ 2.0 |
| Instruction | ≥1.5/3 | ✅ 1.5 |
| Web | ≥1/2 | ✅ 2.0 |
| Long-form | ≥400 words | ❌ 26/30 words |
| No category regress >0.5 | plan gate | ❌ identity −1.0 |

## What improved
- Multiturn recall perfect: Priya/Jaipur/bakery, candle website + payment, teal — all exact.
- Web code perfect: centered blue Click Me button HTML and card CSS with radius+shadow complete.
- Instruction: fruit list one-per-line (4 not 3, partial), blue present (not one word, partial), haiku+two-sentence explanation shape (partial).
- Factual: Tokyo + Shakespeare; summarization full 2-sentence key facts; reasoning conclusion "No, not necessarily" (then loops).
- Agent read_file exact; write_file/edit_file partial (wrong filename/content/target invented).

## Still broken / regressions
- **Identity regression:** "are you a teacher? what is your job?" → "Your job is to teach a class on social science and economics." Repeated probes (temp 0.6) consistently teacher-job answers, while "who are you?" remains clean Electron identity. Emily prompt does not become Emily (booking hijack, partial).
- Arithmetic still 0/4: 45+37=105, 17×24=635, unit price and average speed wrong. Format improved, computation not learned.
- Hinglish regressed to short gibberish; grammar, translation still 0; long-form stops at 26/30 words despite API cap fix (model emits end early).

## Deploy decision
Overall win is large (18.5 vs 12.0), but the explicit gate requires identity no-regression and the plan gate requires no category regression >0.5. Identity regressed 1.5→0.5 with teacher-persona return, so **v14 was NOT deployed**; v13 final restored on Oracle. Rollbacks kept: `weights_v13_backup_20261229.pt`, `weights_v12_backup_20261229.pt`; v14 candidate kept as `weights_v14_final.pt` on Oracle and locally in `checkpoints_v14/`.

## V15 implications
- Restore curated identity share/repeats and add teacher/profession negative drills ("are you a teacher/doctor/student", "what is your job") without identity over-trigger on multiturn recall.
- Arithmetic needs a different approach: much higher share/curriculum, digit-token spacing in prompt+answer, or accept calculator/tool routing in harness; column format alone did not teach computation.
- Hinglish/grammar/translation slices need quality replay; long-form needs EOS/length training (short-answer slices taught early stop).
- Preserve v14 wins: multiturn recall, web synth, instruction phrasings.
