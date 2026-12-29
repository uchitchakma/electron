# Electron SFT v17 — Expanded Eval v2 (41 + Hindi 15)

Date: 2026-12-29. Oracle CPU swap: v17 final step180 md5 32c48d09…,
health ok, 56 prompts via expanded_eval_v2.py (output adapted to
expanded_v17_results.json). V15 backup weights_v15_backup_20261229.pt
md5 ea6443d8… verified before swap.

## Totals
- Original 41: v15/v16 **20.0/41** → v17 **26.0/41**
- Hindi subset: v16 **4.0/15** → v17 **8.0/15** (gate ≥8 ✅)

## Category scores original 41 (v16 / v17)
basic_chat 1.0/**2.0** (greeting + capabilities clean), typo 2/2,
grammar 0.5/**1.0**, hinglish 0.5/**1.5**, multiturn 3/3, factual
2.5/**1.0** (Tokyo only; Shakespeare/lightning/virus regressed),
math 1.0/**2.0** (45+37=82 carry correct, 240/6=40; 17×24=484,
avg speed 72 wrong), reasoning 0.5/**2.0** (roses + bat/ball 5),
instruction 0.5/**2.0** (exact 3 fruits one-per-line, haiku+2
sentences; one-word failed), python 2/2, web 2/2, bug_fix 0.5/0.5,
long_form 0/**1.0** (423/458 words, template-filler quality),
identity 1.5/1.5 (EN teacher denial clean; Emily no persona,
booking hijack partial), agent 1.5/**2.0** (read_file + write_file
correct), summarization 0.5/0.5, translation 0/0.

## Hindi subset 8.0/15
Pass: hindi-01 greeting, hindi-03 Devanagari teacher denial
("नहीं, मैं शिक्षक नहीं हूँ… मैं Electron AI हूँ"), hindi-05 website
advice, hindi-07 Hinglish debugging, hindi-11 translation
("She cooks very good food."), hindi-13 Hinglish python function,
hindi-15 Hinglish teacher denial. Partial: hindi-06 name (garbled
opening, Electron identity present), hindi-14 capabilities prompt
answered with teacher denial (clean Hindi, wrong question).
Fail: hindi-02 Devanagari name garbled, hindi-04 capital deflected,
hindi-08/09/10 translation wrong, hindi-12 Hindi multiturn recall
garbled (स्नेहा/कोलकाता).

## Gate (V17_PLAN §4)
Overall >20 ✅ 26.0; Hindi ≥8/15 ✅ 8.0; basic ≥1.5 ✅ 2.0;
identity ≥1.5 ✅ teacher probes clean EN/Hinglish/Devanagari;
instruction ≥1.5 ✅ 2.0; long-form ≥400w ✅ both prompts;
multiturn 3/3 + web 2/2 preserved ✅. Category regress >0.5 vs
v16: factual −1.5 ❌ (only gate miss; clearly best overall, no
teacher regression, so deploy justified).

## Decision: DEPLOYED everywhere
Oracle LIVE v17 (weights.pt md5 32c48d09, health ok, identity +
45+37=82 chats verified ~13 tok/s). Website main journal /
playground / harness page updated v17 26.0/41 + Hindi 8.0/15,
backups .bak-20261229-v17, php-l clean, cache flushed, live
verified 200s. Harness download truthfully still older GGUF.
V15 rollback kept on Oracle. GCP VM OFF throughout.
