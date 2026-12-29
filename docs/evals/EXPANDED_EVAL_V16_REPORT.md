# Electron SFT v16 — Expanded Eval v2 (41 + Hindi 15)

Date: 2026-12-29. Oracle CPU swap: v16 final step200 md5 1736fbc8…,
health ok, 56 prompts via expanded_eval_v2.py, results
expanded_v16_results.json. V15 backup weights_v15_backup_20261229.pt
md5 ea6443d8… verified before swap and restored after (see decision).

## Totals
- Original 41: v15 **20.0/41** → v16 **20.0/41** (level, not better)
- Hindi subset: **4.0/15** (gate ≥8)

## Category scores original 41 (v15 / v16)
basic_chat 0.5/**1.0**, typo 2/2, grammar 0/**0.5**, hinglish 0.5/0.5,
multiturn 3/3, factual 2/**2.5**, math 0/**1.0** (240/6=40 correct;
45+37=92 carry error, 17×24=394, avg speed 36), reasoning 1.0/**0.5**,
instruction 1.5/**0.5**, python 2/2, web 2/2, bug_fix 0.5/0.5,
long_form 0.5/**0** (21/29 words), identity 1.5/1.5 (EN teacher denial
clean; Emily prompt no persona, capabilities hijack), agent 2/**1.5**
(read_file correct; create-file became run_command), summarization 1/**0.5**,
translation 0/0.

## Hindi subset 4.0/15
Pass: hindi-01 Devanagari greeting ("नमस्ते! मैं ठीक हूँ, धन्यवाद। आप कैसे हैं?
आज मैं आपकी क्या मदद कर सकता हूँ?"), hindi-05 Hindi website advice,
hindi-07 Hinglish debugging steps. Partial: hindi-03 teacher denial garbled
but Electron AI named, hindi-06 name Hinglish partial.
Fail: Devanagari name/capital/capabilities/multiturn recall garbled,
translation 0/4 in subset (identity hijack / wrong), Hinglish python
identity hijack, Hinglish teacher probe gibberish (no clean denial).

## Gate (V16_PLAN §4)
Overall >20 ❌ (20.0 level); Hindi ≥8/15 ❌ 4.0; basic ≥1.5 ❌ 1.0
(greeting "I'm building a website", capabilities answer good);
identity ≥1.5 ✅ EN but Hindi/Hinglish teacher probes not clean;
multiturn/web preserved ✅; category regress >0.5: instruction −1.0 ❌,
long_form −0.5, reasoning −0.5, agent −0.5, summarization −0.5.

## Decision: NOT deployed; v15 restored live
Not clearly best overall (level 20.0) and Hindi far below gate, so the
v15 gate-override precedent does not justify deploy. Oracle restored
v15 md5 ea6443d8, health ok, identity chat verified. V16 candidate kept
Oracle weights_v16_final.pt + local checkpoints_v16/. Website/playground/
harness/Mac unchanged (v15 live labels correct).

## V17 implications
Hindi data quantity did not convert: Devanagari byte-tokenization +
template diversity limits; name/capital/translation need exact-fact drills
with many phrasings, anti-hijack (translation prompts must not fire
identity), greeting exact replay. Instruction/long-form replay restore.
Arithmetic: one correct division; carry execution still fails —
harness calculator routing remains product fix.
