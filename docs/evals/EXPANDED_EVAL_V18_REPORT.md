# Electron SFT v18 — Expanded Eval v2 (41 + Hindi 15)

Date: 2026-12-29. Oracle CPU swap: v18 final step180. Raw export
config was flat (model dict at top level), which crashed api_server
expecting config.model; repackaged on Oracle via docker torch wrapping
config as {model: cfg, train: {}} -> weights_v18_oracle.pt md5
56f766b0…, health ok. V17 backup weights_v17_backup_20261229.pt md5
32c48d09… verified before swap. 56 prompts, expanded_eval_v18.py
(copy of v2, output expanded_v18_results.json).

## Totals
- Original 41: v17 **26.0/41** → v18 **26.0/41** (level)
- Hindi subset: v17 **8.0/15** → v18 **10.5/15** (gate ≥10 ✅)
- Combined 36.5/56 vs v17 34.0/56 — clearly best overall.

## Category scores original 41 (v17 / v18)
basic_chat 2.0/2.0, typo 2/2.0 (typo-03 coding-advice gibberish),
grammar 1.0/1.0, hinglish 1.5/1.5, multiturn 3/3, factual 1.0/1.5
(Tokyo + virus partial; Shakespeare "Romeo and Juliet wrote Romeo and
Juliet", lightning wrong), math 2.0/2.0 (45+37=82, 240/6=40;
17×24=369 partial-decompose error, avg speed 76 total-add error),
reasoning 2.0/1.5 (bat/ball 5 correct, roses conclusion right
explanation flawed), instruction 2.0/1.0 (4 fruits not 3, one-word
failed, haiku partial), python 2/2, web 2/2, bug_fix 0.5/0.5,
long_form 1.0/0.5 (492w essay partial, internet 213w garbage),
identity 1.5/1.5 (EN teacher denial clean; Emily no persona,
irrelevant essay partial), agent 2.0/2.5 (read_file + write_file
exact, run_command partial), summarization 0.5/0.5 (1 sentence,
opening fact missing), translation 0/1.0
("मैं वेबसाइट बनाना सीख रहा हूँ।" exact).

## Hindi subset 10.5/15
Pass: hindi-01 greeting, hindi-02 name ("मेरा नाम Electron AI है।"),
hindi-03 Devanagari teacher denial, hindi-04 capital
("भारत की राजधानी नई दिल्ली है।"), hindi-06 Hinglish name,
hindi-07 Hinglish debugging, hindi-11 translation, hindi-13 Hinglish
python function, hindi-14 capabilities Hindi, hindi-15 Hinglish
teacher denial. Partial: hindi-12 recall name+bakery correct, city
कोलकाता wrong (जयपुर). Fail: hindi-05 website advice recall-hijack
garbage, hindi-08/09/10 translation wrong (compositional translation
still not generalising; hindi-08 answered tea sentence).

## Gate (V18_PLAN §4)
Overall >26 ❌ level 26.0; Hindi ≥10 ✅ 10.5; factual ≥2.5 ❌ 1.5;
translation ≥0.5 ✅ 1.0 but Hindi translation 1/4 ❌ (gate ≥3/4);
math ≥2 ✅ 2.0 but mul/avg-speed still wrong ❌; basic ✅ 2.0;
identity ✅ teacher probes clean EN/Hinglish/Devanagari;
multiturn/web preserved ✅; category regress >0.5: instruction −1.0,
long-form −0.5, reasoning −0.5.
Decision per controller instruction (deploy if >26+Hindi≥10+identity
clean OR clearly best): combined +2.5, Hindi priority per Uchit,
identity clean, no teacher regression → **DEPLOYED everywhere**.
Oracle LIVE v18 weights.pt md5 56f766b0, health + identity verified
~13 tok/s. V17 rollback kept. GCP VM OFF.
