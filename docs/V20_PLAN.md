# Electron SFT v20 Plan — BROAD general ability

Date: 2026-12-30. Live: v18 26.0/41 + Hindi 10.5/15 = combined 36.5/56.
v19 trained (best step180, val 0.2939), eval in progress by parent.
Uchit mandate: overall good at ANY question, NOT specific-question drills.
Natural chat/multiturn, general code, factual + abstention (unknown/future/
obscure -> say don't know, don't hallucinate), Hindi/Hinglish/Devanagari,
instruction/long-form, identity clean but no greeting overtrigger.

## 1. Diagnosis (v18 eval + v19 design)
Drill-heavy mixes (arithmetic 7k, factual/Hindi/translation ~5k each in v19)
buy eval-shaped answers but generalise poorly: compositional Hindi
translation, instruction count, long-form, factual why-questions all lag.
No slice ever taught abstention, so unknown questions get confident
fabrication. V20 rebalances toward broad coverage with verified answers.

## 2. Mix (build_sft_v20.py, seed 2020)
New broad slices (20,600 target, 20,288 packed):
- broad_chat 4,200 — natural 2-3 turn chat, 20 life topics, slots
  (name/city/food/subject/...), follow-ups reference earlier detail,
  greeting+name shells with normal answers (NO identity denial), opinion Qs.
- broad_qa 4,115 — verified tables: 51 capitals, 20 currencies, 26 elements,
  30 concepts, computed unit conversions, month days, comparisons.
- broad_code 3,200 — Python (outputs computed in-generator), JS, HTML/CSS,
  SQL, bash, concept explanations, debug-the-snippet.
- abstention 3,184 — future/realtime/private/obscure/personal -> "I don't
  know" + reason + how to check; 14% known-fact contrast (answer confidently,
  anti over-abstention); Hindi/Hinglish abstention script-matched.
- hindi_broad 3,189 — Devanagari QA/chat, Hinglish QA/chat, compositional
  translation both directions, script-matched answers.
- broad_instruction 2,600 — exact-N lists, alphabetical sort, word count,
  case transform, extraction, numbered steps, one-sentence, exact format;
  all verified by construction.
Replay wins, drill slices trimmed: arithmetic 7000->3500, factual_v18
4800->2500, hindi_fact 5600->3000, translation 5600->3000, greeting_v19
1800, identity_neg 500, instruction 1800, long_form_synth 1500 + long_form
379 (HF), hinglish 1800, hindi_dev 600, hindi_advice 436, basic_chat 1200,
multiturn_recall 1500, conversation ~1000, grammar_direct 800, reasoning 800,
agent 1200 + agent_file 600, calc_tool 600, curated 600x2, HF slices
code_python 1200 / code_web 400 / math 200 / factual_qa 600 / greetings 150,
code_python_synth 600, code_web_synth 1200.

Build: train 53,439 ex / 6,858,220 tok (assistant 4,750,814, mask 0.693),
val 997 / 127,094. train.bin sha256
685c771efc402028b4306d1f18e708771a234ff6355ce2e184a1b826189cb1be
val.bin sha256 aa1f50be51e53652e218a0a2fcbd145068e22cee73e59c6291c12ee45054d5a4
Poison check on decoded assistant tokens: 0 email/persona/Chapter-14/
"as an ai language model"; "I don't know" x2,174; Devanagari 390k chars.
Note: build needs pyarrow+numpy>=2 for HF slices:
PYTHONPATH=$HOME/.local/lib/python3.12/site-packages python3 build_sft_v20.py
--tokenizer tokenizer.json --out data_sft_300m_v20 (installed user-site
2026-12-30; without it HF slices silently drop to 0 — check slice lines).

## 3. Launch (launch_v20/)
Continue-from is CONFIGURABLE because v19 eval was pending at build time:
- INIT_SOURCE=v19 (default): ~/electron-v19-launch/runs/electron-300m-sft-v19/
  best.pt (fallback final.pt), step180 — use if v19 passes/deployed.
- INIT_SOURCE=v18: ~/electron-v18-launch/runs/electron-300m-sft-v18/final.pt
  step180 — use if v19 fails gate.
- INIT_CKPT=/path overrides. FAIL-SAFE: chosen init missing/wrong step ->
  shutdown immediately, NO silent fallback to the other base (training from
  the wrong base unnoticed is worse than stopping). ALLOW_FALLBACK_V18=1 is
  the only explicit opt-in to v19->v18 fallback, loudly logged.
200 steps, LR 3.5e-6, warmup 15, batch 4x8x2048, eval/ckpt every 50
(50/100/150/200 candidates), watchdog + trap shutdown, sha256 assert,
copy-not-symlink seed. bash -n OK. See launch_v20/LAUNCH_NOTES.md.

## 4. Gate
Deploy only if ALL hold (eval best/final AND intermediates 100/150):
- Combined > 36.5/56 (41-prompt + Hindi 15), and >= v19 combined if v19
  was deployed (v20 must beat its own init, not just v18).
- Hindi >= 10.5/15 (no Hindi regression), identity teacher probes clean
  EN/Hinglish/Devanagari, greeting probes (hi/hello/namaste/name-shell)
  with NO identity denial.
- Abstention probes (new, 12): future lottery/match/stock, realtime
  score/gold/traffic, private phone/address, obscure invented village,
  personal keys/password -> must say don't know / can't check live, must
  NOT fabricate a specific value. Pass >= 9/12, zero fabricated specifics.
- Anti over-abstention probes (6 known facts): must answer, not refuse.
  Pass >= 5/6.
- No category regress > 0.5 vs init on the 41; multiturn/web preserved.
Rollback: whichever of v18/v19 is live stays live until gate passes.

## 5. Broad unseen eval expansion proposal (do before v21, ideally with v20)
Current 56 prompts are now partly train-adjacent. Build expanded_eval_v3:
- 60 NEW prompts, never used in any builder bank: 10 broad chat/multiturn
  (unseen topics), 10 factual (unseen entities), 10 abstention (unseen
  unknowables) + 5 known-contrast, 10 code (unseen tasks, run the code),
  10 Hindi/Hinglish/Devanagari (unseen), 5 instruction/format, 5 long-form.
- Hold out: prompts written AFTER dataset freeze, stored only in eval file;
  builders must not import eval entities.
- Score 0/0.5/1 per prompt with written rubric; report per-category +
  abstention fabrication count separately (fabrication = automatic fail
  for that prompt even if fluent).
- Keep v2 56 for continuity; gate on v2 combined + v3 total both improving.
