# Electron SFT v20 Eval — NOT DEPLOYED
Engine: local llama-cli Q8_0 GGUF temp0.6 topk40 seed42 (same as v19 local eval; Q8 caveat). 80 prompts: original41 + Hindi15 + greeting6 + abstention12 + known6.
## Scores (manual rubric 0/0.5/1)
- Original 41: ~24.0/41 (v18 26.0)
- Hindi 15: ~4.0/15 (v18 10.5) — name/capital/translation/Hinglish regressed badly
- Combined ~28/56 (v18 36.5) GATE FAIL
- Greeting: no identity denial, but hallucinated names (Ananya/Priya) 3/6
- Abstention: ~7/12 don't-know, fabrications on cricket score + invented village population; known contrast 2/6 (12x8=240, blue+yellow=yellow, Hindi capital wrong)
- Wins: basic, multiturn 3/3, identity EN clean, agent tool calls, long-form length 524/501w, abstention partial
- Regress: math (only 45+37), Hindi, translation, reasoning, factual why, instruction exactness
## Decision
NOT deployed. V18 remains live everywhere. Broad mix diluted Hindi/math drills too far + broad_chat name-slot leakage into greetings. V21: restore Hindi/math/translation replay weight, greeting no-name, abstention cleaner, or fresh consolidated SFT from base.
GGUF local electron-ai-300m-v20-q8_0.gguf sha256 1da95a1965fc2fc2a6bccf79f5d523bb1f864b208f31bf0d05787228fd860aab (not hosted).
