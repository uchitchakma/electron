# Electron SFT v21 Eval — GATE PASS, DEPLOY
Engine: local llama-completion (build-generic) Q8_0 GGUF temp0.6 topk40 seed42, 80 prompts. GGUF sha256 ac63c37a137d50f652ce806fb0d7583d05b2e6d54c2d48bf879ef89a674dcc25.
Note first eval attempt used build/bin/llama-cli which illegal-instructions on VM CPU (all "Loading model"); rerun with build-generic llama-completion -no-cnv.
## Scores (manual rubric 0/0.5/1)
- Original 41: **~32.0/41** (v18 26.0)
- Hindi 15: **~14.0/15** (v18 10.5)
- Combined **~46/56** (v18 36.5) GATE PASS
- Abstention 10/12 (Hinglish address + Hindi weather fail), known contrast 5/6 (blue+yellow wrong), greeting 5/6 (hey Electron gibberish)
- Wins: basic/typo capital+add/Hinglish/multiturn/factual 4/4/math 45+37+avg-speed/reasoning/instruction list/python palindrome+wordcount/web/agent 3/3/summary/translation/Hindi name/capital/teacher/website/translation 4/4/capabilities
- Weak: typo coding-advice nonsense, grammar-01, math 17x24=414, 240/6=60, one-word instruction, haiku, py second-largest, bug_fix, long-01 39w, identity Emily garbled "notEMiMi", Hindi greeting invented Arjun, Hindi recall city/work wrong
## Training
Fresh from overtrain-v4 best step15000, 750 steps. Val: 75 .7189, 150 .4285, 225 .3891, 300 .3770, 375 .3745, 450 .3738, 525 .3736 best, 600 .3750, 675 .3742, 750 .3748.
Checkpoints checkpoints_v21/: step450 ce663f1c..., step600 40f5a54d..., best525 2cb37aaa..., final750 a6d69e5f...
Decision: deploy final750 everywhere, rollback v18.
