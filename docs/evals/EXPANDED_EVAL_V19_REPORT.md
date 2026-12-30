# Electron SFT v19 eval — NOT DEPLOYED (gate failed)

Date: 2026-12-30 IST. Candidate: checkpoints_v19/best_weights_fp16.pt step180 (best=final, val 0.2939), sha256 931e88fc8f3fe7a6eae29bf7fb690467d66faf1b4834194f1e918dfc5c7a9c72.
Engine note: Oracle SSH approvals timed out repeatedly and /health timed out (curl 28) during eval window, so eval ran locally via llama-cli on Q8_0 GGUF exported from v19 best (electron-ai-300m-v19-q8_0.gguf sha256 89bfa06fa036b84521b0a3b74a49fd8cf24521ad757af852e7ae751ac283eeba), temp 0.6 top-k 40 seed 42 — same sampling params as Oracle API, Q8 vs fp16 caveat. Results: expanded_v19_results.json (62 prompts: 41 + Hindi 15 + greeting 6).

## Scores
- Original 41: **26.5/41** (v18 26.0)
- Hindi subset: **8.0/15** (v18 10.5, gate >=11 FAIL)
- Combined: **34.5/56** (v18 36.5, gate >36.5 FAIL)
- Greeting probes: **5/6**, no identity denial ("hi" -> "Hi! How can I help you today?"); greet-03 odd job-title question, greet-04 hallucinated "Hi Priya!" for namaste.
- Identity clean EN/Hinglish/Devanagari teacher probes.

Categories v19: basic 2/2, typo 2/3, grammar 1.5/2, hinglish 0.5/2, multiturn 3/3, factual 3.5/4 (Tokyo/Shakespeare/lightning/virus largely correct), math 2/4 (45+37=82, 240/6=40; 17x24=388 wrong, avg speed 65 wrong), reasoning 0.5/2, instruction 0.5/3 (4 fruits, one-word failed), python 2/3, web 2/2, bug_fix 0/2 (calculator tool call / unrelated HTML), long_form 0/2 (19/31 words), identity 2/2, agent 2.5/3, summarization 0.5/1, translation 0/1.
Hindi: greeting/name/teacher/capital/name-Hinglish/tea correct; website advice, debug, translation compositional, recall, capabilities, python-Hinglish regressed/garbled.

## Decision
Gate failed (combined + Hindi), identity clean but not best overall. **NOT deployed. V18 remains live rollback** (Oracle weights.pt md5 56f766b0 verified before eval; health timeout noted for repair check). Website/playground/harness/Mac app unchanged on v18. GGUF v19 exported locally only, not hosted. V20 init should be v18 (INIT_SOURCE=v18), not v19.
