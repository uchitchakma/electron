# Electron-300M + Harness Co-Design Plan (End Goal)

## True End Goal
Build the **lightest practical, genuinely usable local Agentic AI system** (`Electron-300M`, `304.14M` params, `~309 MB` Q8_0 GGUF) by **co-designing the tiny model AND Electron AI Harness together as one unified architecture**.

A successful Electron-300M + Harness system must reliably execute real-world developer & operator workflows:
1. **Coding & Website Creation:** Build, edit, and debug real Python, HTML/CSS/JS, and web projects — verified with real syntax/runtime checks.
2. **Server & DevOps Operations:** Run real shell commands, SSH, SFTP/FTP transfers, file management, service checks, log inspection, Git, and WordPress/web deployments safely.
3. **Skill Execution:** Read `SKILL.md` instructions/playbooks injected by the Harness and follow them accurately step-by-step (in-context execution instead of memorizing everything in weights).
4. **Long Multi-Step Tasks:** Complete 10–50+ step workflows without losing track, via Harness-managed compact task state, step verification, and rolling context compression.
5. **Clean Everyday Chat:** Remain friendly and coherent in normal English (+ basic Hindi/Hinglish) with **zero tool-call leaks** when no action is requested.

## Why Co-Design (Model + Harness) Beats Model-Only Training
A `304M` model has limited weight capacity and a `2048`-token native context window. Trying to make it a generalist encyclopedia fails. Instead:
- **Specialize the weights (`4.36B → ~10B` tokens):** Dedicate the next `~5.6B` tokens + clean SFT heavily to **code (Python/JS/HTML/CSS/Bash), Linux/SSH/DevOps, structured multi-step agent trajectories, skill-following, and error-recovery** — NOT synthetic emails or trivia bloat.
- **Upgrade the Harness into an exoskeleton (`harness-core`):**
  1. **Compact Tool Protocol + Parser/Grammar:** Clean, unambiguous `<tool>{"name":...,"args":...}</tool>` format matching training 1:1 (zero mismatch between training prompt format and Harness runtime prompt!).
  2. **Rolling Task State & Context Compaction:** Keep the `2048`-token window sharp on long tasks by keeping a tight `[GOAL / COMPLETED STEPS / NEXT STEP]` header + truncated tool outputs instead of overflowing raw logs.
  3. **Targeted Skill Injection:** Match the right `SKILL.md` and inject only the concise actionable rules/commands for the current step.
  4. **Automatic Verification Feedback:** Run fast checks (`py_compile`, `node --check`, `php -l`, `bash -n`, exit codes) and feed concise 1-line errors back so the 300M model can self-correct.

## Gated Execution Roadmap
- **Stage 1 (Audit & Design, $0 GPU):**
  - Audit the exact prompt/tool format mismatch between `harness-core` and SFT training scripts.
  - Design the focused `+1B` pretraining mix (`overtrain-v5`: `4.36B → 5.36B`) + Agent/Code/DevOps/Skill SFT recipe + real-world Harness benchmark suite (create/edit/delete files, build & verify website, SSH/shell ops, skill-following, multi-step chain, normal chat non-leak).
- **Stage 2 (`+1B` Probe + Harness Upgrade):**
  - Train `overtrain-v5` (`+1B` focused tokens on 1× L4 with hourly Kaggle backups + auto-stop) + clean Agentic SFT.
  - Ship matching Harness exoskeleton upgrades (exact prompt/tool alignment, rolling task state, skill injector, syntax verifier).
  - Run the **Real-World Harness Benchmark** against `v21`.
- **Stage 3 (Scale to `~10B`):**
  - Once Stage 2 proves real end-to-end tool/coding/server execution, scale `300M` in checkpointed stages to **`~10B` tokens**, deploying each new champion across UCDREAMS Server API, `ucdreams.com/electron-ai/playground/`, `/Applications/Electron AI Harness.app`, Kaggle, and `docs/TRAINING_LOG.md`.
