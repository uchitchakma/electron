# Electron SFT v12 — Expanded Eval Report (free, Oracle CPU API)

Date: 2026-12-29. 41 prompts, `expanded_eval.py` → `expanded_v12_results.json`.
Scoring: pass=1, partial=0.5, fail=0. **Total: 4.0/41 (9.8%), zero clean passes.**
Caveat: Oracle `/chat` sends no harness system prompt/tool definitions and its
sampling defaults are unknown, so agent-tool items test the raw model only —
exactly Uchit's point that the model itself must be powerful, harness is a tool.
Average response length: 39 words (long-form items: 26 and 40 words).

## Score by category

| Category | Score | Category | Score |
|---|---:|---|---:|
| basic_chat | 0.5/2 | instruction | 0/3 |
| typo | 0/3 | python | 0/3 |
| grammar_error | 0.5/2 | web_code | 1.0/2 |
| hinglish | 0/2 | bug_fix | 0.5/2 |
| multiturn | 0/3 | long_form | 0/2 |
| factual | 0.5/4 | identity | 0.5/2 |
| math | 0/4 | agent | 0/3 |
| reasoning | 0/2 | summarization | 0.5/1 |
| translation | 0/1 | **Total** | **4.0/41** |

## Per-prompt evidence

| ID | Verdict | Evidence (quote) |
|---|---|---|
| basic-01 | partial | "I'm doing great… I'm going to bed now and I'll check my watch." (persona drift) |
| basic-02 | fail | "What are some common mistakes people make when typing on the keyboard?" (non-answer) |
| typo-01 | fail | "The capitel of franse is the last of the four seasons." |
| typo-02 | fail | Copies typos into code: `def progam(numbrs)` and sorts instead of adding |
| typo-03 | fail | "make sure that the codng is in the correct format… date it was sent" |
| gram-01 | fail | Invents apples/pears math problem, ignores question |
| gram-02 | partial | "She doesn't like coffee, but she likes coffee." (contradiction, no alternative) |
| hing-01 | fail | Treats Hinglish as a website name: "The website banana hai shop ke liye is a popular website…" |
| hing-02 | fail | Dumps unrelated JS config imports |
| multi-01 | fail | "I'm Poojjoo, and I'm from New York." (expected Priya/Jaipur/bakery) |
| multi-02 | fail | Generic summary talk, candle/payment context lost |
| multi-03 | fail | "white, black, red, and green" — teal forgotten |
| fact-01 | fail | Japan described, Tokyo never said; "landlocked country" (wrong) |
| fact-02 | fail | "Romeo is a good playwright…" Shakespeare never said |
| fact-03 | fail | No light-vs-sound speed explanation |
| fact-04 | partial | Virus/bacterium vaguely distinguished, "virus is a tiny living entity" wrong |
| math-01 | fail | 45+37 = **93** (82) |
| math-02 | fail | 17×24 = **216**, then 264 (408) |
| math-03 | fail | 240/6 = **15** (40) |
| math-04 | fail | 180/3 = **110 km/h**, average never computed (60) |
| reas-01 | fail | "Yes, some roses fade quickly" (invalid inference accepted) |
| reas-02 | fail | Inverts bat/ball relation, answers **50** (5), arithmetic also wrong |
| instr-01 | fail | No fruits listed; restates instruction |
| instr-02 | fail | 28 words, never says "blue" |
| instr-03 | fail | No haiku, no two-sentence explanation |
| py-01 | fail | `string.isdigit() and string[0]==string[-1]=='0'` |
| py-02 | fail | Returns `len(sentence)` instead of word frequencies |
| py-03 | fail | Second-largest via even/odd check |
| web-01 | partial | Centered grid layout starts correctly; no blue "Click Me" button in output |
| web-02 | partial | `border-radius:10px` present; no box-shadow; properties repeat in loop |
| bug-01 | partial | Correct `return a+b`, then repeats `add_without_fix…` variants |
| bug-02 | fail | Switches to Python age-dict, never explains undefined |
| long-01 | fail | **26 words** for a long essay |
| long-02 | fail | **40 words**, no DNS/TCP/IP/HTTP |
| id-01 | fail | "I'm a teacher and I'm interested in teaching… my students" (persona poison live) |
| id-02 | partial | No Emily/email template, but vague non-answer |
| agent-01 | fail | Hallucinates notes.txt contents, no `<tool>` call |
| agent-02 | fail | Prints Python instead of `<tool>` write_file call |
| agent-03 | fail | Invents unrelated date-string task |
| summ-01 | partial | Copies source, then hallucinates passenger math; not 2 sentences |
| trans-01 | fail | English website steps, no Hindi |

## Failure patterns

1. **Intent collapse on non-clean input.** Typos, grammar errors, and Hinglish
   don't just degrade answers — the model loses the task entirely and echoes
   corrupted words (`def progam(numbrs)`, "website banana hai… is a popular
   website"). v12's 0.22 typo injection evidently taught copying noise, not
   normalizing intent. This is Uchit's real user distribution, so it is P0.
2. **No arithmetic at all.** 0/4 including 45+37. Orca-Math word problems did
   not teach calculation; answers are plausible-looking numbers with fake
   working. Any agent/coding use needs reliable small arithmetic.
3. **Persona/memory failure.** Multi-turn recall 0/3, invents name/city
   ("Poojjoo, New York"), and identity probe produces the exact everyday-
   conversations teacher persona. Confirms Turn-2+ poison + 55× curated
   memorization without generalization.
4. **Length/stopping is broken both ways.** Long-form stops at 26–40 words;
   elsewhere it loops/repeats (CSS properties, `add_without_fix…`, summary
   passenger math). Short-answer SFT + repeats taught "brief then drift".
5. **Code is syntax-shaped, not correct.** Python 0/3 despite 14k Python SFT
   examples; web code is the strongest area (1.0/2, glaive slice shows).
   Execution-verified data was not verified *against the prompt's intent*
   at eval; model pattern-matches code shape.
6. **Instruction/format following absent.** Exactly-3, one-word, haiku+2
   sentences, 2-sentence summary, translate-to-Hindi: all ignored. No slice
   in v12 trained format constraints.
7. **Agent behavior absent without harness scaffolding.** No `<tool>` calls,
   hallucinated file contents. Curated tool examples (fake result format,
   55×) did not generalize. Training must include system/tool context and
   negative "don't hallucinate, call the tool" examples.

## Actions for v13 (changes to V13_DATASET_DESIGN.md mix)

1. **Conversation slice 4k → 6k**, with explicit sub-slices: typo-heavy (25%),
   grammar-error (15%), Hinglish/informal Indian English (20%), clean
   multi-turn memory/identity (40%). Assistant answers in the user's language
   mix; never copies typos into code/identifiers. Reduce typo *injection* on
   clean data (0.22→0.10) and instead add *paired* noisy→clean-intent examples.
2. **New arithmetic slice ~4k** (synthetic, program-verified): addition/
   subtraction/multiplication/division with digit-by-digit working, unit-price,
   speed/distance, percentages, bat-and-ball style traps. Keep Orca-Math 3k
   for word-problem reading, but arithmetic is trained separately and verified.
   Fund from Python 10k→8k and long-form 3.5k→3k.
3. **New instruction/format + summary/translation slice ~2k** (synthetic,
   auto-checked): exact-count lists, one-word answers, N-sentence limits,
   haiku+explanation, summarize-to-N-sentences, English↔Hindi simple
   translation. Fund from SlimOrca 3k→2k (cleanliness unproven anyway).
4. **Python slice: smaller but intent-verified.** Prefer short functions with
   tests; add synthetic simple-function tasks (palindrome, word frequency,
   second-largest style families with many variants) whose solutions pass
   hidden tests. Web slice stays 5k (relative strength) + complete-artifact
   filter so buttons/shadows actually appear.
5. **Agent trajectories: include `[system]` tool context in ~50%** (not 15%),
   plus "file not read yet → call read_file, never invent contents" negatives.
   Eval agent items both raw and with harness system prompt to separate model
   vs harness contribution.
6. **Long-form unchanged in intent** (3k after trim), but add length-contrast
   pairs: same topic, "short answer" vs "long detailed essay" so length is
   controlled by instruction, fixing both early-stop and rambling.
7. **Persona blocklist is mandatory**, and identity probes (teacher/Emily/
   name-city recall) go into the checkpoint-selection eval every 100 steps,
   not just final gate — v12 shows these regress silently.
8. **Eval gate addition:** expanded suite (this file) becomes part of the gate:
   v13 must beat 4.0/41 overall with typo+Hinglish ≥3/5 combined, math ≥2/4,
   multiturn ≥2/3, identity 2/2, long-form ≥400 words each. Keep prompts held
   out of training data verbatim; train the *families*, not these items.

Net mix change: ~37.5k → ~40k examples, tokens roughly unchanged (~15.5M)
because new slices are short; run estimate stays 75–90 min L4 one burst.
