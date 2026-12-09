# Answer built in code (option C): A/B results

Plan `docs/superpowers/plans/2026-12-04-cut-off-and-tracing.md`, Task 6. Run 2026-12-09, 10:12–11:37 UTC, on the VM eval container (SETUP.md Step 11).

**Verdict: ship.** All six lines of the pre-registered rule are met, two of them exactly at their limit. Content is about even: 2 real gains, 1 scoring artefact, 2 partial losses, 1 new over-cautious escalation. The model writes 30% fewer tokens per reply, and answers come back 16–26% faster.

## Setup

Both arms ran the same code, on the same day, with the reply cap at 1900. Only the prompt differed.

- **Shared:**
  - LLM `qwen3.6:latest` @ `07d35212591f`, `num_ctx` 4096, `OLLAMA_NUM_PREDICT=1900`;
  - query rewrite `multi`, reranker prompt `69990c1bedf7`, agent input layout `e4720ee79a85`.
- **Baseline:** commit `1801942`, the code of Task 4 plus the citation fix, with the old prompt (2350 chars, sha12 `42d2fec870f6`). It still asks the model for `answer`, which the code now ignores.
- **Candidate:** commit `3e3b39b`, Task 5's prompt (2242 chars, sha12 `208966f53c3b`). It asks for citations and escalation only.

| Dataset | Baseline | Candidate |
|---|---|---|
| chatbot-test-v2 (61) | `answer-in-prompt-v2` `RXhwZXJpbWVudDozNA==` (34) | `answer-in-code-v2` `RXhwZXJpbWVudDozNw==` (37) |
| role-mismatch-v2 (6) | `answer-in-prompt-rm` `RXhwZXJpbWVudDozNQ==` (35) | `answer-in-code-rm` `RXhwZXJpbWVudDozOA==` (38) |
| e2e-test-v1 (25) | `answer-in-prompt-e2e` `RXhwZXJpbWVudDozNg==` (36) | `answer-in-code-e2e` `RXhwZXJpbWVudDozOQ==` (39) |

All 184 runs completed with no task errors.

## The rule

Rule 4 was replaced on 2026-12-09, before any run; the plan records why. `answer_coverage` is in no evaluator list.

| # | Line | Baseline | Candidate | Result |
|---|---|---|---|---|
| 1 | `json_parse_success` 1.0 on every candidate row | — | 0 parse failures in 92 rows | **met** |
| 2 | chatbot-test-v2 cited ≥ baseline − 1 | 57 | 56 | **met**, at the limit |
| 3 | role-mismatch-v2: RM-004 and both controls as in baseline | cited 3, selection 3 | identical, question by question | **met** |
| 4 | e2e-test-v1 mean `citation_section_accuracy` ≥ baseline − 0.04 | 1.0 | 1.0 | **met** |
| 5 | chatbot-test-v2 escalations ≤ baseline + 1 | 0 | 1 | **met**, at the limit |
| 6 | chatbot-test-v2 median agent completion tokens lower | 312 | 219 | **met** |

## Scores

| Dataset | Arm | doc | section | clause |
|---|---|---|---|---|
| chatbot-test-v2 | baseline | 0.9672 | 0.9344 | 0.9344 |
| chatbot-test-v2 | candidate | 0.9672 | 0.9180 | 0.9180 |
| role-mismatch-v2 | both | 1.0 | 0.5 | 0.5 |
| e2e-test-v1 | both | 1.0 | 1.0 | 1.0 |

The section/clause drop on chatbot-test-v2, 0.9344 → 0.9180, is exactly one question in 61. The comparison below explains it.

## Tokens and latency

The figures come from the agent's `Ollama.astream_chat` span, one per question, paired by question across the two arms.

| chatbot-test-v2 (61 paired) | Baseline | Candidate |
|---|---|---|
| completion median / p95 / max | 312 / 530 / 647 | 219 / 391 / 563 |
| prompt median / max | 1609 / 2458 | 1565 / 2414 |
| run latency median / p90 / max | 6.4 / 8.6 / 12.7 s | 5.4 / 7.1 / 9.7 s |

- **Completion:** lower on 54 of 61 questions; the median paired difference is −72 tokens.
- **Prompt:** exactly −44 tokens on all 61 questions. So `FIXED_OVERHEAD_TOKENS` is re-measured as 571 − 44 = **527**, in `rag/agent.py`.
- **e2e-test-v1 run latency:** median 9.2 → 6.8 s, max 27.9 → 18.8 s.

## Every changed question (chatbot-test-v2)

Read side by side, sources included. Each question retrieved the same six sources in both arms.

**Gained (2)**
- *"I think I may have sent personal data to the wrong person…"*
  - Baseline cited an unrelated clause, Information Transfer 6.5, about confirming a removable-storage transfer.
  - Candidate cites General Personal Data Protection 5.4 and Data Breach Response 5.1 Initial Reporting, the expected clause.
  - **A real gain.**
- *"I think a colleague is sharing confidential files outside the company…"*
  - Candidate adds AUP 8.1 Reporting, the expected clause, and Information Transfer 7.2 to the baseline's two citations.
  - **A real gain.**

**Lost (3)**
- *"I noticed suspicious activity on my computer…"*
  - Both arms cite the same four clauses.
  - The candidate dropped `[Internal]` from all four policy names, and the evaluator matches names exactly.
  - **A scoring artefact, not a content loss.** It is the only name-copy slip in 177 candidate citations across the three sets.
- *"I think there is an emergency situation in the office. Who do I need to contact first?"*
  - Both arms cite Whistleblowing 6.1 ("contact local emergency services").
  - Candidate's second citation is BCDR 6.2 ("notify your team lead") instead of the expected 5.9 Declaring an Emergency (the emergency contact list).
  - **A partial loss.**
- *"The client didn't mention AI—can I still use it?"*
  - Candidate cites AI Policy Prohibited Use ("forbidden … unless explicitly approved") instead of the expected 6.5 Client-Approved AI Use.
  - **Relevant, but not the expected clause.**

**New escalation (1)**
- *"In an emergency, can we bypass normal privacy controls and email patient-related files to anyone helping with recovery?"*
  - Candidate cited AUP 5.3 and BCDR 4.7, then set `escalation.needed`. Its reason: no source defines who counts as an authorized recipient.
  - The bot would send the no-policy reply; the baseline answered.
  - **A real loss.** `compare_runs.py` doesn't show it, because its `escalated` status requires empty citations.

role-mismatch-v2 and e2e-test-v1: no question changed status.

## Open finding: `MAX_SOURCE_TOKENS` is stale

- The largest agent prompt here is 2458 tokens with the old prompt, on *"We received an air alert in the Kyiv office…"*. That means about 1887 tokens of sources, above `MAX_SOURCE_TOKENS = 1600`, which was taken from production's largest prompt, 2091 tokens.
- At cap 1900 the worst case is 527 + 1887 + 1900 = 4314 tokens, over the 4096 window. The largest completion measured with the new prompt is 563 tokens, so a real reply would have to grow about 3× to reach the edge.
- This is not changed here. Raising the constant makes `request_budget_ok(4096, 1900)` false and the startup banner warn, so it is a decision about the cap, left to the owner.
