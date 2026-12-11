# Phase 3 benchmark

Generated 2026-12-11 11:35:21 · runs per scenario: 2 · scenarios: single_question, three_turns, mid_sentence_pause

## Time to first audio byte (ms, from the user's last voiced audio frame)

| Metric | n | p50 | p90 | p99 | mean | min | max | < 500 ms |
|---|---|---|---|---|---|---|---|---|
| TTFAB client (received) | 10 | 513.4 | 807.5 | 826.4 | 565.8 | 404.6 | 828.5 | 50% |
| TTFAB server (sent) | 10 | 507.5 | 800.1 | 825.2 | 560.8 | 390.0 | 828.0 | 50% |
| First *audible* sample (client) | 10 | 550.3 | 838.5 | 859.0 | 599.9 | 438.6 | 861.3 | 40% |

## Stage breakdown (median ms after the user's last voiced frame)

| Stage | p50 | p90 |
|---|---|---|
| commit_ms | 313.0 | 328.0 |
| spec_start_ms | 179.0 | 220.6 |
| llm_first_token_ms | 312.5 | 575.4 |
| first_phrase_ms | 320.5 | 588.9 |
| tts_first_audio_ms | 507.5 | 800.1 |

## Visual-verbal accuracy

Correct: **0/0** (n/a)

| Question | Expected (any) | Answer | OK |
|---|---|---|---|

Speculative generations cancelled: 6
