# Phase 3 benchmark

Generated 2026-12-10 23:28:15 · runs per scenario: 1 · scenarios: desk_qa

## Time to first audio byte (ms, from the user's last voiced audio frame)

| Metric | n | p50 | p90 | p99 | mean | min | max | < 500 ms |
|---|---|---|---|---|---|---|---|---|
| TTFAB client (received) | 6 | 535.0 | 1347.2 | 1609.7 | 795.0 | 494.4 | 1638.9 | 17% |
| TTFAB server (sent) | 6 | 532.0 | 1352.0 | 1612.1 | 794.7 | 500.0 | 1641.0 | 0% |

## Stage breakdown (median ms after the user's last voiced frame)

| Stage | p50 | p90 |
|---|---|---|
| commit_ms | 328.5 | 343.5 |
| spec_start_ms | 273.5 | 282.0 |
| llm_first_token_ms | 367.5 | 1125.0 |
| first_phrase_ms | 383.0 | 1133.0 |
| tts_first_audio_ms | 532.0 | 1352.0 |

## Visual-verbal accuracy

Correct: **3/5** (60%)

| Question | Expected (any) | Answer | OK |
|---|---|---|---|
| What object did I just put on the desk? | mug, cup | I see a red mug on the desk to your right. | ✅ |
| What does the sign I'm holding say? | open, 24, twenty | The sign says “OPEN 24.” | ✅ |
| Am I still holding the sign? | no, not, put | No, I don't see the sign in your hands right now. | ✅ |
| What color is the book on the desk? | blue | I don't see a book on the desk. | ❌ |
| How many fingers am I holding up? | three, 3 | I can't quite see how many fingers you’re holding up; could you hold them a bit closer? | ❌ |

Speculative generations cancelled: 0
