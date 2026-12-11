# Phase 3 benchmark

Generated 2026-12-10 23:21:33 · runs per scenario: 1 · scenarios: desk_qa

## Time to first audio byte (ms, from the user's last voiced audio frame)

| Metric | n | p50 | p90 | p99 | mean | min | max | < 500 ms |
|---|---|---|---|---|---|---|---|---|
| TTFAB client (received) | 5 | 728.9 | 1082.5 | 1248.0 | 840.1 | 690.5 | 1266.4 | 0% |
| TTFAB server (sent) | 5 | 734.0 | 1084.8 | 1247.9 | 840.6 | 687.0 | 1266.0 | 0% |

## Stage breakdown (median ms after the user's last voiced frame)

| Stage | p50 | p90 |
|---|---|---|
| commit_ms | 328.0 | 337.6 |
| spec_start_ms | 453.0 | 559.6 |
| llm_first_token_ms | 547.0 | 925.0 |
| first_phrase_ms | 563.0 | 934.6 |
| tts_first_audio_ms | 719.0 | 1084.8 |

## Visual-verbal accuracy

Correct: **1/5** (20%)

| Question | Expected (any) | Answer | OK |
|---|---|---|---|
| What object did I just put on the desk? | mug, cup | You just placed a red mug on the desk to your right. | ✅ |
| What does the sign I'm holding say? | open, 24, twenty | I cannot quite see it, could you hold it closer? | ❌ |
| Am I still holding the sign? | no, not, put |  | ❌ |
| What color is the book on the desk? | blue | I don't see a book on the desk, just a red mug. | ❌ |
| How many fingers am I holding up? | three, 3 | I cannot quite see your hand clearly, could you hold it closer to the camera? | ❌ |

Speculative generations cancelled: 0
