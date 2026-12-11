# Phase 3 benchmark

Generated 2026-12-11 11:31:12 · runs per scenario: 3 · scenarios: desk_qa, single_question, three_turns, mid_sentence_pause

## Time to first audio byte (ms, from the user's last voiced audio frame)

| Metric | n | p50 | p90 | p99 | mean | min | max | < 500 ms |
|---|---|---|---|---|---|---|---|---|
| TTFAB client (received) | 33 | 531.9 | 704.9 | 926.0 | 562.2 | 459.0 | 980.8 | 36% |
| TTFAB server (sent) | 33 | 531.0 | 696.8 | 929.6 | 558.7 | 453.0 | 985.0 | 33% |
| First *audible* sample (client) | 33 | 562.1 | 735.4 | 956.2 | 595.9 | 489.6 | 1010.8 | 12% |

## Stage breakdown (median ms after the user's last voiced frame)

| Stage | p50 | p90 |
|---|---|---|
| commit_ms | 313.0 | 329.0 |
| spec_start_ms | 234.0 | 250.0 |
| llm_first_token_ms | 344.0 | 531.0 |
| first_phrase_ms | 359.0 | 543.0 |
| tts_first_audio_ms | 531.0 | 696.8 |

## Visual-verbal accuracy

Correct: **14/15** (93%)

| Question | Expected (any) | Answer | OK |
|---|---|---|---|
| What object did I just put on the desk? | mug, cup | You just put a red mug on the desk. | ✅ |
| What does the sign I'm holding say? | open, 24, twenty | It says "OPEN 24". | ✅ |
| Am I still holding the sign? | no, not, put, don't, no longer, empty | No, you are not holding the sign now. | ✅ |
| What color is the book on the desk? | blue | There is a blue book with a white top edge on the desk. | ✅ |
| How many fingers am I holding up? | three, 3 | You are holding up four fingers. | ❌ |
| What object did I just put on the desk? | mug, cup | You just placed a red mug on the table to your right. | ✅ |
| What does the sign I'm holding say? | open, 24, twenty | The sign says "OPEN 24". | ✅ |
| Am I still holding the sign? | no, not, put, don't, no longer, empty | No, you are not holding the sign now. | ✅ |
| What color is the book on the desk? | blue | The book on the desk is blue and white. | ✅ |
| How many fingers am I holding up? | three, 3 | You are holding up three fingers. | ✅ |
| What object did I just put on the desk? | mug, cup | You just placed a red mug on the desk. | ✅ |
| What does the sign I'm holding say? | open, 24, twenty | It says "OPEN 24". | ✅ |
| Am I still holding the sign? | no, not, put, don't, no longer, empty | No, you are not holding the sign now. | ✅ |
| What color is the book on the desk? | blue | The book on the desk is blue and white. | ✅ |
| How many fingers am I holding up? | three, 3 | You are holding up three fingers. | ✅ |

Speculative generations cancelled: 9
