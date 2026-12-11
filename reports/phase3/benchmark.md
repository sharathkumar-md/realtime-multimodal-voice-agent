# Phase 3 benchmark

Generated 2026-12-10 23:47:47 · runs per scenario: 3 · scenarios: desk_qa, single_question, three_turns, mid_sentence_pause

## Time to first audio byte (ms, from the user's last voiced audio frame)

| Metric | n | p50 | p90 | p99 | mean | min | max | < 500 ms |
|---|---|---|---|---|---|---|---|---|
| TTFAB client (received) | 33 | 815.9 | 1121.8 | 1232.5 | 827.8 | 566.9 | 1244.1 | 0% |
| TTFAB server (sent) | 33 | 813.0 | 1124.6 | 1224.1 | 827.8 | 562.0 | 1234.0 | 0% |

## Stage breakdown (median ms after the user's last voiced frame)

| Stage | p50 | p90 |
|---|---|---|
| commit_ms | 328.0 | 329.0 |
| spec_start_ms | 297.0 | 325.0 |
| llm_first_token_ms | 625.0 | 856.4 |
| first_phrase_ms | 641.0 | 875.4 |
| tts_first_audio_ms | 813.0 | 1124.6 |

## Visual-verbal accuracy

Correct: **14/15** (93%)

| Question | Expected (any) | Answer | OK |
|---|---|---|---|
| What object did I just put on the desk? | mug, cup | You just placed a solid red mug with a handle on the desk. | ✅ |
| What does the sign I'm holding say? | open, 24, twenty | It says "OPEN 24". | ✅ |
| Am I still holding the sign? | no, not, put | I don't see the sign in your hands right now. | ❌ |
| What color is the book on the desk? | blue | The book on the desk is blue and white. | ✅ |
| How many fingers am I holding up? | three, 3 | You’re holding up three fingers. | ✅ |
| What object did I just put on the desk? | mug, cup | You placed a red coffee mug on the desk. | ✅ |
| What does the sign I'm holding say? | open, 24, twenty | The sign says "OPEN 24". | ✅ |
| Am I still holding the sign? | no, not, put | No, you are not holding the sign right now. | ✅ |
| What color is the book on the desk? | blue | The book on the desk is blue. | ✅ |
| How many fingers am I holding up? | three, 3 | You are holding up three fingers. | ✅ |
| What object did I just put on the desk? | mug, cup | I see a red mug on the desk to your right. | ✅ |
| What does the sign I'm holding say? | open, 24, twenty | The sign says "OPEN 24". | ✅ |
| Am I still holding the sign? | no, not, put | No, you’re no longer holding the sign. | ✅ |
| What color is the book on the desk? | blue | The book on the desk is blue. | ✅ |
| How many fingers am I holding up? | three, 3 | Three fingers. | ✅ |

Speculative generations cancelled: 8
