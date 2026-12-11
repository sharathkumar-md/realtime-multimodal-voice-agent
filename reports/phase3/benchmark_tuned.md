# Phase 3 benchmark

Generated 2026-12-11 01:27:34 · runs per scenario: 3 · scenarios: desk_qa, single_question, three_turns, mid_sentence_pause

## Time to first audio byte (ms, from the user's last voiced audio frame)

| Metric | n | p50 | p90 | p99 | mean | min | max | < 500 ms |
|---|---|---|---|---|---|---|---|---|
| TTFAB client (received) | 33 | 733.6 | 922.5 | 1040.8 | 707.9 | 460.5 | 1068.2 | 15% |
| TTFAB server (sent) | 33 | 734.0 | 915.8 | 1037.0 | 705.9 | 468.0 | 1062.0 | 15% |
| First *audible* sample (client) | 33 | 763.6 | 952.7 | 1072.4 | 740.9 | 493.4 | 1100.5 | 3% |

## Stage breakdown (median ms after the user's last voiced frame)

| Stage | p50 | p90 |
|---|---|---|
| commit_ms | 313.0 | 344.0 |
| spec_start_ms | 234.0 | 290.8 |
| llm_first_token_ms | 579.0 | 718.8 |
| first_phrase_ms | 579.0 | 719.0 |
| tts_first_audio_ms | 734.0 | 915.8 |

## Visual-verbal accuracy

Correct: **7/15** (47%)

| Question | Expected (any) | Answer | OK |
|---|---|---|---|
| What object did I just put on the desk? | mug, cup | I can't see what you just placed on the desk, as the current view is not described. | ❌ |
| What does the sign I'm holding say? | open, 24, twenty | <think The user is asking about a sign they are holding. Looking at the camera notes: The view changed 3. 3s ago and is not described yet. 11s ago A minimalist illustration shows a person from behind, wearing a blue shirt and brown hair, seated at a brown desk. A single red coffee mug sits on the desk to the right. 19s ago A person is depicted from behind with brown hair, a beige head, and a blue shirt, seated at a brown surface against a greyish wall. There | ❌ |
| Am I still holding the sign? | no, not, put, don't, no longer, empty | No, you are not holding the sign now. | ✅ |
| What color is the book on the desk? | blue | I can't quite see a book on the desk right now. Could you hold it a bit closer? | ❌ |
| How many fingers am I holding up? | three, 3 | You’re holding up four fingers. | ❌ |
| What object did I just put on the desk? | mug, cup | A red mug. | ✅ |
| What does the sign I'm holding say? | open, 24, twenty | The sign says “OPEN 24.” | ✅ |
| Am I still holding the sign? | no, not, put, don't, no longer, empty | No, you’re not holding the sign now. | ✅ |
| What color is the book on the desk? | blue | I can’t see a book on the desk right now. Could you hold it closer? | ❌ |
| How many fingers am I holding up? | three, 3 | Three fingers. | ✅ |
| What object did I just put on the desk? | mug, cup | I can't quite see it. Could you hold it a bit closer? | ❌ |
| What does the sign I'm holding say? | open, 24, twenty | It says "OPEN 24". | ✅ |
| Am I still holding the sign? | no, not, put, don't, no longer, empty | No, you’re not holding the sign right now. | ✅ |
| What color is the book on the desk? | blue | I can’t see a book right now. Could you hold it closer? | ❌ |
| How many fingers am I holding up? | three, 3 | I can't quite see how many fingers you’re holding up. Could you show them a bit more clearly? | ❌ |

Speculative generations cancelled: 10
