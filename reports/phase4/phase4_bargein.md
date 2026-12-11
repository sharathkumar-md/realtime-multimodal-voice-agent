# Phase 3 benchmark

Generated 2026-12-11 01:13:26 · runs per scenario: 3 · scenarios: barge_in

## Time to first audio byte (ms, from the user's last voiced audio frame)

| Metric | n | p50 | p90 | p99 | mean | min | max | < 500 ms |
|---|---|---|---|---|---|---|---|---|
| TTFAB client (received) | 12 | 753.0 | 914.1 | 942.0 | 746.9 | 489.1 | 945.0 | 8% |
| TTFAB server (sent) | 12 | 750.5 | 917.9 | 949.5 | 747.3 | 500.0 | 953.0 | 0% |

## Stage breakdown (median ms after the user's last voiced frame)

| Stage | p50 | p90 |
|---|---|---|
| commit_ms | 328.0 | 328.9 |
| spec_start_ms | 273.5 | 281.9 |
| llm_first_token_ms | 602.0 | 746.9 |
| first_phrase_ms | 609.5 | 748.4 |
| tts_first_audio_ms | 750.5 | 917.9 |

## Visual-verbal accuracy

Correct: **3/3** (100%)

| Question | Expected (any) | Answer | OK |
|---|---|---|---|
| Wait, stop. What color is my shirt? | blue | Your shirt is blue. | ✅ |
| Wait, stop. What color is my shirt? | blue | Your shirt is blue. | ✅ |
| Wait, stop. What color is my shirt? | blue | Your shirt is blue. | ✅ |

## Barge-in (ms from the labelled start of the interrupting sound, incl. mic frame capture)

| Metric | n | p50 | p90 | p99 | mean | min | max | < 150 ms |
|---|---|---|---|---|---|---|---|---|
| Playback paused (client received) | 6 | 52.2 | 62.5 | 62.9 | 52.3 | 41.9 | 63.0 | 100% |
| Reply cancelled + flushed (client received) | 6 | 130.8 | 139.8 | 142.8 | 133.0 | 127.6 | 143.1 | 100% |

Interruptions that stopped the reply: **6/6** · false-alarm probes (60 ms blip, 400 ms noise) that did NOT cancel: **6/6** (3 briefly paused then resumed)


Speculative generations cancelled: 6
