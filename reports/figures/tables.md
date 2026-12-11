# Figure data

Source: `reports/phase3/benchmark_final.json`, `reports/phase4/phase4_bargein.json`

## Where the time goes

| Stage | median duration (ms) | cumulative (ms) |
|---|---|---|
| Turn detection + ASR (answer starts) | 234 | 234 |
| LLM first token + first phrase | 125 | 359 |
| TTS first audio (sent) | 172 | 531 |
| Received + first audible sample | 31 | 562 |

## TTFAB per turn

| Answering model | n | p50 | p90 | min | max | < 500 ms |
|---|---|---|---|---|---|---|
| qwen/qwen3.8-27b | 33 | 532 | 712 | 459 | 981 | 12/33 |

## Barge-in

| Event | n | p50 (ms) | max (ms) | < 150 ms |
|---|---|---|---|---|
| Reply audio paused | 6 | 52 | 63 | 6/6 |
| Reply cancelled + flushed | 6 | 131 | 143 | 6/6 |

False-alarm probes that cancelled the reply: 0/6 (3 paused briefly, then resumed).
