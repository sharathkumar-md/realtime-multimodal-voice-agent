# Demo video script (~3 minutes)

Goal: show every judged capability live, with the on-screen metrics panel as evidence:

- streaming ingestion and voice activity detection;
- dynamic keyframes;
- streaming answers with time to first audio;
- seeing and answering correctly;
- barge-in;
- multi-turn memory.

## Before recording (10 min)

1. **Wear headphones.** Without them, the agent can hear itself and interrupt its own answers.
2. **Groq quota:** don't use the agent for at least 1 hour beforehand. The run costs ~10–15k tokens, and the free tier refills ~8k per hour. Do at most 2 takes.
3. **Start the server:** `.venv\Scripts\python.exe -m agent.main`, or `docker compose up`. Wait for "Server ready".
4. **Browser:** open Chrome at <http://127.0.0.1:8000>. Allow the camera and microphone. Zoom so the video, transcript and metrics panel are all visible.
5. **Recorder:** Windows Game Bar (`Win+Alt+R`) or OBS. Record the browser window **and system audio**, so the agent's voice is in the video.
6. **Props within reach:** a mug or cup, a sheet of paper with a large word written on it (e.g. **OPEN**), a coloured object (e.g. a blue book).
7. Start from a plain view of yourself at the desk.

## Script

| # | You do / say | What it shows | Point at on screen |
|---|---|---|---|
| 1 | *(click Start)* "Hi Nova, can you see me?" | Streaming audio, end-of-turn detection, spoken answer | "TTFAB client" row in the metrics panel |
| 2 | Put the **mug** on the desk, wait ~2 s. "What did I just put on the desk?" | Keyframe captured on the change, Gemini description, correct answer | A new thumbnail in the keyframe strip; scene panel text |
| 3 | Hold up the **paper**. Without waiting: "What does this say?" | **Freshness guard:** the view changed seconds ago and isn't described yet, so the live frame is sent | Answer reads the word; keyframe appears |
| 4 | Lower the paper. "Am I still holding it?" | Up-to-date visual state ("no") | — |
| 5 | Hold up the **blue object**. "What colour is this?" | Visual accuracy | — |
| 6 | "Tell me a story about a brave little robot." **While it speaks**, interrupt: "Wait, stop. How many fingers am I holding up?" *(hold up three)* | **Barge-in:** the voice stops almost instantly; the new question is answered | "Barge-in" row (~50 ms); the interrupted answer is struck through |
| 7 | "Tell me a fun fact about the ocean." **Cough once** while it answers. | **False alarm:** playback pauses for a moment, then resumes (not cancelled) | The answer continues |
| 8 | "What was the first thing I showed you?" | **Multi-turn memory** (visual and conversational) | Answer: the mug |
| 9 | *(stop)* Scroll the metrics panel; show `reports/` and the README results table | Reproducible measurements | — |

**Say during the video (optional voice-over or captions):**
- "Vision runs in the background: only frames that changed are sent to Gemini; answers come from Groq streaming into Kokoro."
- "Answer generation starts during my pause and is held until the turn is confirmed."
- "On an interruption, playback pauses on the first 32 milliseconds of my voice, and the reply is cancelled once speech is confirmed."

## If something goes wrong

| Problem | Fix |
|---|---|
| An answer is slow (~800 ms+) and the server log says `rate limited ... using openai/gpt-oss-20b` | The free-tier quota is low. Stop and wait ~1 h. |
| A question was answered from an older description | Pause ~2 s after showing an object before asking. Gemini usually takes 1–4 s to describe it. |
| The agent interrupts itself | Headphones aren't in use, or the volume is too high. |
