"""TurnManager: pipelined, speculative response generation for one session.

Timeline for a turn (all overlapping, never sequential):
    user stops talking
      +~160 ms  SpeechPaused   -> speculative ASR starts
      +~290 ms  Transcript(speculative) -> generation starts: Groq stream -> phrase chunker -> Kokoro
      +~320 ms  SpeechEnded    -> turn committed
                Transcript(final) == speculative text -> generation KEPT: held audio released
      first audio as soon as  max(commit, first TTS phrase ready)
If the user resumes talking before the commit, the speculative generation is cancelled (nothing was played).
If the final transcript differs, the speculative generation is replaced.

Audio produced before the commit is HELD (never played over a user who is only pausing).
Every audio frame carries its generation id; the client drops frames of cancelled generations.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import struct
import time
from dataclasses import dataclass, field
from typing import Callable

from agent.core.bus import EventBus
from agent.core.config import Settings
from agent.core.events import (FirstAudio, PlaybackControl, PlaybackReport, ResponseCancelled, ResponseCommitted,
                               ResponseDone, ResponseStarted, ResponseText, SpeechEnded, SpeechOnset,
                               SpeechOnsetRejected, SpeechResumed, SpeechStarted, Transcript)
from agent.llm.context import Conversation, Turn, heard_text, is_visual_question
from agent.llm.groq_llm import GroqLLM, LLMError
from agent.tts.chunker import PhraseChunker
from agent.tts.kokoro_engine import SAMPLE_RATE, KokoroEngine, to_pcm16
from agent.vision.features import shrink_jpeg
from agent.vision.memory import VisualMemory

logger = logging.getLogger(__name__)

GEN_HEADER = struct.Struct("<I")  # TTS_AUDIO payload = u32 gen_id + PCM16LE @ 24 kHz
FALLBACK_REPLY = "Sorry, I'm having trouble thinking right now. Could you say that again?"
MIN_WORDS = 1


@dataclass
class Generation:
    gen_id: int
    utterance_id: int
    user_text: str
    speculative: bool
    committed: bool = False
    cancelled: bool = False
    llm_done: bool = False
    finalized: bool = False
    first_audio_sent: bool = False
    held: list[bytes] = field(default_factory=list)
    spoken: list[str] = field(default_factory=list)      # phrases whose audio was sent to the client
    phrases: list[str] = field(default_factory=list)
    text: str = ""
    audio_samples_sent: int = 0
    marks: dict[str, int] = field(default_factory=dict)  # name -> monotonic ns
    last_voiced_t_ns: int | None = None
    model: list[str] = field(default_factory=list)
    visual_sources: str = ""
    task: asyncio.Task | None = None
    play_end_ns: int = 0  # estimated end of client playback (first audio sent + audio duration)
    total_samples: int = 0                                 # synthesized so far (sent + held)
    spans: list[tuple[str, int, int]] = field(default_factory=list)  # phrase -> sample span in the reply audio
    paused_at_ns: int | None = None                        # client playback paused (barge-in onset)
    paused_total_ns: int = 0
    history_turn: Turn | None = None                       # conversation entry, truncated on playback report

    def mark(self, name: str) -> None:
        self.marks.setdefault(name, time.monotonic_ns())

    def estimated_play_end_ns(self) -> int:
        """Client playback end: first audio + audio duration + time spent paused (+ 300 ms jitter slack)."""
        start = self.marks.get("first_audio_sent")
        if start is None:
            return 0
        paused = self.paused_total_ns + (time.monotonic_ns() - self.paused_at_ns if self.paused_at_ns else 0)
        return start + int(self.audio_samples_sent / SAMPLE_RATE * 1e9) + paused + 300_000_000


class TurnManager:
    def __init__(self, bus: EventBus, settings: Settings, llm: GroqLLM, tts: KokoroEngine,
                 memory: VisualMemory, conversation: Conversation, send_audio: Callable[[bytes], None]) -> None:
        self.bus = bus
        self.settings = settings
        self.llm = llm
        self.tts = tts
        self.memory = memory
        self.conversation = conversation
        self.send_audio = send_audio
        self.active: Generation | None = None
        self.last_finalized: Generation | None = None
        self._next_gen = 1
        self._ended: dict[int, SpeechEnded] = {}
        self._chunk_samples = SAMPLE_RATE * settings.tts_chunk_ms // 1000
        self.stats = {"started": 0, "speculative": 0, "committed_speculative": 0, "replaced": 0,
                      "cancelled_resume": 0, "barge_in": 0, "onset_pauses": 0, "false_onsets": 0}
        self._gens: dict[int, Generation] = {}   # recent generations by id (playback reports)
        self._pause_timer: asyncio.Task | None = None

    # ------------------------------------------------------------------ event handling
    async def run(self) -> None:
        sub = self.bus.subscribe("turn-manager", Transcript, SpeechOnset, SpeechOnsetRejected, SpeechStarted,
                                 SpeechResumed, SpeechEnded, PlaybackReport, maxsize=256)
        try:
            async for ev in sub:
                if isinstance(ev, SpeechOnset):
                    self._on_onset(ev)
                elif isinstance(ev, SpeechOnsetRejected):
                    self._resume_playback("onset_rejected")
                elif isinstance(ev, PlaybackReport):
                    self._on_playback_report(ev)
                elif isinstance(ev, SpeechStarted):
                    self._on_speech_started(ev)
                elif isinstance(ev, SpeechResumed):
                    self._on_resumed(ev)
                elif isinstance(ev, SpeechEnded):
                    self._ended[ev.utterance_id] = ev
                elif isinstance(ev, Transcript):
                    self._on_transcript(ev)
        finally:
            self.bus.unsubscribe(sub)
            if self.active:
                self.cancel(self.active, "session_closed")
            logger.info("[%s] turn stats: %s", self.bus.session_id, self.stats)

    def _on_speech_started(self, ev: SpeechStarted) -> None:
        asyncio.create_task(self.llm.preconnect())  # warm TLS while the user talks
        asyncio.create_task(self.tts.keep_warm())   # warm the TTS GPU path while the user talks
        self._stop_pause_timer()
        g = self.active
        if g is not None and g.committed and not g.finalized and not g.cancelled:
            # User talks over the assistant while it is still generating: barge-in.
            self.stats["barge_in"] += 1
            self.cancel(g, "barge_in")
            return
        last = self.last_finalized
        if last is not None and not last.cancelled and time.monotonic_ns() < last.estimated_play_end_ns():
            # Generation finished server-side but the client is still playing it: stop playback.
            self.stats["barge_in"] += 1
            last.cancelled = True
            last.paused_at_ns = None
            self.bus.publish(ResponseCancelled(gen_id=last.gen_id, utterance_id=last.utterance_id,
                                               reason="barge_in", was_committed=True))
            logger.info("[%s] barge-in during playback of gen %d", self.bus.session_id, last.gen_id)

    # ------------------------------------------------------------------ barge-in fast path
    def _audible(self) -> Generation | None:
        """The generation whose audio the user may be hearing right now (committed, audio sent, not over)."""
        g = self.active
        if g is not None and g.committed and g.first_audio_sent and not g.cancelled:
            return g
        last = self.last_finalized
        if last is not None and not last.cancelled and time.monotonic_ns() < last.estimated_play_end_ns():
            return last
        return None

    def _on_onset(self, ev: SpeechOnset) -> None:
        """First voiced window while the assistant talks: pause playback now (~1 VAD window after onset),
        confirm (cancel + flush) on SpeechStarted, or resume if the onset is rejected."""
        if not self.settings.barge_in_pause:
            return
        g = self._audible()
        if g is None or g.paused_at_ns is not None:
            return
        g.paused_at_ns = time.monotonic_ns()
        self.stats["onset_pauses"] += 1
        latency = (g.paused_at_ns - ev.t_ns) / 1e6
        self.bus.publish(PlaybackControl(gen_id=g.gen_id, action="pause", reason="onset", onset_seq=ev.seq,
                                         latency_ms=round(latency, 2)))
        logger.info("[%s] barge-in onset (seq=%d, p=%.2f): pausing gen %d", self.bus.session_id, ev.seq, ev.prob,
                    g.gen_id)
        self._stop_pause_timer()
        self._pause_timer = asyncio.create_task(self._pause_timeout(g))

    async def _pause_timeout(self, g: Generation) -> None:
        # VAD can hover between thresholds without confirming or rejecting: never leave playback stuck
        await asyncio.sleep(self.settings.barge_in_pause_timeout_s)
        self._pause_timer = None
        self._resume_playback("pause_timeout")

    def _stop_pause_timer(self) -> None:
        if self._pause_timer is not None and not self._pause_timer.done():
            self._pause_timer.cancel()
        self._pause_timer = None

    def _resume_playback(self, reason: str) -> None:
        g = next((x for x in (self.active, self.last_finalized) if x is not None and x.paused_at_ns is not None
                  and not x.cancelled), None)
        if g is None:
            return
        self._stop_pause_timer()
        g.paused_total_ns += time.monotonic_ns() - g.paused_at_ns
        g.paused_at_ns = None
        self.stats["false_onsets"] += 1
        self.bus.publish(PlaybackControl(gen_id=g.gen_id, action="resume", reason=reason))
        logger.info("[%s] false barge-in (%s): resuming gen %d", self.bus.session_id, reason, g.gen_id)

    def _on_playback_report(self, ev: PlaybackReport) -> None:
        g = self._gens.get(ev.gen_id)
        if g is None or g.history_turn is None or ev.state != "flushed":
            return
        played = int(ev.played_ms / 1000 * SAMPLE_RATE)
        g.history_turn.assistant = heard_text(g.spans, played)
        logger.info("[%s] gen %d: user heard %.0f ms; history -> %r", self.bus.session_id, g.gen_id, ev.played_ms,
                    g.history_turn.assistant)

    def _on_resumed(self, ev: SpeechResumed) -> None:
        g = self.active
        if g is not None and not g.committed and g.utterance_id == ev.utterance_id:
            self.stats["cancelled_resume"] += 1
            self.cancel(g, "user_resumed")

    def _on_transcript(self, ev: Transcript) -> None:
        text = ev.text.strip()
        g = self.active
        if ev.speculative:
            if not self._usable(text):
                return
            if g is not None and not g.committed and not g.cancelled:
                if g.utterance_id == ev.utterance_id and g.user_text == text:
                    return
                self.cancel(g, "transcript_changed")
            self.stats["speculative"] += 1
            self._start(ev.utterance_id, text, speculative=True)
            return
        if not ev.final:
            return
        ended = self._ended.pop(ev.utterance_id, None)
        if g is not None and not g.committed and not g.cancelled and g.utterance_id == ev.utterance_id \
                and g.user_text == text:
            self.stats["committed_speculative"] += 1
            self._commit(g, ended)
            return
        if g is not None and not g.committed and not g.cancelled:
            self.stats["replaced"] += 1
            self.cancel(g, "transcript_changed")
        if not self._usable(text):
            logger.info("[%s] ignoring empty/unusable transcript %r", self.bus.session_id, text)
            return
        g = self._start(ev.utterance_id, text, speculative=False)
        self._commit(g, ended)

    @staticmethod
    def _usable(text: str) -> bool:
        return len(text.split()) >= MIN_WORDS and any(c.isalnum() for c in text)

    # ------------------------------------------------------------------ generation lifecycle
    def _start(self, utterance_id: int, text: str, speculative: bool) -> Generation:
        g = Generation(gen_id=self._next_gen, utterance_id=utterance_id, user_text=text, speculative=speculative)
        self._next_gen += 1
        g.mark("start")
        self.active = g
        self._gens[g.gen_id] = g
        for old in [k for k in self._gens if k <= g.gen_id - 16]:
            del self._gens[old]
        self.stats["started"] += 1
        self.bus.publish(ResponseStarted(gen_id=g.gen_id, utterance_id=utterance_id, speculative=speculative,
                                         user_text=text))
        logger.info("[%s] gen %d started (%s) for utt %d: %r", self.bus.session_id, g.gen_id,
                    "speculative" if speculative else "committed", utterance_id, text)
        g.task = asyncio.create_task(self._generate(g), name=f"{self.bus.session_id}:gen{g.gen_id}")
        return g

    def _commit(self, g: Generation, ended: SpeechEnded | None) -> None:
        g.committed = True
        g.mark("commit")
        if ended is not None:
            g.last_voiced_t_ns = ended.last_voiced_t_ns
            g.marks["commit"] = ended.t_ns
        held, g.held = g.held, []
        self.bus.publish(ResponseCommitted(gen_id=g.gen_id, utterance_id=g.utterance_id, held_chunks=len(held)))
        for frame in held:
            self._send(g, frame)
        self._maybe_finalize(g)

    def cancel(self, g: Generation, reason: str) -> None:
        if g.cancelled or g.finalized:
            return
        g.cancelled = True
        if g.task is not None and not g.task.done():
            g.task.cancel()
        self.bus.publish(ResponseCancelled(gen_id=g.gen_id, utterance_id=g.utterance_id, reason=reason,
                                           was_committed=g.committed))
        logger.info("[%s] gen %d cancelled (%s, committed=%s, spoken=%d phrases)", self.bus.session_id, g.gen_id,
                    reason, g.committed, len(g.spoken))
        if g.committed:
            # provisional history = audio sent; refined to what was actually played by the PlaybackReport
            g.history_turn = self.conversation.add_turn(g.user_text, " ".join(g.spoken))
            g.finalized = True
        if self.active is g:
            self.active = None

    async def _generate(self, g: Generation) -> None:
        phrases: asyncio.Queue[str | None] = asyncio.Queue()
        tts_task = asyncio.create_task(self._tts_loop(g, phrases))
        try:
            visual = self.memory.context_for_prompt()
            pending = self.memory.undescribed_change_since_ns()
            pending_s = (time.monotonic_ns() - pending) / 1e9 if pending else None
            g.visual_sources = ",".join(f"{v['source']}:{v['age_s']}s" for v in visual)
            text_messages = self.conversation.build_messages(g.user_text, visual, pending_s)
            attempts: list[tuple[list[dict], dict]] = []
            image_url = self._fresh_image_url(g.user_text)
            if image_url:
                g.visual_sources = ("live_image," + g.visual_sources).rstrip(",")
                attempts.append((self.conversation.build_messages(g.user_text, visual, pending_s, image_url),
                                 {"models": [self.settings.llm_vision_model],
                                  "first_token_timeout_s": self.settings.llm_vision_timeout_s,
                                  "hedge": False}))
            attempts.append((text_messages, {}))
            chunker = PhraseChunker(self.settings.tts_first_phrase_words, self.settings.tts_phrase_words)
            g.mark("llm_start")
            try:
                for i, (messages, kwargs) in enumerate(attempts):
                    try:
                        async for delta in self.llm.stream(messages, model_out=g.model, **kwargs):
                            g.mark("llm_first_token")
                            g.text += delta
                            for p in chunker.feed(delta):
                                g.mark("first_phrase")
                                phrases.put_nowait(p)
                        break
                    except LLMError as exc:
                        if i == len(attempts) - 1 or g.text:
                            raise
                        logger.warning("[%s] gen %d live-image answer failed (%r); answering from notes",
                                       self.bus.session_id, g.gen_id, exc)
                        g.visual_sources = g.visual_sources.replace("live_image", "live_image_failed")
                for p in chunker.flush():
                    g.mark("first_phrase")
                    phrases.put_nowait(p)
            except LLMError as exc:
                logger.error("[%s] gen %d LLM failed: %r; speaking fallback", self.bus.session_id, g.gen_id, exc)
                g.text = FALLBACK_REPLY
                phrases.put_nowait(FALLBACK_REPLY)
            g.mark("llm_done")
            phrases.put_nowait(None)
            await tts_task
            g.llm_done = True
            self._maybe_finalize(g)
        except asyncio.CancelledError:
            tts_task.cancel()
            raise
        except Exception:  # noqa: BLE001
            logger.exception("[%s] gen %d crashed", self.bus.session_id, g.gen_id)
            tts_task.cancel()
            if not g.cancelled:
                self.cancel(g, "error")

    def _fresh_image_url(self, user_text: str) -> str | None:
        """Freshness guard: the live frame as a data URL when the question is about what the camera shows,
        the current view has no description yet, and image requests are not in rate-limit cooldown."""
        s = self.settings
        latest = self.memory.latest
        if not s.freshness_guard or latest is None or self.memory.current_view_described():
            return None
        if not is_visual_question(user_text):
            return None
        if (time.monotonic() - self.llm.last_rate_limited < s.llm_vision_cooldown_s
                or self.llm.cooldown_until.get(s.llm_vision_model, 0.0) > time.monotonic()):
            logger.info("[%s] freshness guard skipped: image requests cooling down after 429", self.bus.session_id)
            return None
        jpeg = shrink_jpeg(latest.jpeg, s.llm_image_px)
        logger.info("[%s] freshness guard: current view undescribed -> attaching live frame seq=%d (%d bytes)",
                    self.bus.session_id, latest.seq, len(jpeg))
        return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()

    async def _tts_loop(self, g: Generation, phrases: asyncio.Queue) -> None:
        while (phrase := await phrases.get()) is not None:
            audio, ms = await self.tts.synthesize(phrase)
            g.mark("tts_first_audio")
            g.phrases.append(phrase)
            self.bus.publish(ResponseText(gen_id=g.gen_id, text=phrase))
            logger.debug("[%s] gen %d phrase (%.0f ms TTS, %.2fs audio): %r", self.bus.session_id, g.gen_id, ms,
                         len(audio) / SAMPLE_RATE, phrase)
            g.spans.append((phrase, g.total_samples, g.total_samples + len(audio)))
            g.total_samples += len(audio)
            pcm = to_pcm16(audio)
            step = self._chunk_samples * 2
            for i in range(0, len(pcm), step):
                frame = GEN_HEADER.pack(g.gen_id) + pcm[i:i + step]
                if g.committed:
                    self._send(g, frame)
                else:
                    g.held.append(frame)
            g.spoken.append(phrase)

    def _send(self, g: Generation, frame: bytes) -> None:
        if g.cancelled:
            return
        self.send_audio(frame)
        g.audio_samples_sent += (len(frame) - GEN_HEADER.size) // 2
        if not g.first_audio_sent:
            g.first_audio_sent = True
            g.mark("first_audio_sent")
            self._publish_first_audio(g)

    def _publish_first_audio(self, g: Generation) -> None:
        lv = g.last_voiced_t_ns

        def rel(name: str) -> float | None:
            if lv is None or name not in g.marks:
                return None
            return round((g.marks[name] - lv) / 1e6, 1)

        ev = FirstAudio(gen_id=g.gen_id, utterance_id=g.utterance_id,
                        ttfab_server_ms=rel("first_audio_sent") or -1.0, commit_ms=rel("commit"),
                        spec_start_ms=rel("start"), llm_first_token_ms=rel("llm_first_token"),
                        first_phrase_ms=rel("first_phrase"), tts_first_audio_ms=rel("tts_first_audio"),
                        llm_model=g.model[0] if g.model else "", visual_sources=g.visual_sources)
        logger.info("[%s] gen %d FIRST AUDIO: ttfab_server=%.0f ms (start=%s llm_ft=%s phrase=%s tts=%s commit=%s)",
                    self.bus.session_id, g.gen_id, ev.ttfab_server_ms, ev.spec_start_ms, ev.llm_first_token_ms,
                    ev.first_phrase_ms, ev.tts_first_audio_ms, ev.commit_ms)
        self.bus.publish(ev)

    def _maybe_finalize(self, g: Generation) -> None:
        if g.finalized or g.cancelled or not (g.committed and g.llm_done):
            return
        g.finalized = True
        spoken = " ".join(g.spoken)
        g.history_turn = self.conversation.add_turn(g.user_text, spoken)
        llm_ms = (g.marks.get("llm_done", 0) - g.marks.get("llm_start", 0)) / 1e6
        self.bus.publish(ResponseDone(gen_id=g.gen_id, utterance_id=g.utterance_id, text=spoken,
                                      audio_ms=round(g.audio_samples_sent / SAMPLE_RATE * 1000, 1),
                                      llm_ms=round(llm_ms, 1)))
        logger.info("[%s] gen %d done: %r", self.bus.session_id, g.gen_id, spoken)
        g.play_end_ns = g.estimated_play_end_ns()
        self.last_finalized = g
        if self.active is g:
            self.active = None
