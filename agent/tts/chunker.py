"""Turns a stream of LLM tokens into speakable phrases.

The first phrase is flushed as early as possible (punctuation after >= 2 words, or N words), because
TTS can only start once it has text; later phrases are longer (sentence ends) for better prosody.
Text is cleaned for speech (markdown, emojis, bullets removed).
"""
from __future__ import annotations

import re

_BREAK = re.compile(r"[,;:.!?…—](?=\s|$)")
_SENTENCE_END = re.compile(r"[.!?…](?=\s|$)")
_MARKDOWN = re.compile(r"[*_`#>\[\]]|^\s*[-•]\s+", re.MULTILINE)
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
_WORD = re.compile(r"\S+")


def clean_for_speech(text: str) -> str:
    text = _MARKDOWN.sub("", text)
    text = _EMOJI.sub("", text)
    return re.sub(r"\s+", " ", text)


class PhraseChunker:
    def __init__(self, first_phrase_words: int = 4, phrase_words: int = 14) -> None:
        self.first_phrase_words = first_phrase_words
        self.phrase_words = phrase_words
        self._buf = ""
        self.emitted = 0

    def _cut(self, final: bool) -> str | None:
        text = self._buf
        if not text.strip():
            if final:
                self._buf = ""
            return None
        first = self.emitted == 0
        min_words = 2
        pattern = _BREAK if first else _SENTENCE_END
        # earliest acceptable punctuation break (earliest = lowest latency)
        for m in pattern.finditer(text):
            head = text[: m.end()]
            if len(head.split()) >= min_words:
                self._buf = text[m.end():]
                return head
        if final:
            self._buf = ""
            return text
        # no punctuation yet: cut after `limit` complete words (the last word may still be streaming)
        limit = self.first_phrase_words if first else self.phrase_words
        words = list(_WORD.finditer(text))
        complete = words if text[-1].isspace() else words[:-1]
        if len(complete) >= limit:
            end = complete[limit - 1].end()
            self._buf = text[end:]
            return text[:end]
        return None

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        out = []
        while True:
            phrase = self._cut(final=False)
            if phrase is None:
                break
            phrase = clean_for_speech(phrase).strip()
            if phrase:
                out.append(phrase)
                self.emitted += 1
        return out

    def flush(self) -> list[str]:
        phrase = self._cut(final=True)
        if phrase:
            phrase = clean_for_speech(phrase).strip()
            if phrase:
                self.emitted += 1
                return [phrase]
        return []
