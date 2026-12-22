"""Live transcription: turns a growing recording into text while it is being spoken.

Whisper needs context, so the audio since the last settled word is transcribed again on every step. A word is
settled ("committed") when two steps in a row agree on it; everything after that is shown as a preview that may
still change. No I/O here, so it can be tested without a model or a socket.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16_000
# Whisper's own window. A slower computer may have this much waiting; then the oldest part is settled as it is.
MAX_WINDOW_S = 28.0
# Settled audio is kept as context until the window is this long
TRIM_AFTER_S = 12.0
# With nothing recognized for this long, only the last second is kept (a word may just be starting)
SILENCE_S = 4.0
# How much earlier text the recognizer gets as context, in characters
CONTEXT_CHARS = 200


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str  # with its leading space, as Whisper gives it


@dataclass(frozen=True)
class Update:
    committed: str  # newly settled text, to be appended
    partial: str  # preview, replaces the previous one


# (audio, text spoken before it) → words with times in seconds from the start of the audio
Recognize = Callable[[np.ndarray, str], list[Word]]


def _same(a: Word, b: Word) -> bool:
    """Punctuation and capitals often change between steps; the word itself matters."""
    strip = r"[^\w]+"
    return re.sub(strip, "", a.text.lower()) == re.sub(strip, "", b.text.lower())


class LiveTranscript:
    def __init__(self) -> None:
        self.text = ""
        self._audio = np.zeros(0, dtype=np.float32)
        self._offset = 0.0  # time of the first sample of _audio
        self._settled_until = 0.0
        self._previous: list[Word] = []
        self._settled: list[Word] = []  # settled words still in _audio
        self._context = ""  # text spoken before _audio

    @property
    def seconds_waiting(self) -> float:
        return len(self._audio) / SAMPLE_RATE

    def add(self, audio: np.ndarray) -> None:
        self._audio = np.concatenate([self._audio, audio])

    def step(self, recognize: Recognize, *, final: bool = False) -> Update:
        """Transcribe what is waiting (blocking). ``final`` settles everything that is left."""
        committed: list[Word] = []
        while True:
            overfull = self.seconds_waiting > MAX_WINDOW_S
            window = self._audio[: int(MAX_WINDOW_S * SAMPLE_RATE)]
            words = self._recognize(recognize, window)

            if overfull or final:
                agreed = len(words)
                if overfull and len(words) > 1:
                    agreed -= 1  # the last word may be cut in half by the window
            else:
                agreed = 0
                for old, new in zip(self._previous, words):
                    if not _same(old, new):
                        break
                    agreed += 1

            newly, rest = words[:agreed], words[agreed:]
            committed += newly
            self.text += "".join(w.text for w in newly)
            self._settled += newly
            if newly:
                self._settled_until = newly[-1].end
            self._previous = rest

            if not overfull:
                break
            self._drop_until(self._settled_until if newly else self._offset + MAX_WINDOW_S - 1)
            self._previous = []

        if final:
            self._drop_until(self._offset + self.seconds_waiting)
            self._previous = []
        elif not words and self.seconds_waiting > SILENCE_S:
            self._drop_until(self._offset + self.seconds_waiting - 1)
        elif self.seconds_waiting > TRIM_AFTER_S:
            self._drop_until(self._settled_until)
        return Update("".join(w.text for w in committed), "".join(w.text for w in self._previous))

    def _recognize(self, recognize: Recognize, window: np.ndarray) -> list[Word]:
        if len(window) < SAMPLE_RATE * 0.2:
            return []
        found = [
            Word(w.start + self._offset, w.end + self._offset, w.text) for w in recognize(window, self._context)
        ]
        # Words before the settled point are context. Judge by the middle: edges move a little between steps.
        return [w for w in found if (w.start + w.end) / 2 > self._settled_until]

    def _drop_until(self, time: float) -> None:
        samples = min(len(self._audio), max(0, round((time - self._offset) * SAMPLE_RATE)))
        self._audio = self._audio[samples:]
        self._offset += samples / SAMPLE_RATE
        # Only words that left the audio: Whisper skips speech that it is told has been said already
        gone = [w for w in self._settled if (w.start + w.end) / 2 <= self._offset]
        self._settled = self._settled[len(gone) :]
        self._context = (self._context + "".join(w.text for w in gone))[-CONTEXT_CHARS:]
