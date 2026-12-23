"""Turns an STT result and speaker turns into readable transcript lines.

A line has one speaker. With word timestamps, a segment is split where the speaker changes and,
when it runs long, at sentence ends (Whisper may return 20+ seconds as one segment). Without word
timestamps, each segment becomes one line with the speaker that overlaps it most.
"""

from __future__ import annotations

from typing import Any

# A line is only broken at a sentence end once it has lasted this long
SENTENCE_BREAK_S = 5.0
# A speaker flip this short in the middle of someone else's turn is timestamp noise, not a turn
_MIN_FLIP_S = 0.4
# A word outside every speaker turn takes the nearest turn within this distance
_NEAR_TURN_S = 1.0
# People speak 10–25 characters a second. The limits leave room for inexact timestamps
_MAX_CHARS_PER_S = 100
_MAX_EXTRA_CHARS = 40
_SENTENCE_END = (".", "?", "!", "…")
# Whisper stretches the first word after a pause back over the pause, so it can land on the previous
# speaker. This many words or fewer between a sentence end and a speaker change belong to the new speaker
_MAX_EARLY_WORDS = 2


def is_invented(text: str, start: float, end: float) -> bool:
    """Whether Whisper made the text up: far more than anyone can say in the time.

    Whisper works in 30-second windows. A recording a little longer than that leaves a last scrap without speech,
    and Whisper can write a whole paragraph for it.
    """
    return len(text) > _MAX_CHARS_PER_S * (end - start) + _MAX_EXTRA_CHARS


def _speaker_at(start: float, end: float, turns: list[dict[str, Any]]) -> str | None:
    best, best_overlap = None, 0.0
    nearest, distance = None, _NEAR_TURN_S
    for turn in turns:
        overlap = min(end, turn["end"]) - max(start, turn["start"])
        if overlap > best_overlap:
            best, best_overlap = turn["speaker"], overlap
        elif overlap <= 0 and -overlap < distance:
            nearest, distance = turn["speaker"], -overlap
    return best or nearest


def _smooth(words: list[dict[str, Any]], speakers: list[str | None]) -> list[str | None]:
    """Give very short flips (A … b … A) back to the surrounding speaker."""
    out = list(speakers)
    i = 0
    while i < len(out):
        j = i
        while j < len(out) and out[j] == out[i]:
            j += 1
        short = words[j - 1]["end"] - words[i]["start"] < _MIN_FLIP_S
        if short and 0 < i and j < len(out) and out[i - 1] == out[j]:
            out[i:j] = [out[j]] * (j - i)
        i = j
    return out


def _has_words(text: str) -> bool:
    return any(c.isalnum() for c in text)


def _ends_sentence(word: dict[str, Any]) -> bool:
    return word["word"].rstrip().endswith(_SENTENCE_END)


def _fix_early_words(words: list[dict[str, Any]], speakers: list[str | None]) -> list[str | None]:
    """Move the first words of a sentence to the speaker who says the rest of it."""
    out = list(speakers)
    for i in range(1, len(out)):
        if out[i] == out[i - 1] or _ends_sentence(words[i - 1]):
            continue
        first = i - 1
        while first > 0 and out[first - 1] == out[i - 1] and not _ends_sentence(words[first - 1]):
            first -= 1
        after_sentence = first > 0 and _ends_sentence(words[first - 1])
        if after_sentence and i - first <= _MAX_EARLY_WORDS:
            out[first:i] = [out[i]] * (i - first)
    return out


def _join_punctuation(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach a "word" that is only punctuation to the word before it."""
    out: list[dict[str, Any]] = []
    for word in words:
        if out and not _has_words(word["word"]):
            out[-1] = {**out[-1], "word": out[-1]["word"] + word["word"].strip()}
        else:
            out.append(word)
    return out


def _line(words: list[dict[str, Any]], speaker: str | None) -> dict[str, Any]:
    return {
        "start": words[0]["start"],
        "end": words[-1]["end"],
        "text": "".join(w["word"] for w in words).strip(),
        "speaker": speaker,
    }


def _split_segment(words: list[dict[str, Any]], turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    words = _join_punctuation(words)
    speakers = _smooth(words, [_speaker_at(w["start"], w["end"], turns) for w in words])
    speakers = _fix_early_words(words, speakers)
    lines: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    for i, word in enumerate(words):
        if current:
            ended = _ends_sentence(current[-1])
            long_enough = current[-1]["end"] - current[0]["start"] >= SENTENCE_BREAK_S
            if speakers[i] != speakers[i - 1] or (ended and long_enough):
                lines.append(_line(current, speakers[i - 1]))
                current = []
        current.append(word)
    if current:
        lines.append(_line(current, speakers[-1]))
    return [line for line in lines if _has_words(line["text"])]  # Whisper may end with a lone quotation mark


def build_lines(transcription: dict[str, Any], turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for seg in transcription.get("segments") or []:
        words = seg.get("words")
        if words:
            lines.extend(_split_segment(words, turns))
        elif _has_words(seg["text"]):
            lines.append({
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"].strip(),
                "speaker": _speaker_at(seg["start"], seg["end"], turns),
            })
    if not lines and (transcription.get("text") or "").strip():
        # Engines without timestamps (Vosk, NeMo, Moonshine …) return only text
        end = float(transcription.get("duration") or 0.0)
        speakers = {t["speaker"] for t in turns}
        lines.append({
            "start": 0.0,
            "end": end,
            "text": transcription["text"].strip(),
            "speaker": speakers.pop() if len(speakers) == 1 else None,
        })
    return lines


def reassign_speakers(lines: list[dict[str, Any]], turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep edited text, but take the speakers from new speaker turns."""
    return [{**line, "speaker": _speaker_at(line["start"], line["end"], turns)} for line in lines]
