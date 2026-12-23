"""WebSocket /ws/transcribe: text while the user is still speaking.

The browser sends 16 kHz mono 16-bit PCM as binary messages and the text message ``stop`` at the end. The server
answers with ``{"type": "text", "committed", "partial"}`` (append ``committed``, replace ``partial``), then
``{"type": "done"}`` and closes. Problems arrive as ``{"type": "error", "message"}``.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.config import AppConfig
from src.lang import normalize_language
from src.live import SAMPLE_RATE, LiveTranscript, Update, Word
from src.models import ModelNotConfiguredError
from src.server import get_config, get_models
from src.transcript import is_invented

logger = logging.getLogger(__name__)
router = APIRouter(tags=["transcription"])

# New speech needed before the next step. Steps never overlap, so a slow computer just updates less often.
STEP_S = 1.0
# More than this waiting means the sender is not a microphone, or the computer cannot keep up at all
MAX_WAITING_S = 300.0
# Fast speech stays under this many tokens a second. Without a limit, one pass that starts repeating itself
# holds up the text for many seconds
TOKENS_PER_S = 12
MAX_TOKENS = 300  # Whisper has room for 448, including the context
# Text that compresses better than this is the same phrase over and over, not speech (Whisper's own limit)
MAX_COMPRESSION = 2.4


def origin_allowed(ws: WebSocket, config: AppConfig) -> bool:
    """Browsers do not apply CORS to WebSockets, so any website could connect: check the origin here."""
    origin = ws.headers.get("origin")
    if origin is None:  # not a browser
        return True
    return (
        "*" in config.cors_origins
        or origin in config.cors_origins
        or urlsplit(origin).netloc == ws.headers.get("host")
    )


@router.websocket("/transcribe")
async def live_transcribe(ws: WebSocket, language: str | None = None) -> None:
    if not origin_allowed(ws, get_config()):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        await _run(ws, normalize_language(language))
    except WebSocketDisconnect:
        pass
    except (ValueError, ModelNotConfiguredError) as e:
        await _fail(ws, str(e))
    except Exception:  # noqa: BLE001 — the recording itself is not affected, so tell the user and stop
        logger.exception("Live transcription failed")
        await _fail(ws, "Live transcription stopped because of an error. The recording is not affected.")


async def _fail(ws: WebSocket, message: str) -> None:
    try:
        await ws.send_json({"type": "error", "message": message})
        await ws.close()
    except (RuntimeError, WebSocketDisconnect):
        pass  # already gone


async def _run(ws: WebSocket, language: str | None) -> None:
    models = get_models()
    _key, cfg = models.resolve("stt", language)
    if cfg.engine != "faster-whisper":
        raise ValueError(f"Live transcription needs a Whisper model; the current one is {cfg.engine}.")

    transcript = LiveTranscript()
    incoming: list[np.ndarray] = []
    waiting = 0  # samples
    news = asyncio.Event()
    stopped = False

    async def receive() -> None:
        nonlocal waiting, stopped
        while not stopped:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(message.get("code") or 1000)
            if data := message.get("bytes"):
                samples = np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
                incoming.append(samples)
                waiting += len(samples)
                if waiting > MAX_WAITING_S * SAMPLE_RATE:
                    raise ValueError("This computer cannot keep up with live transcription.")
            elif message.get("text") == "stop":
                stopped = True
            news.set()

    async def transcribe() -> None:
        nonlocal waiting
        while True:
            final = stopped
            if not final and waiting < STEP_S * SAMPLE_RATE:
                news.clear()
                await news.wait()
                continue
            for samples in incoming:
                transcript.add(samples)
            incoming.clear()
            waiting = 0
            update = await models.run(
                "stt", lambda stt, _cfg, final=final: _step(transcript, stt, language, final), language=language
            )
            await ws.send_json({"type": "text", "committed": update.committed, "partial": update.partial})
            if final:
                await ws.send_json({"type": "done"})
                await ws.close()
                return

    tasks = [asyncio.create_task(receive()), asyncio.create_task(transcribe())]
    try:
        # "stop" ends receive() normally; then the last step still has to finish
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _step(transcript: LiveTranscript, stt: Any, language: str | None, final: bool) -> Update:
    def recognize(audio: np.ndarray, context: str) -> list[Word]:
        segments, _info = stt.transcribe(
            audio,
            language=language,
            beam_size=1,  # speed: the saved recording is transcribed again with full quality
            temperature=0.0,  # no retries: the next pass is only a second away
            max_new_tokens=min(MAX_TOKENS, 20 + round(TOKENS_PER_S * len(audio) / SAMPLE_RATE)),
            vad_filter=True,
            word_timestamps=True,
            condition_on_previous_text=False,
            initial_prompt=context or None,
        )
        words: list[Word] = []
        for segment in segments:
            if segment.compression_ratio > MAX_COMPRESSION or is_invented(segment.text, segment.start, segment.end):
                continue
            for i, w in enumerate(segment.words or []):
                # The first word of a segment may come without its space
                words.append(Word(w.start, w.end, f" {w.word.lstrip()}" if i == 0 else w.word))
        return words

    return transcript.step(recognize, final=final)
