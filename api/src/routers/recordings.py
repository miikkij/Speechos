"""Recording management: audio files, names, and the saved transcript and analysis of each.

Every upload is decoded and re-encoded as 16 kHz mono 16-bit PCM WAV before it
is stored — the browser's container (usually WebM/Opus) is never trusted.
Results live in a JSON sidecar (src/store.py), so they survive reloads and restarts.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import aiofiles
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator

from src.audio import prepare_for_model, to_wav_16k_mono
from src.routers._common import parse_language, read_audio_upload
from src.routers.analyze import run_analysis
from src.routers.transcribe import run_transcription
from src.server import get_config
from src.store import RecordingStore
from src.transcript import reassign_speakers

logger = logging.getLogger(__name__)
router = APIRouter(tags=["recordings"])

MAX_TITLE = 200


def _store() -> RecordingStore:
    return _stores.setdefault(get_config().recordings_dir, RecordingStore(get_config().recordings_dir))


# One store per directory: its lock must be shared by all requests
_stores: dict[str, RecordingStore] = {}


def _checked_id(recording_id: str) -> str:
    # Only allow alphanumeric, underscore, hyphen (no path traversal)
    safe_id = "".join(c for c in recording_id if c.isalnum() or c in ("_", "-"))
    if not safe_id or safe_id != recording_id:
        raise HTTPException(400, "Invalid recording ID")
    if not _store().exists(recording_id):
        raise HTTPException(404, "Recording not found")
    return recording_id


async def _save(recording_id: str, change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    store = _store()
    try:
        await asyncio.to_thread(store.update, recording_id, change)
        return await asyncio.to_thread(store.detail, recording_id)
    except FileNotFoundError as e:
        raise HTTPException(404, "Recording not found") from e


def _title_from_filename(name: str | None) -> str | None:
    """``C:\\audio\\Haastattelu 3.mp3`` → ``Haastattelu 3``."""
    stem = PurePosixPath((name or "").replace("\\", "/")).stem.strip()
    return stem[:MAX_TITLE] or None


@router.get("/recordings")
async def list_recordings(q: str = ""):
    """List recordings, newest first. ``q`` searches names and saved transcripts."""
    if not Path(get_config().recordings_dir).exists():
        return {"recordings": []}
    return {"recordings": await asyncio.to_thread(_store().list_all, q)}


@router.post("/recordings")
async def upload_recording(file: UploadFile = File(...), source: str = Form("upload")):
    """Store a recording (any supported format) as 16 kHz mono WAV.

    An uploaded file keeps its name as the title; ``source=microphone`` leaves the title empty,
    because the browser's file name ("recording.webm") says nothing.
    """
    config = get_config()
    data = await read_audio_upload(file, config)
    try:
        wav_bytes, _duration = await asyncio.to_thread(to_wav_16k_mono, data)
    except Exception as e:
        raise HTTPException(400, f"Could not decode audio: {e}") from e

    store = _store()
    store.dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    recording_id = now.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    async with aiofiles.open(store.wav_path(recording_id), "wb") as f:
        await f.write(wav_bytes)

    title = None if source == "microphone" else _title_from_filename(file.filename)
    return await _save(recording_id, lambda meta: meta.update(title=title, created_at=now.isoformat()))


@router.get("/recordings/{recording_id}")
async def get_recording(recording_id: str):
    """A recording with its saved transcript, voice analysis, speaker names and transcript lines."""
    return await asyncio.to_thread(_store().detail, _checked_id(recording_id))


class LineIn(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str = Field(max_length=10_000)
    speaker: str | None = Field(None, max_length=100)

    @model_validator(mode="after")
    def _ordered(self) -> LineIn:
        if self.end < self.start:
            raise ValueError("end is before start")
        return self


class RecordingPatch(BaseModel):
    """Only the fields that are sent change. ``lines: null`` drops edits and restores the original transcript."""

    title: str | None = Field(None, max_length=MAX_TITLE)
    speaker_names: dict[str, str] | None = None
    lines: list[LineIn] | None = None


@router.patch("/recordings/{recording_id}")
async def update_recording(recording_id: str, patch: RecordingPatch):
    """Rename a recording or its speakers, or save an edited transcript."""
    _checked_id(recording_id)

    def change(meta: dict[str, Any]) -> None:
        if "title" in patch.model_fields_set:
            meta["title"] = (patch.title or "").strip() or None
        if patch.speaker_names is not None:
            names = {k: v.strip()[:100] for k, v in patch.speaker_names.items()}
            meta["speaker_names"] = {k: v for k, v in names.items() if v}
        if "lines" in patch.model_fields_set:
            if patch.lines is None:
                meta.pop("lines", None)
            else:
                meta["lines"] = [line.model_dump() for line in patch.lines if line.text.strip()]

    return await _save(recording_id, change)


@router.post("/recordings/{recording_id}/transcribe")
async def transcribe_recording(recording_id: str, language: str | None = Form(None)):
    """Transcribe a stored recording and save the result. Replaces earlier transcript edits."""
    audio = await _load_audio(recording_id)
    lang = parse_language(language)
    result = {**await run_transcription(audio, lang), "requested_language": lang or "auto"}

    def change(meta: dict[str, Any]) -> None:
        meta["transcription"] = result
        meta.pop("lines", None)

    return await _save(recording_id, change)


@router.post("/recordings/{recording_id}/analyze")
async def analyze_recording(recording_id: str):
    """Run voice analysis on a stored recording and save the result."""
    audio = await _load_audio(recording_id)
    result = await run_analysis(audio)

    def change(meta: dict[str, Any]) -> None:
        before = ((meta.get("analysis") or {}).get("diarization") or {}).get("engine")
        meta["analysis"] = result
        if before != result["diarization"].get("engine"):
            meta.pop("speaker_names", None)  # another engine numbers the speakers in its own order
        if "lines" in meta:
            meta["lines"] = reassign_speakers(meta["lines"], result["diarization"]["segments"])

    return await _save(recording_id, change)


async def _load_audio(recording_id: str) -> np.ndarray:
    path = _store().wav_path(_checked_id(recording_id))
    try:
        return await asyncio.to_thread(prepare_for_model, path)
    except Exception as e:
        raise HTTPException(500, f"Could not read the stored audio: {e}") from e


@router.delete("/recordings/{recording_id}")
async def delete_recording(recording_id: str):
    """Delete a recording and its saved results."""
    await asyncio.to_thread(_store().delete, _checked_id(recording_id))
    return {"deleted": recording_id}


@router.get("/recordings/{recording_id}/audio")
async def get_recording_audio(recording_id: str):
    """Stream a recording's audio file."""
    filepath = _store().wav_path(_checked_id(recording_id))
    return FileResponse(filepath, media_type="audio/wav", filename=filepath.name)
