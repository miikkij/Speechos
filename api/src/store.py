"""Recording metadata and results, one JSON file next to each WAV (``<id>.json``).

The WAV alone is a valid recording: files recorded before this module existed simply have no
sidecar until something is saved for them. Writes are atomic (temp file + rename) and serialized
per process, because transcription and voice analysis of one recording finish independently.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.audio import audio_duration
from src.transcript import build_lines

logger = logging.getLogger(__name__)

SNIPPET_CHARS = 160


class RecordingStore:
    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self._lock = threading.Lock()

    def wav_path(self, recording_id: str) -> Path:
        return self.dir / f"{recording_id}.wav"

    def meta_path(self, recording_id: str) -> Path:
        return self.dir / f"{recording_id}.json"

    def exists(self, recording_id: str) -> bool:
        return self.wav_path(recording_id).is_file()

    # ── Sidecar ─────────────────────────────────────────────

    def read(self, recording_id: str) -> dict[str, Any]:
        path = self.meta_path(recording_id)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            logger.warning("Unreadable recording metadata %s: %s", path.name, e)
            return {}
        return data if isinstance(data, dict) else {}

    def update(self, recording_id: str, change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        """Read-modify-write. Returns the new metadata; raises FileNotFoundError if the recording is gone."""
        with self._lock:
            if not self.exists(recording_id):  # deleted while a model was running: do not resurrect it
                raise FileNotFoundError(recording_id)
            meta = self.read(recording_id)
            change(meta)
            path = self.meta_path(recording_id)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, path)
            return meta

    def delete(self, recording_id: str) -> None:
        with self._lock:
            self.wav_path(recording_id).unlink()
            self.meta_path(recording_id).unlink(missing_ok=True)

    # ── Views ───────────────────────────────────────────────

    def _base(self, recording_id: str, meta: dict[str, Any]) -> dict[str, Any]:
        path = self.wav_path(recording_id)
        stat = path.stat()
        try:
            duration = audio_duration(path)
        except Exception:
            duration = 0.0
        transcription = meta.get("transcription")
        return {
            "id": recording_id,
            "filename": path.name,
            "title": meta.get("title"),
            "size_bytes": stat.st_size,
            "duration": round(duration, 3),
            "created_at": meta.get("created_at")
            or datetime.fromtimestamp(stat.st_ctime, tz=timezone.utc).isoformat(),
            "language": transcription.get("language") if transcription else None,
            "has_transcript": transcription is not None,
            "has_analysis": meta.get("analysis") is not None,
        }

    def detail(self, recording_id: str) -> dict[str, Any]:
        """Everything known about a recording, with the transcript as speaker-attributed lines."""
        meta = self.read(recording_id)
        return {
            **self._base(recording_id, meta),
            "transcription": meta.get("transcription"),
            "analysis": meta.get("analysis"),
            "speaker_names": meta.get("speaker_names", {}),
            "lines": current_lines(meta),
            "lines_edited": "lines" in meta,
        }

    def list_all(self, query: str = "") -> list[dict[str, Any]]:
        """Newest first. ``query`` matches the name and the words of the saved transcript."""
        needle = query.strip().casefold()
        items = []
        for path in self.dir.glob("*.wav"):
            meta = self.read(path.stem)
            text = " ".join(line["text"] for line in current_lines(meta) or [])
            if needle:
                haystack = f"{meta.get('title') or ''}\n{path.name}\n{text}".casefold()
                if needle not in haystack:
                    continue
            items.append({**self._base(path.stem, meta), "snippet": _snippet(text, needle)})
        items.sort(key=lambda r: r["created_at"], reverse=True)
        return items


def current_lines(meta: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The user's edited lines, or lines built from the transcript and speaker turns."""
    if "lines" in meta:
        return meta["lines"]
    transcription = meta.get("transcription")
    if not transcription:
        return None
    diarization = (meta.get("analysis") or {}).get("diarization") or {}
    return build_lines(transcription, diarization.get("segments") or [])


def _snippet(text: str, needle: str) -> str:
    """Start of the transcript, or the part around the search hit."""
    start = 0
    if needle and (hit := text.casefold().find(needle)) > SNIPPET_CHARS // 2:
        start = max(0, text.rfind(" ", 0, hit - 40) + 1)
    part = text[start : start + SNIPPET_CHARS].strip()
    return ("…" if start else "") + part + ("…" if start + SNIPPET_CHARS < len(text) else "")
