"""/api/recordings: every stored file is 16 kHz mono PCM WAV, whatever was uploaded."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
import soundfile as sf

from .conftest import FakeWhisper


def upload(client, data: bytes, name: str, mime: str, **form):
    return client.post("/api/recordings", files={"file": (name, data, mime)}, data=form)


def assert_16k_mono_pcm(path: Path) -> None:
    raw = path.read_bytes()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
    info = sf.info(str(path))
    assert (info.samplerate, info.channels, info.subtype) == (16_000, 1, "PCM_16")


def test_webm_upload_is_stored_as_real_wav(client, app_config, webm_bytes):
    r = upload(client, webm_bytes, "recording.wav", "audio/webm")  # browser lies about the name
    assert r.status_code == 200, r.text
    body = r.json()
    path = Path(app_config.recordings_dir) / body["filename"]
    assert_16k_mono_pcm(path)
    assert body["duration"] == pytest.approx(1.0, abs=0.1)
    assert body["size_bytes"] == path.stat().st_size


def test_44k_stereo_wav_is_converted(client, app_config, make_wav):
    r = upload(client, make_wav(duration=0.5, sr=44_100, channels=2), "a.wav", "audio/wav")
    assert r.status_code == 200
    path = Path(app_config.recordings_dir) / r.json()["filename"]
    assert_16k_mono_pcm(path)
    assert sf.info(str(path)).duration == pytest.approx(0.5, abs=0.01)


def test_list_get_delete(client, make_wav):
    rec_id = upload(client, make_wav(), "a.wav", "audio/wav").json()["id"]

    listing = client.get("/api/recordings").json()["recordings"]
    assert [r["id"] for r in listing] == [rec_id]
    assert listing[0]["duration"] == pytest.approx(1.0)

    audio = client.get(f"/api/recordings/{rec_id}/audio")
    assert audio.status_code == 200
    assert sf.info(io.BytesIO(audio.content)).samplerate == 16_000

    assert client.delete(f"/api/recordings/{rec_id}").status_code == 200
    assert client.get("/api/recordings").json()["recordings"] == []
    assert client.delete(f"/api/recordings/{rec_id}").status_code == 404


@pytest.mark.parametrize("bad_id", ["..%2Fsecret", "a.b", "x y"])
def test_invalid_ids(client, bad_id):
    assert client.get(f"/api/recordings/{bad_id}/audio").status_code in (400, 404)
    assert client.delete(f"/api/recordings/{bad_id}").status_code in (400, 404)


def test_rejects_garbage(client):
    assert upload(client, b"garbage" * 10, "a.wav", "audio/wav").status_code == 400


def test_rejects_undecodable_audio(client):
    # Valid RIFF/WAVE magic but no usable content
    assert upload(client, b"RIFF\x00\x00\x00\x00WAVEjunkjunk", "a.wav", "audio/wav").status_code == 400


# ── Names, saved results, search ────────────────────────────


@pytest.fixture
def rec_id(client, make_wav) -> str:
    return upload(client, make_wav(), "Haastattelu 3.wav", "audio/wav").json()["id"]


def test_upload_keeps_its_name_and_microphone_has_none(client, make_wav):
    assert upload(client, make_wav(), "C:\\audio\\Haastattelu 3.mp3", "audio/wav").json()["title"] == "Haastattelu 3"
    assert upload(client, make_wav(), "recording.webm", "audio/webm", source="microphone").json()["title"] is None


def test_results_are_saved(client, rec_id, fake_whisper, app_config):
    assert client.get(f"/api/recordings/{rec_id}").json()["transcription"] is None

    body = client.post(f"/api/recordings/{rec_id}/transcribe", data={"language": "fi"}).json()
    assert body["lines"] == [{"start": 0.0, "end": 1.0, "text": "hei maailma", "speaker": None}]
    body = client.post(f"/api/recordings/{rec_id}/analyze").json()
    assert body["analysis"]["features"]["duration"] == 1.0

    saved = client.get(f"/api/recordings/{rec_id}").json()
    assert saved["transcription"]["text"] == "hei maailma"
    assert saved["transcription"]["requested_language"] == "fi"
    assert saved["has_transcript"] and saved["has_analysis"]
    assert len(fake_whisper.calls) == 1  # reading never re-runs the model

    client.delete(f"/api/recordings/{rec_id}")
    assert list(Path(app_config.recordings_dir).iterdir()) == []  # no orphaned metadata


def test_search_matches_names_and_transcripts(client, rec_id, fake_whisper, make_wav):
    other = upload(client, make_wav(), "Muu.wav", "audio/wav").json()["id"]
    client.post(f"/api/recordings/{other}/transcribe")

    def ids(q: str) -> list[str]:
        return [r["id"] for r in client.get("/api/recordings", params={"q": q}).json()["recordings"]]

    assert ids("HAASTATTELU") == [rec_id]
    assert ids("Maailma") == [other]
    assert ids("puuttuu") == []


def test_rename_and_clear_title(client, rec_id):
    assert client.patch(f"/api/recordings/{rec_id}", json={"title": "  Kokous "}).json()["title"] == "Kokous"
    assert client.patch(f"/api/recordings/{rec_id}", json={"speaker_names": {"S0": "Anna", "S1": " "}}).json()[
        "speaker_names"
    ] == {"S0": "Anna"}
    body = client.get(f"/api/recordings/{rec_id}").json()
    assert (body["title"], body["speaker_names"]) == ("Kokous", {"S0": "Anna"})  # a patch leaves other fields alone
    assert client.patch(f"/api/recordings/{rec_id}", json={"title": ""}).json()["title"] is None


def test_edited_lines_can_be_saved_and_restored(client, rec_id, fake_whisper):
    client.post(f"/api/recordings/{rec_id}/transcribe")
    edited = [{"start": 0, "end": 1, "text": "Hei, maailma!", "speaker": None}]
    body = client.patch(f"/api/recordings/{rec_id}", json={"lines": edited}).json()
    assert body["lines_edited"] and body["lines"][0]["text"] == "Hei, maailma!"
    assert body["transcription"]["text"] == "hei maailma"  # the original stays
    assert client.get("/api/recordings", params={"q": "hei, maa"}).json()["recordings"]

    body = client.patch(f"/api/recordings/{rec_id}", json={"lines": None}).json()
    assert not body["lines_edited"] and body["lines"][0]["text"] == "hei maailma"


@pytest.mark.parametrize("line", [{"start": 2, "end": 1, "text": "x"}, {"start": -1, "end": 1, "text": "x"}])
def test_bad_lines_are_rejected(client, rec_id, line):
    assert client.patch(f"/api/recordings/{rec_id}", json={"lines": [line]}).status_code == 422


def test_unknown_recording_is_404(client):
    for call in (client.get, client.delete):
        assert call("/api/recordings/nope").status_code == 404
    assert client.patch("/api/recordings/nope", json={"title": "x"}).status_code == 404
    assert client.post("/api/recordings/nope/transcribe").status_code == 404


def test_result_of_a_deleted_recording_is_dropped(client, rec_id, manager, monkeypatch, app_config):
    class Deleting:
        def transcribe(self, audio, **kwargs):
            (Path(app_config.recordings_dir) / f"{rec_id}.wav").unlink()
            return FakeWhisper().transcribe(audio)

    monkeypatch.setattr(manager, "_load_stt", lambda cfg: Deleting())
    assert client.post(f"/api/recordings/{rec_id}/transcribe").status_code == 404


def test_broken_metadata_does_not_hide_the_recording(client, rec_id, app_config):
    (Path(app_config.recordings_dir) / f"{rec_id}.json").write_text("{not json", encoding="utf-8")
    assert [r["id"] for r in client.get("/api/recordings").json()["recordings"]] == [rec_id]


def test_m4a_is_recognized():
    from src.audio import validate_audio_file

    assert validate_audio_file(b"\x00\x00\x00\x20ftypM4A \x00\x00\x00\x00")
