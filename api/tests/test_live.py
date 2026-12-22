"""Live transcription: settling words in src/live.py and the /ws/transcribe socket."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from src.config import ModelConfig
from src.live import MAX_WINDOW_S, SAMPLE_RATE, LiveTranscript, Update, Word

SENTENCE = [f" sana{i}" for i in range(200)]


class Speaker:
    """Pretends to recognize one word per second. The audio itself carries the time, so trimming is tested too."""

    def __init__(self) -> None:
        self.windows: list[float] = []

    def audio(self, start: int, seconds: float) -> np.ndarray:
        return (start * SAMPLE_RATE + np.arange(int(seconds * SAMPLE_RATE))).astype(np.float32)

    def __call__(self, audio: np.ndarray, _context: str) -> list[Word]:
        self.windows.append(len(audio) / SAMPLE_RATE)
        first = audio[0] / SAMPLE_RATE
        last = first + len(audio) / SAMPLE_RATE
        heard = [i for i in range(200) if first <= i + 0.1 and i + 0.5 < last]
        return [Word(i + 0.1 - first, i + 0.9 - first, SENTENCE[i]) for i in heard]


def test_words_settle_when_two_steps_agree():
    speaker, live = Speaker(), LiveTranscript()
    live.add(speaker.audio(0, 2))
    assert live.step(speaker) == Update("", " sana0 sana1")
    live.add(speaker.audio(2, 1))
    update = live.step(speaker)
    assert (update.committed, update.partial) == (" sana0 sana1", " sana2")


def test_punctuation_changes_do_not_block_settling():
    live = LiveTranscript()
    live.add(np.zeros(SAMPLE_RATE, dtype=np.float32))
    live.step(lambda *_: [Word(0.1, 0.5, " Hei")])
    assert live.step(lambda *_: [Word(0.1, 0.5, " hei,")]).committed == " hei,"


def test_long_speech_has_no_gaps_or_repeats_and_a_bounded_window():
    speaker, live = Speaker(), LiveTranscript()
    for second in range(100):
        live.add(speaker.audio(second, 1))
        live.step(speaker)
    live.step(speaker, final=True)
    assert live.text == "".join(SENTENCE[:100])
    assert max(speaker.windows) < 16


def test_slow_computer_catches_up():
    speaker, live = Speaker(), LiveTranscript()
    live.add(speaker.audio(0, 90))  # arrived during one slow step
    live.step(speaker)
    live.step(speaker, final=True)
    assert live.text == "".join(SENTENCE[:90])
    assert max(speaker.windows) <= MAX_WINDOW_S


def test_silence_is_dropped():
    live = LiveTranscript()
    for _ in range(60):
        live.add(np.zeros(SAMPLE_RATE, dtype=np.float32))
        live.step(lambda *_: [])
    assert live.seconds_waiting < 6


# ── Socket ──────────────────────────────────────────────────


class FakeLiveWhisper:
    def __init__(self) -> None:
        self.languages: list[str | None] = []

    def transcribe(self, audio, **kwargs):
        self.languages.append(kwargs["language"])
        words = [SimpleNamespace(start=0.1, end=0.6, word=" hei"), SimpleNamespace(start=0.7, end=0.9, word=" maailma")]
        return iter([SimpleNamespace(words=words)]), SimpleNamespace(language="fi", language_probability=1.0)


def read_until_done(ws) -> list[dict]:
    messages = []
    while not messages or messages[-1]["type"] == "text":
        messages.append(ws.receive_json())
    return messages


def test_socket_streams_text(client, manager, monkeypatch):
    fake = FakeLiveWhisper()
    monkeypatch.setattr(manager, "_load_stt", lambda cfg: fake)
    with client.websocket_connect("/ws/transcribe?language=fi") as ws:
        ws.send_bytes(np.zeros(SAMPLE_RATE, dtype="<i2").tobytes())
        assert ws.receive_json() == {"type": "text", "committed": "", "partial": " hei maailma"}
        ws.send_text("stop")
        messages = read_until_done(ws)
    assert "".join(m.get("committed", "") for m in messages) == " hei maailma"
    assert messages[-1] == {"type": "done"}
    assert set(fake.languages) == {"fi"}


def test_socket_explains_unsupported_engine(client, app_config):
    app_config.stt = ModelConfig(engine="vosk", model="x")
    with client.websocket_connect("/ws/transcribe") as ws:
        message = ws.receive_json()
    assert message["type"] == "error" and "Whisper" in message["message"]


def test_socket_reports_a_failing_model(client, manager, monkeypatch):
    def fail(_cfg):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(manager, "_load_stt", fail)
    with client.websocket_connect("/ws/transcribe") as ws:
        ws.send_bytes(np.zeros(SAMPLE_RATE, dtype="<i2").tobytes())
        assert ws.receive_json()["type"] == "error"


@pytest.mark.parametrize(
    ("origin", "allowed"),
    [("https://evil.example", False), ("http://localhost:36301", True), ("http://testserver", True)],
)
def test_other_websites_cannot_listen_in(client, fake_whisper, origin, allowed):
    if allowed:
        with client.websocket_connect("/ws/transcribe", headers={"origin": origin}) as ws:
            ws.send_text("stop")
            assert read_until_done(ws)[-1]["type"] == "done"
    else:
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(
            "/ws/transcribe", headers={"origin": origin}
        ):
            pass
