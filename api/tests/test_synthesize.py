"""/api/synthesize: language routing, Piper speed, unsupported-language errors."""

from __future__ import annotations

import io
import sys
import types
from dataclasses import replace

import pytest
import soundfile as sf

from src.config import ModelConfig


def synth(client, **body):
    return client.post("/api/synthesize", json={"text": "Hyvää huomenta", **body})


def test_finnish_default_voice(client, piper_voices):
    r = synth(client, language="fi")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "audio/wav"
    assert r.headers["x-tts-model"] == "fi_FI-harri-medium"
    info = sf.info(io.BytesIO(r.content))
    assert (info.channels, info.samplerate, info.subtype) == (1, 22050, "PCM_16")
    assert list(piper_voices) == ["fi_FI-harri-medium"]


def test_english_request_on_finnish_voice_switches_voice(client, piper_voices, manager):
    r = synth(client, text="Good morning", language="en")
    assert r.status_code == 200, r.text
    assert r.headers["x-tts-model"] == "en_US-lessac-medium"
    assert "tts:piper:en_US-lessac-medium" in manager.loaded_models


def test_finnish_request_on_english_voice_uses_harri(client, piper_voices, app_config):
    app_config.tts = ModelConfig(engine="piper", model="en_US-lessac-medium")
    r = synth(client, language="fi")
    assert r.status_code == 200, r.text
    assert r.headers["x-tts-model"] == "fi_FI-harri-medium"
    assert piper_voices["fi_FI-harri-medium"].calls[0]["text"] == "Hyvää huomenta"


def test_no_language_uses_configured_voice(client, piper_voices, app_config):
    app_config.tts = ModelConfig(engine="piper", model="en_US-lessac-medium")
    assert synth(client).headers["x-tts-model"] == "en_US-lessac-medium"


@pytest.mark.parametrize(("speed", "length_scale"), [(1.0, 1.0), (2.0, 0.5), (0.5, 2.0)])
def test_piper_speed_maps_to_length_scale(client, piper_voices, speed, length_scale):
    assert synth(client, speed=speed).status_code == 200
    cfg = piper_voices["fi_FI-harri-medium"].calls[0]["syn_config"]
    assert cfg.length_scale == pytest.approx(length_scale)


@pytest.mark.parametrize("speed", [0, 0.1, 10])
def test_speed_out_of_range(client, piper_voices, speed):
    assert synth(client, speed=speed).status_code == 422


def test_unsupported_piper_language(client, piper_voices):
    r = synth(client, language="xh")
    assert r.status_code == 400
    assert "No Piper voice" in r.json()["detail"]


def test_kokoro_finnish_is_a_clear_error(client, app_config, manager, monkeypatch):
    app_config.tts = ModelConfig(engine="kokoro", model="default")
    monkeypatch.setattr(manager, "_load_tts", lambda cfg: pytest.fail("must not load"))
    r = synth(client, language="fi")
    assert r.status_code == 400
    assert "Kokoro does not support language 'fi'" in r.json()["detail"]
    assert "Piper" in r.json()["detail"]


def test_kokoro_language_variants(manager, app_config):
    app_config.tts = ModelConfig(engine="kokoro", model="default")
    assert manager.resolve("tts", None) == ("tts", replace(app_config.tts, language="a"))
    key, cfg = manager.resolve("tts", "fr")
    assert key == "tts:kokoro:f" and cfg.language == "f"


def test_kitten_rejects_finnish(client, app_config):
    app_config.tts = ModelConfig(engine="kitten", model="KittenML/kitten-tts-nano-0.8-fp32")
    r = synth(client, language="fi")
    assert r.status_code == 400
    assert "only supports English" in r.json()["detail"]


def test_chatterbox_multilingual_gets_language_id(client, app_config, manager, monkeypatch):
    calls = []

    class FakeTensor:
        def squeeze(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            import numpy as np

            return np.zeros(2400, dtype=np.float32)

    class FakeChatterbox:
        def generate(self, text, **kwargs):
            calls.append(kwargs)
            return FakeTensor()

    app_config.tts = ModelConfig(engine="chatterbox", model="multilingual")
    monkeypatch.setattr(
        manager, "_load_tts", lambda cfg: {"model": FakeChatterbox(), "multilingual": True, "sr": 24000}
    )
    assert synth(client, language="fi").status_code == 200
    assert calls == [{"language_id": "fi"}]


def test_slots(client, piper_voices, app_config):
    r = synth(client, slot="fast")
    assert r.status_code == 400  # tts_fast not configured
    app_config.tts_fast = ModelConfig(engine="piper", model="fi_FI-harri-low")
    r = synth(client, slot="fast")
    assert r.status_code == 200
    assert r.headers["x-tts-model"] == "fi_FI-harri-low"


def test_empty_text(client, piper_voices):
    assert synth(client, text="   ").status_code == 400


def test_docker_engine_is_proxied(client, app_config, monkeypatch):
    import src.routers.synthesize as synth_mod

    seen = {}

    async def fake_docker(engine, text, voice, language):
        seen.update(engine=engine, text=text, language=language)
        buf = io.BytesIO()
        sf.write(buf, [0.0] * 100, 24000, format="WAV")
        return buf.getvalue()

    monkeypatch.setattr(synth_mod, "docker_synthesize", fake_docker)
    app_config.tts = ModelConfig(engine="xtts", model="xtts_v2")
    r = synth(client, language="fi")
    assert r.status_code == 200
    assert seen == {"engine": "xtts", "text": "Hyvää huomenta", "language": "fi"}


class FakeSupertonic:
    sample_rate = 44_100
    voice_style_names = ["F1", "M1", "M5"]

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.model = self
        self.text_processor = self

    def validate_text(self, text: str) -> tuple[bool, list[str]]:
        bad = sorted({c for c in text if ord(c) > 0xFFFF})
        return not bad, bad

    def get_voice_style(self, name: str) -> str:
        return name

    def synthesize(self, text: str, **kwargs):
        import numpy as np

        self.calls.append((text, kwargs))
        return np.zeros((1, 4410), dtype=np.float32), np.array([0.1])


@pytest.fixture
def supertonic(app_config, manager, monkeypatch) -> FakeSupertonic:
    config = types.ModuleType("supertonic.config")
    config.AVAILABLE_LANGUAGES = ["en", "fi", "na"]
    config.DEFAULT_SPEED, config.MIN_SPEED, config.MAX_SPEED = 1.05, 0.7, 2.0
    monkeypatch.setitem(sys.modules, "supertonic", types.ModuleType("supertonic"))
    monkeypatch.setitem(sys.modules, "supertonic.config", config)
    fake = FakeSupertonic()
    app_config.tts = ModelConfig(engine="supertonic", model="supertonic-3")
    monkeypatch.setattr(manager, "_load_tts", lambda cfg: fake)
    return fake


def test_supertonic_voice_language_and_speed(client, supertonic):
    assert synth(client, text="Hei 👋 maailma", language="fi", voice="M1", speed=4).status_code == 200

    text, kwargs = supertonic.calls[0]
    assert "👋" not in text and "maailma" in text  # one emoji must not stop the whole text
    assert kwargs == {"voice_style": "M1", "lang": "fi", "speed": 2.0}


def test_supertonic_default_voice_is_the_first_choice_in_the_ui(client, supertonic):
    synth(client, text="Hei", language="fi")
    options = client.get("/api/system/model-options").json()["options"]["tts"]
    voices = next(o for o in options if o["engine"] == "supertonic")["voices"]
    assert supertonic.calls[0][1]["voice_style"] == voices[0] == "M5"


def test_supertonic_spells_out_finnish_numbers_only(client, supertonic):
    synth(client, text="Hinta on 25 euroa.", language="fi")
    synth(client, text="It costs 25 euros.", language="en")
    assert [text for text, _ in supertonic.calls] == ["Hinta on kaksikymmentäviisi euroa.", "It costs 25 euros."]


def test_supertonic_clear_errors(client, supertonic):
    assert "cannot speak 'xh'" in synth(client, language="xh").json()["detail"]
    assert "Unknown Supertonic voice" in synth(client, voice="nobody").json()["detail"]
    assert synth(client, text="👋").status_code == 400
    assert supertonic.calls == []


def test_supertonic_loads_with_few_threads(manager, monkeypatch):
    """The package takes every core by default, which is no faster and stalls everything else."""
    module = types.ModuleType("supertonic")
    module.TTS = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "supertonic", module)
    loaded = manager._load_tts(ModelConfig(engine="supertonic", model="supertonic-3"))
    assert loaded["model"] == "supertonic-3" and loaded["model_dir"].name == "supertonic-3"
    assert 1 <= loaded["intra_op_num_threads"] <= 4
