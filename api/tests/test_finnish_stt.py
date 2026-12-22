"""Finnish requests use the Finnish Whisper (stt_fi) when it is on disk; other languages keep large-v3."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

from src import finnish_whisper
from src.config import ModelConfig, load_config
from src.models import ModelManager

from .conftest import FakeWhisper


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for key in list(os.environ):
        if key.startswith("SPEECHOS_") or key == "HF_TOKEN":
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    # Never pick up a real converted model from the developer's checkout
    monkeypatch.setattr(finnish_whisper, "_REPO_ROOT", tmp_path / "repo")
    model_dir = tmp_path / "models"
    monkeypatch.setenv("SPEECHOS_MODEL_DIR", str(model_dir))
    return model_dir


def install_finnish_whisper(model_dir: Path) -> Path:
    path = model_dir / "whisper-ct2" / finnish_whisper.STANDARD.folder
    path.mkdir(parents=True)
    (path / "model.bin").write_bytes(b"\0")
    return path


def test_enabled_on_large_v3_gpu_tier_when_model_exists(clean_env, monkeypatch):
    path = install_finnish_whisper(clean_env)
    monkeypatch.setenv("SPEECHOS_TIER", "gpu-24gb")

    cfg = load_config()

    assert cfg.stt_fi == ModelConfig(
        engine="faster-whisper", model=finnish_whisper.STANDARD.repo, device="cuda", compute_type="float16"
    )
    assert finnish_whisper.ensure_converted(finnish_whisper.STANDARD, clean_env) == path
    assert cfg.stt is not None and cfg.stt.model == "large-v3"  # the default stays multilingual


def test_follows_tier_compute_type(clean_env, monkeypatch):
    install_finnish_whisper(clean_env)
    monkeypatch.setenv("SPEECHOS_TIER", "gpu-12gb")

    cfg = load_config()

    assert cfg.stt_fi is not None and cfg.stt_fi.compute_type == "int8_float16"


def test_not_enabled_without_the_model(clean_env, monkeypatch):
    monkeypatch.setenv("SPEECHOS_TIER", "gpu-24gb")
    assert load_config().stt_fi is None


@pytest.mark.parametrize("tier", ["cpu-32gb", "gpu-8gb"])
def test_not_enabled_on_tiers_without_large_v3_on_gpu(clean_env, monkeypatch, tier):
    install_finnish_whisper(clean_env)
    monkeypatch.setenv("SPEECHOS_TIER", tier)
    assert load_config().stt_fi is None


def test_env_can_disable_it(clean_env, monkeypatch):
    install_finnish_whisper(clean_env)
    monkeypatch.setenv("SPEECHOS_TIER", "gpu-24gb")
    monkeypatch.setenv("SPEECHOS_STT_FI_ENGINE", "none")
    assert load_config().stt_fi is None


@pytest.mark.parametrize(("language", "slot"), [("fi", "stt_fi"), ("fi-FI", "stt_fi"), ("en", "stt"), (None, "stt")])
def test_resolve_routes_finnish_only(manager: ModelManager, language, slot):
    manager.config.stt_fi = ModelConfig(engine="faster-whisper", model="/models/fi-ct2", device="cpu")
    key, cfg = manager.resolve("stt", language)
    assert key == slot
    assert cfg.model == ("/models/fi-ct2" if slot == "stt_fi" else "tiny")


def test_transcribe_uses_finnish_model_for_fi(client, manager: ModelManager, monkeypatch, wav_bytes):
    multilingual, finnish = FakeWhisper("hello world"), FakeWhisper("hei maailma")
    manager.config.stt_fi = ModelConfig(engine="faster-whisper", model="/models/fi-ct2", device="cpu")
    monkeypatch.setattr(manager, "_load_stt", lambda cfg: finnish if cfg.model == "/models/fi-ct2" else multilingual)

    def post(language: str) -> str:
        files = {"file": ("a.wav", wav_bytes, "audio/wav")}
        r = client.post("/api/transcribe", files=files, data={"language": language})
        assert r.status_code == 200, r.text
        return r.json()["text"]

    assert post("fi") == "hei maailma"
    assert post("en") == "hello world"
    assert post("auto") == "hello world"


def fake_conversion(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, fail: bool = False) -> list[dict]:
    """Stand-ins for the download (transformers 5 layout) and the CTranslate2 converter."""
    downloads: list[dict] = []

    def snapshot_download(repo: str, *, local_dir: Path, **kwargs) -> str:
        downloads.append({"repo": repo, **kwargs})
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "processor_config.json").write_text('{"feature_extractor": {"feature_size": 128}}')
        return str(local_dir)

    class Converter:
        def __init__(self, source: str, **_kwargs) -> None: ...

        def convert(self, output_dir: str, quantization: str) -> None:
            Path(output_dir).mkdir()
            if fail:
                raise RuntimeError("out of memory")
            for name in ("model.bin", "config.json", "tokenizer.json"):
                (Path(output_dir) / name).write_text("{}")

    hub, converters = types.ModuleType("huggingface_hub"), types.ModuleType("ctranslate2.converters")
    hub.snapshot_download = snapshot_download
    converters.TransformersConverter = Converter
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "ctranslate2", types.ModuleType("ctranslate2"))
    monkeypatch.setitem(sys.modules, "ctranslate2.converters", converters)
    return downloads


def test_dialect_model_is_converted_once(clean_env, monkeypatch, tmp_path):
    downloads = fake_conversion(monkeypatch, tmp_path)

    path = finnish_whisper.ensure_converted(finnish_whisper.DIALECTS, clean_env)
    assert finnish_whisper.ensure_converted(finnish_whisper.DIALECTS, clean_env) == path

    assert [(d["repo"], d["revision"]) for d in downloads] == [
        (finnish_whisper.DIALECTS.repo, finnish_whisper.DIALECTS.revision)
    ]
    assert json.loads((path / "preprocessor_config.json").read_text()) == {"feature_size": 128}
    assert [p.name for p in path.parent.iterdir()] == [path.name]  # download and work folders are gone


def test_failed_conversion_leaves_no_half_model(clean_env, monkeypatch, tmp_path):
    fake_conversion(monkeypatch, tmp_path, fail=True)
    with pytest.raises(RuntimeError, match="out of memory"):
        finnish_whisper.ensure_converted(finnish_whisper.DIALECTS, clean_env)
    assert finnish_whisper.find_converted(finnish_whisper.DIALECTS, clean_env) is None
