"""Is a model already on this computer? Lets the UI say "downloads on first use" before a long wait."""

from __future__ import annotations

from pathlib import Path

from src import finnish_whisper

# Weights come with the Python package, or there are none
_BUNDLED = {"resemblyzer", "silero", "espeak", "none"}
# Engines whose model name is a Hugging Face repository, loaded through the shared Hugging Face cache
_HF_ENGINES = {
    "nemotron", "pyannote", "wav2vec2-ser", "hubert-ser", "wavlm-ser", "wav2small", "wav2vec2-stt", "granite-speech",
    "bark",
}


def is_downloaded(engine: str, model: str, model_dir: str | Path) -> bool | None:
    """True or False when it can be told from the disk, None when it cannot."""
    root = Path(model_dir)
    if engine in _BUNDLED:
        return True
    if engine == "faster-whisper":
        if spec := finnish_whisper.MODELS.get(model):
            return finnish_whisper.find_converted(spec, root) is not None
        return _in_hf_cache(_whisper_repo(model), "model.bin", root / "whisper")
    if engine == "piper":
        return (root / "piper" / f"{model}.onnx").is_file()
    if engine == "vosk":
        return (root / "vosk" / model).is_dir()
    if engine == "supertonic":
        return (root / model / "onnx" / "vector_estimator.onnx").is_file()
    if engine == "chatterbox-fi":
        return (root / "chatterbox-finnish" / "models").is_dir()
    if engine == "kokoro":
        return _in_hf_cache("hexgrad/Kokoro-82M", "config.json")
    if engine == "emotion2vec":
        cache = Path.home() / ".cache" / "modelscope" / "hub"
        return any((base / model / "model.pt").is_file() for base in (cache / "models", cache))
    if engine in _HF_ENGINES:
        return _in_hf_cache(model, "config.json") or _in_hf_cache(model, "config.yaml")
    return None


def _whisper_repo(model: str) -> str:
    if "/" in model:
        return model
    try:
        from faster_whisper.utils import _MODELS

        return _MODELS.get(model, model)
    except ImportError:
        return model


def _in_hf_cache(repo: str, filename: str, cache_dir: Path | None = None) -> bool | None:
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache(repo, filename, cache_dir=cache_dir), str)
    except (ImportError, ValueError):  # ValueError: not a repository name, e.g. a local folder
        return None
