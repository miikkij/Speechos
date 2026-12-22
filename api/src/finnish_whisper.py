"""Finnish Whisper models that are published as transformers weights.

faster-whisper needs them in CTranslate2 format, so they are downloaded and converted once, on first use, to
``<model_dir>/whisper-ct2/<folder>``. The download and conversion take a few minutes and about 3 GB each.
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REQUIRED_FILES = ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json")


@dataclass(frozen=True)
class FinnishWhisper:
    repo: str
    revision: str
    folder: str


# FLEURS-fi n=300: WER 6.2 % vs 7.5 % for large-v3 at the same speed (api/bench/README.md)
STANDARD = FinnishWhisper(
    "Finnish-NLP/whisper-large-finnish-v3",
    "b23deb0b3855c829ffe04cb1c6709757ff16d49c",
    "whisper-large-finnish-v3-ct2-f16",
)
# Trained on dialect interviews. This is the "timestamps" branch: the main branch writes no timestamps, and the
# transcript view needs them.
DIALECTS = FinnishWhisper(
    "GAIK-project/whisper-large-v3-fi-dialects",
    "2474141660438de4fa97dcab004bc41ed2986d68",
    "whisper-large-v3-fi-dialects-ts-ct2-f16",
)
MODELS: dict[str, FinnishWhisper] = {m.repo: m for m in (STANDARD, DIALECTS)}


def find_converted(spec: FinnishWhisper, model_dir: str | Path) -> Path | None:
    """The converted model in the API's model folder or in the repository's models/ folder."""
    for root in (Path(model_dir), _REPO_ROOT / "models"):
        path = root / "whisper-ct2" / spec.folder
        if (path / "model.bin").is_file():
            return path
    return None


def ensure_converted(spec: FinnishWhisper, model_dir: str | Path) -> Path:
    """Return the converted model, downloading and converting it when it is missing (blocking)."""
    if found := find_converted(spec, model_dir):
        return found

    from ctranslate2.converters import TransformersConverter
    from huggingface_hub import snapshot_download

    target = Path(model_dir) / "whisper-ct2" / spec.folder
    target.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading and converting %s (first use, about 3 GB) …", spec.repo)
    # Kept if the download is interrupted (it resumes next time), deleted after the conversion to free 3 GB
    downloads = target.parent / f".{spec.folder}-download"
    source = Path(
        snapshot_download(
            spec.repo,
            revision=spec.revision,
            allow_patterns=["*.json", "*.txt", "*.safetensors"],
            local_dir=downloads,
        )
    )
    # Convert next to the target and rename at the end: an interrupted run never leaves a half model behind
    work = Path(tempfile.mkdtemp(prefix=f".{spec.folder}-", dir=target.parent))
    try:
        out = work / "model"
        converter = TransformersConverter(str(source), copy_files=["tokenizer.json"], load_as_float16=True)
        converter.convert(str(out), quantization="float16")
        _write_feature_settings(source, out)
        missing = [name for name in _REQUIRED_FILES if not (out / name).is_file()]
        if missing:
            raise RuntimeError(f"Converting {spec.repo} left out {', '.join(missing)}")
        (out / "CONVERSION.txt").write_text(
            f"Source: {spec.repo} @ {spec.revision}\nConverted to CTranslate2 float16 by src/finnish_whisper.py\n",
            encoding="utf-8",
        )
        out.rename(target)
        shutil.rmtree(downloads, ignore_errors=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return target


def _write_feature_settings(source: Path, out: Path) -> None:
    """faster-whisper reads the 128 mel bands from preprocessor_config.json; transformers 5 saves these settings
    inside processor_config.json instead."""
    old_style = source / "preprocessor_config.json"
    if old_style.is_file():
        shutil.copyfile(old_style, out / "preprocessor_config.json")
        return
    settings = json.loads((source / "processor_config.json").read_text(encoding="utf-8"))["feature_extractor"]
    (out / "preprocessor_config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
