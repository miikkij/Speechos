"""Speechos audio analysis — emotion detection and acoustic feature extraction."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Frames quieter than this (≈ −80 dBFS) are digital silence, not part of the signal's dynamics
_SILENCE_RMS = 1e-4
# Diarization windows quieter than −50 dBFS (after volume normalization) are treated as non-speech
_VOICED_RMS = 10 ** (-50 / 20)
# Resemblyzer: mean similarity of 3 s windows above which a recording has one speaker
_ONE_SPEAKER_SIMILARITY = 0.74


def _dynamic_range_db(rms: np.ndarray) -> float:
    """Loud-to-quiet spread of the audible frames (95th vs 5th percentile RMS), in dB.

    max/min over all frames is dominated by pure-silence frames (padding, gaps between turns)
    and produces meaningless values like 180 dB.
    """
    audible = rms[rms > _SILENCE_RMS]
    if audible.size < 2:
        return 0.0
    lo, hi = np.percentile(audible, [5, 95])
    return round(float(20 * np.log10(hi / lo)), 1)


def extract_audio_features(audio: np.ndarray, sr: int = 16_000) -> dict[str, Any]:
    """Extract acoustic features from audio using librosa.

    Returns pitch, energy, tempo, spectral features, and speaking rate metrics.
    """
    import librosa

    duration = len(audio) / sr

    # Pitch (F0) via pyin
    f0, voiced_flag, _ = librosa.pyin(
        audio, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=sr
    )
    f0_valid = f0[~np.isnan(f0)] if f0 is not None else np.array([])

    # RMS energy
    rms = librosa.feature.rms(y=audio)[0]

    # Tempo
    tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
    tempo_val = float(tempo) if np.isscalar(tempo) else float(tempo[0])

    # Spectral centroid — brightness
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]

    # Zero crossing rate — noisiness / consonants
    zcr = librosa.feature.zero_crossing_rate(audio)[0]

    # MFCCs — timbral features (first 13)
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    mfcc_means = mfccs.mean(axis=1).tolist()

    # Spectral rolloff
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]

    # Speaking rate estimate via onset detection
    onsets = librosa.onset.onset_detect(y=audio, sr=sr, units="time")
    syllable_rate = len(onsets) / duration if duration > 0 else 0

    return {
        "duration": round(duration, 3),
        "pitch": {
            "mean_hz": round(float(f0_valid.mean()), 1) if len(f0_valid) > 0 else None,
            "min_hz": round(float(f0_valid.min()), 1) if len(f0_valid) > 0 else None,
            "max_hz": round(float(f0_valid.max()), 1) if len(f0_valid) > 0 else None,
            "std_hz": round(float(f0_valid.std()), 1) if len(f0_valid) > 0 else None,
        },
        "energy": {
            "mean_db": round(float(20 * np.log10(rms.mean() + 1e-10)), 1),
            "max_db": round(float(20 * np.log10(rms.max() + 1e-10)), 1),
            "dynamic_range_db": _dynamic_range_db(rms),
        },
        "tempo_bpm": round(tempo_val, 1),
        "spectral": {
            "centroid_mean_hz": round(float(spectral_centroid.mean()), 1),
            "rolloff_mean_hz": round(float(rolloff.mean()), 1),
            "zero_crossing_rate": round(float(zcr.mean()), 4),
        },
        "speaking_rate": {
            "syllables_per_sec": round(syllable_rate, 2),
            "estimated_wpm": round(syllable_rate * 60 / 1.5, 0),  # rough: ~1.5 syllables/word
        },
        "mfcc_means": [round(v, 2) for v in mfcc_means],
    }


def predict_emotion(
    audio: np.ndarray, sr: int, emotion_model: Any
) -> list[dict[str, Any]]:
    """Run emotion inference on audio.

    Dispatches to the correct inference path based on model type:
    - FunASR AutoModel (emotion2vec): .generate() with file path
    - Transformers AudioClassificationPipeline: __call__ with raw audio

    Returns list of {label, score} sorted by score descending.
    """
    # Check if this is a transformers pipeline (AudioClassificationPipeline)
    model_type = type(emotion_model).__name__
    is_pipeline = hasattr(emotion_model, "task") and not hasattr(emotion_model, "generate")
    if model_type == "AudioClassificationPipeline" or is_pipeline:
        return _predict_emotion_pipeline(audio, sr, emotion_model)

    # Default: emotion2vec via FunASR
    return _predict_emotion_funasr(audio, sr, emotion_model)


def _predict_emotion_pipeline(
    audio: np.ndarray, sr: int, pipeline_model: Any
) -> list[dict[str, Any]]:
    """Run emotion prediction via transformers AudioClassificationPipeline."""
    results = pipeline_model({"raw": audio, "sampling_rate": sr})
    emotions = []
    for item in results:
        emotions.append({
            "label": item["label"],
            "score": round(float(item["score"]), 4),
        })
    emotions.sort(key=lambda x: x["score"], reverse=True)
    return emotions


def _predict_emotion_funasr(
    audio: np.ndarray, sr: int, emotion_model: Any
) -> list[dict[str, Any]]:
    """Run emotion2vec+ inference via FunASR AutoModel."""
    import tempfile

    import soundfile as sf

    # emotion2vec via FunASR expects a file path
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, audio, sr)
        tmp_path = tmp.name

    try:
        results = emotion_model.generate(
            tmp_path, granularity="utterance", extract_embedding=False
        )
    finally:
        import os
        os.unlink(tmp_path)

    if not results or len(results) == 0:
        return []

    result = results[0]
    scores = result.get("scores", [])
    labels = result.get("labels", [])

    # Clean up bilingual labels: "开心/happy" → "happy"
    LABEL_MAP = {
        "生气": "angry",
        "厌恶": "disgusted",
        "恐惧": "fearful",
        "开心": "happy",
        "中立": "neutral",
        "其他": "other",
        "难过": "sad",
        "吃惊": "surprised",
    }

    def clean_label(raw: str) -> str:
        if "/" in raw:
            return raw.split("/", 1)[1].strip()
        for cn, en in LABEL_MAP.items():
            if cn in raw:
                return en
        return raw

    emotions = []
    for label, score in zip(labels, scores):
        emotions.append({"label": clean_label(label), "score": round(float(score), 4)})
    emotions.sort(key=lambda x: x["score"], reverse=True)

    return emotions


def run_diarization(
    audio: np.ndarray, sr: int, diarization_model: Any, engine: str | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run speaker diarization.

    Dispatches on the configured engine name (falls back to sniffing the model type):
    - nemotron: NVIDIA Nemotron-3-Diarization, end-to-end (default)
    - pyannote Pipeline: end-to-end neural diarization (3.x and 4.x / community-1)
    - sortformer: NVIDIA NeMo end-to-end diarization
    - speechbrain: speaker embeddings + spectral clustering
    - resemblyzer VoiceEncoder: d-vector embeddings + spectral clustering
    """
    model_type = type(diarization_model).__name__

    if engine == "nemotron":
        return _run_diarization_nemotron(audio, sr, diarization_model)
    if engine == "pyannote" or (engine is None and hasattr(diarization_model, "instantiate")):
        return _run_diarization_pyannote(audio, sr, diarization_model)
    if engine == "sortformer" or (engine is None and hasattr(diarization_model, "diarize")):
        return _run_diarization_sortformer(audio, sr, diarization_model)
    if engine == "speechbrain" or (engine is None and model_type in ("SpeakerRecognition", "EncoderClassifier")):
        return _run_diarization_speechbrain(audio, sr, diarization_model)
    return _run_diarization_resemblyzer(audio, sr, diarization_model)


# Pauses shorter than this inside one speaker's turn do not split it; blips shorter than the second are dropped
_TURN_GAP_S = 0.3
_MIN_TURN_S = 0.1


def _run_diarization_nemotron(
    audio: np.ndarray, sr: int, loaded: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run NVIDIA Nemotron-3-Diarization. The model chunks long recordings itself."""
    import torch

    processor, model = loaded["processor"], loaded["model"]
    inputs = processor(audio, sampling_rate=sr).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        logits = model(**inputs).logits
    turns = processor.extract_speaker_dict(logits, inputs.attention_mask)[0]
    return _turns_to_segments([(t["Start"], t["End"], int(t["Speaker"])) for t in turns])


def _turns_to_segments(
    turns: list[tuple[float, float, int]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join each speaker's turns over short pauses, drop blips, and total the speaking time."""
    joined: list[list[Any]] = []
    last: dict[int, list[Any]] = {}
    for start, end, speaker in sorted(turns):
        previous = last.get(speaker)
        if previous is not None and start - previous[1] <= _TURN_GAP_S:
            previous[1] = max(previous[1], end)
            continue
        last[speaker] = [start, end, speaker]
        joined.append(last[speaker])

    segments = [
        {"speaker": f"SPEAKER_{spk}", "start": round(s, 3), "end": round(e, 3), "duration": round(e - s, 3)}
        for s, e, spk in joined
        if e - s >= _MIN_TURN_S
    ]
    totals: dict[str, float] = {}
    for seg in segments:
        totals[seg["speaker"]] = totals.get(seg["speaker"], 0.0) + seg["duration"]
    return segments, {
        "num_speakers": len(totals),
        "speakers": {spk: round(t, 3) for spk, t in sorted(totals.items())},
    }


def _run_diarization_pyannote(
    audio: np.ndarray, sr: int, pipeline: Any
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run diarization via a pyannote.audio Pipeline on an in-memory waveform."""
    import torch

    waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
    output = pipeline({"waveform": waveform, "sample_rate": sr})
    # pyannote 4 returns DiarizeOutput(.speaker_diarization); 3.x returns the Annotation
    annotation = getattr(output, "speaker_diarization", output)

    segments = []
    speaker_times: dict[str, float] = {}
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        dur = turn.end - turn.start
        segments.append({
            "speaker": speaker,
            "start": round(turn.start, 3),
            "end": round(turn.end, 3),
            "duration": round(dur, 3),
        })
        speaker_times[speaker] = speaker_times.get(speaker, 0.0) + dur

    summary = {
        "num_speakers": len(speaker_times),
        "speakers": {spk: round(t, 3) for spk, t in sorted(speaker_times.items())},
    }
    return segments, summary


def _run_diarization_sortformer(
    audio: np.ndarray, sr: int, model: Any
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run diarization via NVIDIA Sortformer (NeMo). Returns end-to-end segments.

    NeMo's `diarize()` returns, per file, a list of "start end speaker" strings.
    """
    import os
    import tempfile

    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, audio, sr)
        tmp_path = tmp.name

    try:
        predictions = model.diarize(audio=[tmp_path], batch_size=1)
    finally:
        os.unlink(tmp_path)

    # predictions is a list (per input file); each item is a list of segment strings
    file_preds = predictions[0] if predictions else []

    segments: list[dict[str, Any]] = []
    speaker_times: dict[str, float] = {}
    for entry in file_preds:
        parts = str(entry).split()
        if len(parts) < 3:
            continue
        start, end, speaker = float(parts[0]), float(parts[1]), parts[2]
        dur = end - start
        segments.append({
            "speaker": speaker,
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(dur, 3),
        })
        speaker_times[speaker] = speaker_times.get(speaker, 0.0) + dur

    summary = {
        "num_speakers": len(speaker_times),
        "speakers": {spk: round(t, 3) for spk, t in sorted(speaker_times.items())},
    }
    return segments, summary


def _run_diarization_speechbrain(
    audio: np.ndarray, sr: int, model: Any
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run speaker diarization via SpeechBrain embeddings + clustering."""
    import torch
    from sklearn.cluster import SpectralClustering
    from sklearn.metrics import silhouette_score
    from sklearn.metrics.pairwise import cosine_similarity

    duration = len(audio) / sr
    if duration < 0.5:
        return [], {"num_speakers": 0, "speakers": {}}

    # Segment into windows
    window_sec = 1.5
    hop_sec = 0.75
    window_samples = int(window_sec * sr)
    hop_samples = int(hop_sec * sr)

    chunks = []
    segments_info = []
    pos = 0
    while pos + window_samples <= len(audio):
        start_t = pos / sr
        end_t = (pos + window_samples) / sr
        chunks.append(audio[pos:pos + window_samples])
        segments_info.append((start_t, end_t))
        pos += hop_samples

    if len(chunks) < 2:
        return [
            {"speaker": "SPEAKER_0", "start": 0.0, "end": round(duration, 3), "duration": round(duration, 3)}
        ], {"num_speakers": 1, "speakers": {"SPEAKER_0": round(duration, 3)}}

    # Extract embeddings
    import numpy as np
    embeddings = []
    for chunk in chunks:
        tensor = torch.tensor(chunk).unsqueeze(0)
        emb = model.encode_batch(tensor)
        embeddings.append(emb.squeeze().cpu().numpy())
    embeddings = np.array(embeddings)

    # Same clustering logic as resemblyzer path
    sim_matrix = cosine_similarity(embeddings)
    n = len(sim_matrix)
    mask = ~np.eye(n, dtype=bool)
    mean_sim = sim_matrix[mask].mean()

    if mean_sim > 0.82:
        return [
            {"speaker": "SPEAKER_0", "start": 0.0, "end": round(duration, 3), "duration": round(duration, 3)}
        ], {"num_speakers": 1, "speakers": {"SPEAKER_0": round(duration, 3)}}

    best_n = 2
    best_score = -1
    for n_clusters in range(2, min(6, len(embeddings)) + 1):
        try:
            clustering = SpectralClustering(n_clusters=n_clusters, affinity="cosine", random_state=42, n_init=3)
            labels = clustering.fit_predict(embeddings)
            if len(set(labels)) < 2:
                continue
            score = silhouette_score(embeddings, labels, metric="cosine")
            if score > best_score:
                best_score = score
                best_n = n_clusters
        except Exception:
            continue

    clustering = SpectralClustering(n_clusters=best_n, affinity="cosine", random_state=42, n_init=10)
    labels = clustering.fit_predict(embeddings)

    merged = _merge_diarization_segments(segments_info, labels, duration)
    return merged


def _merge_diarization_segments(
    segments_info: list[tuple[float, float]], labels: Any, duration: float
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge consecutive segments with same speaker label."""
    raw_segments = []
    for (start_t, end_t), label in zip(segments_info, labels):
        speaker = f"SPEAKER_{label}"
        raw_segments.append({
            "speaker": speaker,
            "start": round(start_t, 3),
            "end": round(end_t, 3),
            "duration": round(end_t - start_t, 3),
        })

    merged = []
    for seg in raw_segments:
        if merged and merged[-1]["speaker"] == seg["speaker"]:
            merged[-1]["end"] = seg["end"]
            merged[-1]["duration"] = round(seg["end"] - merged[-1]["start"], 3)
        else:
            merged.append(dict(seg))

    speaker_times: dict[str, float] = {}
    for seg in merged:
        speaker_times[seg["speaker"]] = speaker_times.get(seg["speaker"], 0.0) + seg["duration"]

    return merged, {
        "num_speakers": len(speaker_times),
        "speakers": {spk: round(total, 3) for spk, total in sorted(speaker_times.items())},
    }


def _run_diarization_resemblyzer(
    audio: np.ndarray, sr: int, diarization_model: Any
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run speaker diarization using resemblyzer d-vector embeddings + spectral clustering."""
    import librosa
    from resemblyzer.audio import audio_norm_target_dBFS, normalize_volume
    from resemblyzer.audio import sampling_rate as encoder_sr
    from sklearn.cluster import SpectralClustering
    from sklearn.metrics import silhouette_score
    from sklearn.metrics.pairwise import cosine_similarity

    duration = len(audio) / sr
    if duration < 0.5:
        return [], {"num_speakers": 0, "speakers": {}}

    # Resemblyzer's preprocess_wav also trims long silences, which shifts every window off the
    # original timeline (segments ended up compressed into the first ~2/3 of the recording).
    # Resample + normalize only, so window times stay in the recording's own seconds.
    wav = audio.astype(np.float32)
    if sr != encoder_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=encoder_sr)
    wav = normalize_volume(wav, audio_norm_target_dBFS, increase_only=True)

    # Segment into overlapping windows
    window_sec = 1.5
    hop_sec = 0.75
    window_samples = int(window_sec * 16_000)
    hop_samples = int(hop_sec * 16_000)

    segments_info = []  # (start_time, end_time)
    chunks = []

    pos = 0
    while pos + window_samples <= len(wav):
        start_t = pos / 16_000
        end_t = (pos + window_samples) / 16_000
        chunks.append(wav[pos:pos + window_samples])
        segments_info.append((start_t, end_t))
        pos += hop_samples

    # Handle tail if significant audio remains
    if pos < len(wav) and (len(wav) - pos) > 16_000 * 0.3:
        start_t = pos / 16_000
        end_t = len(wav) / 16_000
        chunk = wav[pos:]
        if len(chunk) < 16_000:
            chunk = np.pad(chunk, (0, 16_000 - len(chunk)))
        chunks.append(chunk)
        segments_info.append((start_t, end_t))

    # Silence has no speaker: keep (near-)silent windows out of clustering, or they form a cluster of their own
    voiced = [i for i, c in enumerate(chunks) if float(np.sqrt(np.mean(np.square(c)))) > _VOICED_RMS]
    chunks = [chunks[i] for i in voiced]
    segments_info = [segments_info[i] for i in voiced]

    if len(chunks) < 2:
        return [
            {"speaker": "SPEAKER_0", "start": 0.0, "end": round(duration, 3), "duration": round(duration, 3)}
        ], {"num_speakers": 1, "speakers": {"SPEAKER_0": round(duration, 3)}}

    # Extract embeddings for all chunks
    embeddings = np.array([diarization_model.embed_utterance(c) for c in chunks])

    # One speaker or several? 1.5 s windows are too noisy to tell (one voice was split into 2–6 speakers),
    # so decide on 3 s windows. On four test clips the mean similarity was 0.79–0.89 for one speaker and
    # 0.67 for several.
    long_windows = [
        w for i in range(0, len(wav) - 48_000 + 1, 24_000)
        if float(np.sqrt(np.mean(np.square(w := wav[i:i + 48_000])))) > _VOICED_RMS
    ]
    if len(long_windows) >= 2:
        long_sim = cosine_similarity(np.array([diarization_model.embed_utterance(w) for w in long_windows]))
        one_speaker = long_sim[~np.eye(len(long_sim), dtype=bool)].mean() > _ONE_SPEAKER_SIMILARITY
    else:
        one_speaker = False

    sim_matrix = cosine_similarity(embeddings)
    # Exclude diagonal (self-similarity = 1.0)
    n = len(sim_matrix)
    mask = ~np.eye(n, dtype=bool)
    mean_sim = sim_matrix[mask].mean()

    if one_speaker or mean_sim > 0.82:
        # Single speaker — high embedding similarity across all segments
        return [
            {"speaker": "SPEAKER_0", "start": 0.0, "end": round(duration, 3), "duration": round(duration, 3)}
        ], {"num_speakers": 1, "speakers": {"SPEAKER_0": round(duration, 3)}}

    # Determine optimal number of speakers (2-6) via silhouette score
    best_n = 2
    best_score = -1
    max_speakers = min(6, len(embeddings))

    for n_clusters in range(2, max_speakers + 1):
        try:
            clustering = SpectralClustering(
                n_clusters=n_clusters, affinity="cosine", random_state=42, n_init=3
            )
            labels = clustering.fit_predict(embeddings)
            if len(set(labels)) < 2:
                continue
            score = silhouette_score(embeddings, labels, metric="cosine")
            if score > best_score:
                best_score = score
                best_n = n_clusters
        except Exception:
            continue

    # Final clustering with best n
    clustering = SpectralClustering(
        n_clusters=best_n, affinity="cosine", random_state=42, n_init=10
    )
    labels = clustering.fit_predict(embeddings)

    # Merge consecutive segments and build speaker summary
    return _merge_diarization_segments(segments_info, labels, duration)


def detect_speech(audio: np.ndarray, sr: int, vad_model: Any, engine: str = "silero") -> dict[str, Any]:
    """Voice activity detection: speech segments and speech ratio."""
    duration = len(audio) / sr if sr else 0.0
    if engine == "silero":
        import torch
        from silero_vad import get_speech_timestamps

        stamps = get_speech_timestamps(
            torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)), vad_model,
            sampling_rate=sr, return_seconds=True,
        )
        segments = [{"start": round(float(t["start"]), 3), "end": round(float(t["end"]), 3)} for t in stamps]
    elif engine == "pyannote-vad":
        import torch

        waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
        output = vad_model({"waveform": waveform, "sample_rate": sr})
        timeline = output.get_timeline().support() if hasattr(output, "get_timeline") else []
        segments = [{"start": round(seg.start, 3), "end": round(seg.end, 3)} for seg in timeline]
    else:
        raise ValueError(f"Unknown VAD engine: {engine}")

    speech_s = sum(seg["end"] - seg["start"] for seg in segments)
    return {
        "segments": segments,
        "speech_seconds": round(speech_s, 3),
        "speech_ratio": round(speech_s / duration, 3) if duration > 0 else 0.0,
    }
