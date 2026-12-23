# Changelog

All notable changes to Speechos are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **Finnish interface.** The web UI speaks Finnish (default) and English. The language of the interface and the spoken
  language are separate choices.
- **Everything is saved with the recording**: name, transcript, analysis, speaker names and edits. Opening a recording
  again does not run the models again, and search covers names and spoken words.
- **Text while you speak**: a live draft appears during recording (`/ws/transcribe`). On by default with a GPU.
- **Edit the transcript**: correct text, change the speaker of a line, delete lines, and restore the original.
- **Name the speakers and recordings.**
- **Add many files at once**; they are processed one after another.
- **Supertonic 3** text-to-speech: ten voices, 31 languages including Finnish, runs on the CPU.
  In the Finnish benchmark it gets 1.7–2.6 % of characters wrong, against 5.2 % for Piper.
- **Finnish dialect model** (GAIK-project/whisper-large-v3-fi-dialects) as a choice for Finnish speech. Finnish Whisper
  models are now downloaded and converted by the app when they are chosen.
- The Models view shows which models are already on disk and which are downloaded on first use.

### Changed

- **The default voice is Supertonic 3 (voice M5)** instead of Piper, except on computers with 4 GB of memory or less and
  no GPU. The first use downloads about 385 MB. It is slower than Piper but still faster than real time, and its model
  license (OpenRAIL-M) restricts some uses. To keep Piper, set `SPEECHOS_TTS_ENGINE=piper` and
  `SPEECHOS_TTS_MODEL=fi_FI-harri-medium`. Send `language` with API requests: without it Supertonic guesses the
  language, and Finnish numbers are not spelled out first.
- Speakers are told apart with NVIDIA Nemotron-3-Diarization (up to 8 speakers, no token needed). Resemblyzer is the
  fallback. Transcripts are split where the speaker changes, word by word.
- transformers 5, Next.js 16.5.3 and refreshed packages.
- The speaking rate is shown only when there is a transcript; the earlier estimate was far too high for Finnish.
- Finnish models are chosen by repository name in `stt_fi`.

### Fixed

- Leaving the Capture view stopped the recording and lost it. Recording now continues in every view, with a stop button
  in the header, and a recording that cannot be saved can be retried or downloaded.
- Errors are shown where they happen, with a way to try again, instead of being hidden.
- Resemblyzer found several speakers in recordings with one speaker.
- Text that Whisper invents after the speech, for example when a recording is slightly longer than 30 seconds, is left
  out.
- Mobile layout and contrast problems.

### Security

- Next.js and other web packages updated: `pnpm audit` reported 41 findings before and none after (December 2026).

### Known limitations

- With eight synthetic voices in one 98-second test clip, the default speaker model found six.
- The live draft needs a Whisper model and is less accurate than the transcript made after stopping.

## [0.1.0] - 2026-10-16

First release: a local-first speech workspace that records, transcribes, analyzes and synthesizes speech on your own
machine, with Finnish as a first-class language.

### Added

- **Web UI** with four views (Next.js 16, React 19, Tailwind 4):
  - **Capture**: record from any microphone with a live level meter, or drop in an audio file.
  - **Analyze**: recordings library with search, waveform with speaker and speech-activity lanes, a transcript that
    seeks the audio, insights (summary, emotion, speakers, pitch, speaking rate, loudness) and export to TXT, SRT
    or JSON.
  - **Synthesize**: voice cards filtered by language with benchmark notes, speed control, waveform preview and
    WAV download.
  - **Models**: hardware tier and per-category model choice with install status.
- **Finnish speech recognition** with Finnish-NLP/whisper-large-finnish-v3 for `language=fi` on GPU tiers
  (FLEURS-fi WER 6.2 % vs 7.5 % for large-v3), enabled when its CTranslate2 conversion is on disk.
- **Chatterbox-Finnish** as an optional text-to-speech engine (`--extra tts-fi`): CER 3.3 %, 0.43× real time on an
  RTX 4090 with CUDA-graph decoding, voice cloning from a Finnish reference clip.
- **Finnish text normalization** for TTS input (numbers, dates, money, clock times, phone numbers, abbreviations).
- **Finnish STT/TTS benchmark** (`api/bench/`): WER/CER/RTF on FLEURS-fi, Common Voice and VoxPopuli; TTS round-trip
  CER over several seeds, UTMOS and a blinded listening page.
- Hardware tiers with Finnish-first defaults, plus overrides through `config.yaml` and `SPEECHOS_*` variables.
- pytest suite that needs no GPU, torch or model weights, and GitHub Actions CI for the API and the web app.
- Docker images for GPU (CUDA 12.8, with pyannote and Chatterbox-Finnish) and CPU, `dev.ps1` / `dev.sh` launchers.
- MIT license.

### Changed

- Model inference and audio decoding run off the event loop with a lock per model, so the API stays responsive.
- Uploaded and recorded audio is always stored as 16 kHz mono WAV, whatever the browser sends.
- Speaker analysis uses pyannote community-1 when `HF_TOKEN` is set and its terms are accepted, and falls back to
  Resemblyzer automatically otherwise.
- Dependencies updated: PyTorch 2.11 (CUDA 12.8), FastAPI 0.143 / Starlette 1.7, NumPy 2.5, librosa 1.0.

### Fixed

- Speaker turns from Resemblyzer were compressed into the first two thirds of a recording.
- Loudness dynamic range reported values like 187 dB because of digital silence.
- The `/models` web route was excluded by `.gitignore`.
- Shell scripts are kept on LF line endings so they run on Linux and macOS.

### Known limitations

- Piper's Finnish voice garbles some short replies (for example "Ymmärrän."); Chatterbox-Finnish reads them correctly.
- Streaming transcription and synthesis over WebSocket are not available yet.
- Models stay in memory once loaded; several large models together need a 24 GB GPU.

[0.1.0]: https://github.com/miikkij/Speechos/releases/tag/v0.1.0
