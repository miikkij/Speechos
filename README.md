# Speechos

Local-first speech analysis and synthesis. Record or upload speech, get a transcript with speakers, emotion and voice
features, and turn text back into speech — all on your own machine, with no cloud calls. The interface
speaks Finnish and English; speech can be Finnish, English or detected automatically.

![Analyze view: waveform with speaker and speech lanes, transcript with speakers, and insights](docs/images/analyze.png)

## Features

| View | What it does |
|---|---|
| **Capture** | Record from any microphone and see the text while you speak, or drop in many audio files at once (WAV, MP3, FLAC, OGG, M4A, WebM). Recording continues while you visit other views, and a recording that could not be saved can be retried or downloaded. |
| **Analyze** | Waveform with speaker and speech-activity lanes, a transcript you can click to jump in the audio and correct in place, speakers you can name, and insights: summary, emotion, pitch, speaking rate and loudness. Everything is saved with the recording and searchable. Export to TXT, SRT, JSON or WAV. |
| **Synthesize** | Text to speech with voices filtered by language, speed control, waveform preview and WAV download. Finnish voices carry quality notes from the benchmark. |
| **Models** | Hardware tier and per-category model choice (speech-to-text, text-to-speech, emotion, speakers, voice activity) that shows what is installed and what still has to be downloaded. |

<table>
  <tr>
    <td width="50%"><img src="docs/images/capture.png" alt="Capture view with record button, level meter, microphone and language pickers"></td>
    <td width="50%"><img src="docs/images/synthesize.png" alt="Synthesize view with text, generated audio and Finnish voice cards"></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/images/models.png" alt="Models view with hardware tier and model choices per category"></td>
    <td width="50%" align="center"><img src="docs/images/analyze-mobile.png" alt="Analyze view on a phone" width="260"></td>
  </tr>
</table>

The screenshots use synthetic demo recordings.

## Quick start

### Prerequisites

- **Node.js** 22+ and **pnpm** (`npm install -g pnpm`)
- **Python** 3.11–3.13 and **uv** ([install guide](https://docs.astral.sh/uv/getting-started/installation/))
- Optional: an NVIDIA GPU with CUDA 12.8 drivers. Everything also runs on CPU, with smaller models.
- FFmpeg is not needed: non-WAV input is decoded with PyAV.

### 1. Install

```bash
cd web && pnpm install && cd ..
cd api && uv sync --extra gpu && cd ..   # --extra gpu adds pyannote (optional) and ModelScope; omit on CPU-only machines
cp .env.example .env                       # optional: HF_TOKEN for gated models such as pyannote
```

### 2. Run

```powershell
.\dev.ps1            # Windows: API + web, Ctrl+C stops both process trees
```

```bash
./dev.sh             # Linux / WSL2 / macOS: same, with --api or --web for one of them
```

```bash
pnpm dev:api         # API only  (cd api && uv run python -m src)
pnpm dev:web         # web only
```

- Web UI: [http://localhost:36301](http://localhost:36301)
- API: [http://localhost:36300](http://localhost:36300) (interactive docs at `/docs`)

The header shows whether the API is online and which hardware tier it picked. Pick the
language of the interface there; the spoken language is chosen where you record, transcribe or write.

## Finnish speech quality

Speechos ships a Finnish benchmark (`api/bench/`) that drives its defaults. Results from October and December 2026 on
an RTX 4090:

| Speech to text (FLEURS-fi, 300 clips) | WER | CER | Real-time factor |
|---|---:|---:|---:|
| [Finnish-NLP/whisper-large-finnish-v3](https://huggingface.co/Finnish-NLP/whisper-large-finnish-v3) (CTranslate2) | **6.2 %** | 1.43 % | 0.044 |
| faster-whisper large-v3 (default) | 7.5 % | 1.53 % | 0.044 |
| faster-whisper large-v3-turbo | 8.1 % | 1.65 % | 0.018 |
| [GAIK-project/whisper-large-v3-fi-dialects](https://huggingface.co/GAIK-project/whisper-large-v3-fi-dialects) (optional) | 7.7 % | 1.72 % | like large-v3 |

| Finnish dialects (SKN interviews, 300 clips) | WER | CER |
|---|---:|---:|
| GAIK-project/whisper-large-v3-fi-dialects | **21.8 %** | 9.0 % |
| faster-whisper large-v3 | 38.9 % | 18.4 % |
| Finnish-NLP/whisper-large-finnish-v3 | 53.7 % | 19.4 % |

The dialect model was trained on the same interview collection, but not on these municipalities. The reference
transcripts are in standard Finnish, and so is what the dialect model writes. The default model writes dialect more as
it is spoken ("sit", "semmoset"), which counts as errors here.

| Text to speech (round trip, 38 sentences × 3 seeds) | CER | Real-time factor | Notes |
|---|---:|---:|---|
| Piper `fi_FI-harri-medium` | 4.65 % ± 1.33 | 0.036 | Fastest, runs on CPU; garbles some short replies (e.g. "Ymmärrän.") |
| [Supertonic 3](https://huggingface.co/Supertone/supertonic-3), ten voices (default: M5, 1.7 %) | 1.7–2.6 % | about 0.25 | Clearest in the benchmark, also in short replies; runs on CPU |
| Chatterbox-Finnish + Finnish reference voice (CUDA graph) | 3.29 % ± 0.26 | 0.43 | Most natural local voice; optional engine, ~4.4 GB VRAM |
| eSpeak-NG Finnish | 9.94 % | 0.02 | Robotic fallback |

Supertonic was measured in December; Piper scored 5.24 % in the same run. Its speed is from a few sentences on an idle
desktop computer (Core i9-13900KF).

**Finnish Whisper.** On GPU tiers that run large-v3, requests with `language=fi` use whisper-large-finnish-v3
automatically once it is on disk; other languages keep large-v3. To get it, choose it under Models → Finnish speech to
text: the app downloads about 3 GB and converts it for faster-whisper on first use. The same list has a model for
Finnish dialects.

Turn it off with `SPEECHOS_STT_FI_ENGINE=none`, or point `stt_fi` in `config.yaml` at another model.

**Chatterbox-Finnish.** Install with `uv sync --extra tts-fi` and pick it under Models → Text to speech or in the
Synthesize view. It downloads about 4 GB on first use, clones a voice from a Finnish reference clip, and reads numbers,
dates and abbreviations through a Finnish text normalizer (also used in front of Supertonic and Piper).

Full method, all engines and how to reproduce: [api/bench/README.md](api/bench/README.md).

```bash
cd api && uv sync --extra bench
uv run python bench/stt_fi.py --models large-v3 --datasets fleurs --n 100
uv run python bench/tts_fi.py --engines piper-fi espeak-fi
```

## Hardware tiers

The API detects GPU, VRAM and RAM and picks models per tier:

| Tier | Speech to text | Emotion | Speakers |
|---|---|---|---|
| `cpu-2gb`, `cpu-4gb` | Whisper tiny (int8) | — | — |
| `cpu-8gb` … `cpu-32gb` | Whisper base … medium (int8) | — | Nemotron 3 (CPU) |
| `gpu-4gb` | Whisper small (fp16) | — | Nemotron 3 |
| `gpu-8gb` | Whisper turbo | emotion2vec+ base | Nemotron 3 |
| `gpu-12gb` | Whisper large-v3 (int8/fp16) | emotion2vec+ base | Nemotron 3 |
| `gpu-24gb`, `gpu-32gb` | Whisper large-v3 (fp16) | emotion2vec+ large | Nemotron 3 |

`hybrid-*-gpu` tiers (GPU plus at least 8 GB RAM) use the same models as the matching `gpu-*` tier. Text to speech is
Supertonic 3 (about 385 MB, 0.5 GB of memory), and Piper on `cpu-2gb` and `cpu-4gb`. Speakers are told apart with
[Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (up to 8 speakers, about 400 MB, no
token needed); if it cannot be downloaded, Resemblyzer takes over automatically.

Overrides:

```bash
SPEECHOS_TIER=gpu-12gb pnpm dev:api       # force a tier
SPEECHOS_COMPUTE_MODE=cpu pnpm dev:api    # ignore the GPU
SPEECHOS_STT_MODEL=large-v3 pnpm dev:api  # override one model
cp config.example.yaml config.yaml        # or use a config file
```

All tiers and overrides: [docs/architecture/HARDWARE-TIERS.md](docs/architecture/HARDWARE-TIERS.md).

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/api/transcribe` | Audio (+ optional `language`, e.g. `fi`) → transcript with segments |
| `POST` | `/api/synthesize` | `{text, language?, speed?, voice?}` → WAV |
| `POST` | `/api/analyze` | Audio → features, emotion, speakers, speech activity |
| `GET` | `/api/recordings` | List saved recordings (`?q=` searches names and transcripts) |
| `POST` | `/api/recordings` | Upload a recording (stored as 16 kHz mono WAV) |
| `GET` / `PATCH` | `/api/recordings/:id` | Saved results / change the name, speaker names or transcript lines |
| `POST` | `/api/recordings/:id/transcribe`, `…/analyze` | Run and save a transcript or an analysis |
| `GET` | `/api/recordings/:id/audio` | Download a recording |
| `DELETE` | `/api/recordings/:id` | Delete a recording |
| `WS` | `/ws/transcribe` | Text while speaking, from 16 kHz PCM |
| `GET` | `/api/system/info` | Hardware profile, tier, loaded models |
| `GET` | `/api/system/model-options` | Selectable models per category |
| `POST` | `/api/system/switch-model` | Switch a model at runtime |

Full reference: [docs/architecture/ARCHITECTURE.md](docs/architecture/ARCHITECTURE.md).

## Development

```bash
cd api
uv sync --extra dev
uv run pytest                    # unit tests: no GPU, no model downloads
uv run pytest -m models          # real-model smoke tests (downloads weights)
uv run ruff check src tests

cd ../web
pnpm lint && pnpm typecheck && pnpm build
```

CI (`.github/workflows/ci.yml`) runs the API tests and lint on Python 3.12 without torch, and lint, typecheck and
build for the web app on Node 22.

```
speechos/
├── api/                 FastAPI backend (uv)
│   ├── src/             server, config/tiers, model manager, audio, analysis, routers
│   ├── tests/           pytest suite
│   └── bench/           Finnish STT/TTS benchmark
├── web/                 Next.js frontend (pnpm)
│   └── src/app/         capture, analyze, synthesize, models
├── docker/              Dockerfiles, compose files, nginx
├── docs/                architecture, research, plans, screenshots
└── samples/             sample WAV files
```

## Docker

Docker is optional; use it for deployment.

```bash
docker compose -f docker/docker-compose.gpu.yml up --build   # needs the NVIDIA Container Toolkit
docker compose -f docker/docker-compose.cpu.yml up --build   # CPU only
./start.sh   # or .\start.ps1 on Windows: picks GPU or CPU automatically
```

The web image bakes in the API URL the browser uses (`SPEECHOS_PUBLIC_API_URL`, default `http://localhost:36300`).

## Tech stack

- **Web**: Next.js 16, React 19, TypeScript, Tailwind CSS 4
- **API**: Python 3.11–3.13, FastAPI, uvicorn, PyTorch 2.11 (CUDA 12.8 or CPU)
- **Speech to text**: faster-whisper (Vosk, WhisperX, NeMo and others selectable)
- **Text to speech**: Supertonic 3 (Piper, Kokoro, Chatterbox, Kitten, eSpeak-NG and Docker engines selectable)
- **Analysis**: librosa, emotion2vec+, Nemotron 3 Diarization (pyannote, Resemblyzer selectable), Silero VAD
- **Tooling**: pnpm, uv, ruff, ESLint, GitHub Actions

## License

[MIT](LICENSE). Models and engines keep their own licenses: for example `piper-tts` is GPL-3.0,
the Supertonic 3 model is OpenRAIL-M (its use restrictions apply to you and your users), and some benchmark-only
models (MMS-TTS, Nord-Parl-TTS derivatives) are non-commercial. See [api/bench/README.md](api/bench/README.md) for the
license of each benchmarked model.
