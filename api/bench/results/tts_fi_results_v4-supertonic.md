# Finnish TTS benchmark — v4-supertonic

Date 2026-12-23 · 38 sentences (8 short) × seeds [0, 1, 2] · judge Systran/faster-whisper-large-v3@edaa852ec7e145841d8ffdb056a99866b5f0a478 (beam 5, VAD) · device cuda · ref voice `reference_finnish.wav`

| Engine | runs | CER mean ± sd | WER mean ± sd | short CER | catastr./run | RTF | TTFA med (s) | TTFA short (s) | utmos22 | VRAM (GB) | local | License |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| piper-fi | 3 | 5.24% ± 0.85% | 14.6% ± 3.1% | 28.7% | 2.0 | 0.166 | 0.49 | 0.24 | 3.35 | 0.5 | yes | engine GPL-3.0 (piper-tts 1.4); voice data CC0, fine-tuned from lessac (Blizzard-2013 data licence) |
| supertonic-f1 | 3 | 2.19% ± 0.33% | 4.6% ± 1.0% | 0.0% | 0.0 | 0.498 | 1.57 | 1.10 | 3.90 | 0.5 | yes | code MIT, model OpenRAIL-M |
| supertonic-f2 | 3 | 2.27% ± 0.19% | 4.5% ± 0.8% | 0.6% | 0.0 | 0.716 | 2.37 | 1.31 | 3.69 | 0.5 | yes | code MIT, model OpenRAIL-M |
| supertonic-f3 | 3 | 2.12% ± 0.19% | 4.0% ± 0.3% | 1.8% | 0.3 | 0.695 | 2.58 | 1.36 | 3.93 | 0.5 | yes | code MIT, model OpenRAIL-M |
| supertonic-f4 | 3 | 2.41% ± 0.19% | 6.7% ± 0.0% | 0.0% | 0.0 | 0.668 | 2.12 | 1.13 | 3.71 | 0.5 | yes | code MIT, model OpenRAIL-M |
| supertonic-f5 | 3 | 2.22% ± 0.18% | 4.3% ± 0.3% | 0.6% | 0.0 | 0.370 | 1.32 | 0.54 | 3.80 | 0.5 | yes | code MIT, model OpenRAIL-M |
| supertonic-m1 | 3 | 2.22% ± 0.43% | 4.3% ± 0.8% | 0.9% | 0.0 | 0.691 | 2.50 | 1.32 | 3.80 | 0.5 | yes | code MIT, model OpenRAIL-M |
| supertonic-m2 | 3 | 2.51% ± 0.15% | 5.5% ± 0.6% | 1.8% | 0.0 | 0.640 | 2.21 | 1.21 | 3.65 | 0.5 | yes | code MIT, model OpenRAIL-M |
| supertonic-m3 | 3 | 2.63% ± 0.07% | 5.7% ± 0.5% | 0.0% | 0.0 | 0.591 | 1.81 | 0.99 | 3.56 | 0.5 | yes | code MIT, model OpenRAIL-M |
| supertonic-m4 | 3 | 2.34% ± 0.19% | 5.0% ± 0.3% | 0.0% | 0.0 | 0.275 | 0.91 | 0.55 | 3.92 | 0.5 | yes | code MIT, model OpenRAIL-M |
| supertonic-m5 | 3 | 1.71% ± 0.18% | 4.1% ± 0.5% | 0.0% | 0.0 | 0.346 | 1.17 | 0.71 | 3.69 | 0.5 | yes | code MIT, model OpenRAIL-M |

- CER/WER: round-trip TTS → STT judge, corpus-level per run; ± = sd across seeds (stability).
- catastr./run: sentences with CER > 30% (repetition, truncation, babble).
- TTFA = time to first audio chunk via the engine API (= full synthesis for non-streaming).
- UTMOS22/UTMOSv2: English-trained naturalness predictors — relative ranking only.
- VRAM: peak torch allocation while the engine ran (includes UTMOS activations, excludes the CT2 judge).
- Revisions and per-sentence transcripts: see the JSON.
- Run in two halves side by side on a busy computer: the RTF and TTFA columns are too slow; see bench/README.md for speed.
